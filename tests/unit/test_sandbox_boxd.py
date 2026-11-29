# Copyright 2026 Darwin-Agent
# SPDX-License-Identifier: MIT
from __future__ import annotations

import asyncio
import io
import shlex
import tarfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from harnessx.workspace.workspace import Workspace


# ---------------------------------------------------------------------------
# Fake boxd client (no API key or network needed)
# ---------------------------------------------------------------------------


def _result(stdout: str = "", stderr: str = "", exit_code: int = 0):
    from boxd.models import ExecResult

    return ExecResult(stdout=stdout, stderr=stderr, exit_code=exit_code)


def _make_fake_client(stdout: str = "ok", stderr: str = "", status: str = "running"):
    machines = MagicMock()
    machines.exec = AsyncMock(return_value=_result(stdout, stderr))
    machines.create = AsyncMock(side_effect=lambda name, **kw: SimpleNamespace(id=f"id-{name}", name=name))
    machines.get = AsyncMock(return_value=SimpleNamespace(status=status))
    machines.wait_until_ready = AsyncMock()
    machines.start = AsyncMock()
    machines.wake = AsyncMock()
    machines.resume = AsyncMock()
    machines.hibernate = AsyncMock()
    machines.delete = AsyncMock()
    machines.files = MagicMock()
    machines.files.upload = AsyncMock(return_value=0)
    machines.files.download = AsyncMock(return_value=b"file content")
    return SimpleNamespace(machines=machines, close=AsyncMock())


def _make_provider(client, **kwargs):
    from harnessx.sandbox.boxd import BoxdSandboxProvider

    provider = BoxdSandboxProvider(api_key="test-key", **kwargs)
    provider._client = client
    provider._get_client = lambda: client
    return provider


def _sandbox(client, machine_id: str = "m-1"):
    from harnessx.sandbox.boxd import BoxdSandbox

    return BoxdSandbox(lambda: client, machine_id)


def _marked(command: str) -> str:
    return f"env HARNESSX_SANDBOX_EXEC=1 sh -c {shlex.quote(command)}"


# ---------------------------------------------------------------------------
# BoxdSandbox
# ---------------------------------------------------------------------------


class TestBoxdSandbox:
    async def test_exec_returns_stdout(self):
        client = _make_fake_client(stdout="hello world\n")
        assert await _sandbox(client).exec("echo hello world") == "hello world\n"

    async def test_exec_includes_stderr(self):
        client = _make_fake_client(stdout="out\n", stderr="error!\n")
        assert await _sandbox(client).exec("bad_cmd") == "out\n\nSTDERR: error!\n"

    async def test_exec_runs_marked_command_in_workspace_by_machine_id(self):
        client = _make_fake_client()
        await _sandbox(client).exec("echo 'a b' | wc -c", timeout=12)
        args, kwargs = client.machines.exec.call_args
        assert args == ("m-1", _marked("echo 'a b' | wc -c"))
        assert kwargs == {"cwd": "/workspace", "timeout": 12}

    async def test_exec_error_is_returned_as_string(self):
        from boxd.errors import BoxdError

        client = _make_fake_client()
        client.machines.exec.side_effect = BoxdError("connection reset")
        assert await _sandbox(client).exec("ls") == "Error: connection reset"

    async def test_exec_timeout(self):
        from boxd.errors import BoxdError

        async def slow(*args, **kwargs):
            await asyncio.sleep(kwargs["timeout"])
            raise BoxdError("deadline")

        client = _make_fake_client()
        client.machines.exec.side_effect = slow
        result = await _sandbox(client).exec("sleep 60", timeout=0.05)
        assert result == "Error: Command timed out after 0.05s"

    async def test_exec_starts_stopped_machine_and_retries(self):
        from boxd.errors import ConflictError

        client = _make_fake_client(status="stopped")
        client.machines.exec.side_effect = [ConflictError("machine is stopped"), _result("ok\n")]
        assert await _sandbox(client).exec("echo ok") == "ok\n"
        client.machines.start.assert_awaited_once_with("m-1")
        client.machines.wait_until_ready.assert_awaited_once_with("m-1", timeout=30.0)
        assert client.machines.exec.await_count == 2

    async def test_exec_does_not_retry_conflict_on_running_machine(self):
        from boxd.errors import ConflictError

        client = _make_fake_client(status="running")
        client.machines.exec.side_effect = ConflictError("aborted")
        assert await _sandbox(client).exec("make deploy") == "Error: aborted"
        assert client.machines.exec.await_count == 1
        client.machines.start.assert_not_awaited()

    async def test_workspace_path(self):
        assert _sandbox(_make_fake_client()).workspace_path == "/workspace"

    async def test_read_file_downloads_bytes(self):
        client = _make_fake_client()
        client.machines.files.download.return_value = "héllo".encode() + b"\xff"
        assert await _sandbox(client).read_file("/workspace/a.txt") == "héllo�"
        client.machines.files.download.assert_awaited_once_with("m-1", "/workspace/a.txt")

    async def test_read_file_error(self):
        from boxd.errors import MachineFileNotFoundError

        client = _make_fake_client()
        client.machines.files.download.side_effect = MachineFileNotFoundError("no such file")
        result = await _sandbox(client).read_file("/workspace/missing.txt")
        assert result.startswith("Error reading /workspace/missing.txt")

    async def test_write_file_creates_parent_and_uploads(self):
        client = _make_fake_client()
        await _sandbox(client).write_file("/workspace/sub/out.txt", "content")
        assert client.machines.exec.call_args.args == ("m-1", _marked("mkdir -p /workspace/sub"))
        client.machines.files.upload.assert_awaited_once_with("m-1", "/workspace/sub/out.txt", "content")

    async def test_write_file_quotes_parent_for_the_shell(self):
        client = _make_fake_client()
        await _sandbox(client).write_file("/workspace/it's $(id)/out.txt", "x")
        parent = "/workspace/it's $(id)"
        expected = _marked(f"mkdir -p {shlex.quote(parent)}")
        assert client.machines.exec.call_args.args == ("m-1", expected)

    async def test_kill_running_only_kills_marked_processes(self):
        client = _make_fake_client()
        await _sandbox(client).kill_running()
        command = client.machines.exec.call_args.args[1]
        assert "HARNESSX_SANDBOX_EXEC=1" in command
        assert "kill -1" not in command
        # The kill command itself must not carry the marker, or it would kill itself.
        assert not command.startswith("env HARNESSX_SANDBOX_EXEC=1")


# ---------------------------------------------------------------------------
# BoxdSandboxProvider
# ---------------------------------------------------------------------------


class TestBoxdSandboxProvider:
    async def test_acquire_creates_isolated_machine(self):
        client = _make_fake_client()
        provider = _make_provider(client, org="my-org", vcpu=4, memory="16G")
        sb = await provider.acquire()

        args, kwargs = client.machines.create.call_args
        assert args[0].startswith("harnessx-")
        assert kwargs["isolated"] is True
        assert kwargs["org"] == "my-org"
        assert kwargs["labels"] == {"harnessx": "sandbox"}
        assert kwargs["vcpu"] == 4 and kwargs["memory"] == "16G"
        assert "from_snapshot" not in kwargs
        assert "delete_after" not in kwargs
        assert sb.machine_id == f"id-{args[0]}"
        client.machines.wait_until_ready.assert_awaited_once_with(sb.machine_id)
        assert "/workspace" in client.machines.exec.call_args.args[1]

    async def test_acquire_from_snapshot_and_prefix(self):
        client = _make_fake_client()
        provider = _make_provider(client, from_snapshot="my-toolchain", name_prefix="eval")
        await provider.acquire()
        args, kwargs = client.machines.create.call_args
        assert args[0].startswith("eval-")
        assert kwargs["from_snapshot"] == "my-toolchain"

    async def test_machine_names_are_unique(self):
        client = _make_fake_client()
        provider = _make_provider(client)
        await provider.acquire()
        await provider.acquire()
        names = [c.args[0] for c in client.machines.create.call_args_list]
        assert len(set(names)) == 2

    async def test_acquire_uploads_workspace_as_one_archive(self, tmp_path):
        root = tmp_path / "ws"
        (root / "src").mkdir(parents=True)
        (root / "src" / "main.py").write_text("print('hi')\n")
        (root / "notes.md").write_text("notes\n")
        (root / ".git").mkdir()
        (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")

        client = _make_fake_client()
        provider = _make_provider(client)
        sb = await provider.acquire(workspace=Workspace(root=root, agent_id="t"))

        client.machines.files.upload.assert_awaited_once()
        machine_id, path, data = client.machines.files.upload.call_args.args
        assert machine_id == sb.machine_id
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            assert sorted(tar.getnames()) == ["notes.md", "src/main.py"]
        extract = client.machines.exec.call_args.args[1]
        assert extract.startswith(f"tar -xf {path} -C /workspace")

    async def test_acquire_deletes_machine_when_workspace_extract_fails(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        client = _make_fake_client()
        client.machines.exec.side_effect = [_result(), _result(stderr="tar: no space", exit_code=2)]
        provider = _make_provider(client)
        with pytest.raises(RuntimeError, match="workspace upload"):
            await provider.acquire(workspace=Workspace(root=tmp_path, agent_id="t"))
        client.machines.delete.assert_awaited_once()

    async def test_acquire_without_upload(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        client = _make_fake_client()
        provider = _make_provider(client, upload_workspace=False)
        await provider.acquire(workspace=Workspace(root=tmp_path, agent_id="t"))
        client.machines.files.upload.assert_not_awaited()

    async def test_acquire_deletes_machine_when_not_ready(self):
        client = _make_fake_client()
        client.machines.wait_until_ready.side_effect = TimeoutError("not ready")
        provider = _make_provider(client)
        with pytest.raises(TimeoutError):
            await provider.acquire()
        created_id = f"id-{client.machines.create.call_args.args[0]}"
        client.machines.delete.assert_awaited_once_with(created_id)

    async def test_acquire_deletes_machine_when_workspace_dir_fails(self):
        client = _make_fake_client()
        client.machines.exec.return_value = _result(stderr="permission denied", exit_code=1)
        provider = _make_provider(client)
        with pytest.raises(RuntimeError, match="/workspace"):
            await provider.acquire()
        client.machines.delete.assert_awaited_once()

    async def test_release_deletes_machine_by_id(self):
        client = _make_fake_client()
        provider = _make_provider(client)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        client.machines.delete.assert_awaited_once_with(sb.machine_id)
        client.machines.hibernate.assert_not_awaited()

    async def test_release_ignores_other_sandboxes(self, tmp_path):
        from harnessx.sandbox.local import LocalSandbox

        client = _make_fake_client()
        provider = _make_provider(client)
        await provider.release(LocalSandbox(tmp_path))
        client.machines.delete.assert_not_awaited()

    async def test_warm_pool_hibernates_and_wakes_same_machine(self):
        client = _make_fake_client(status="hibernated")
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        client.machines.hibernate.assert_awaited_once_with(sb.machine_id)
        client.machines.delete.assert_not_awaited()

        sb2 = await provider.acquire(hint_id="session-1")
        assert sb2.machine_id == sb.machine_id
        assert client.machines.create.await_count == 1
        client.machines.wake.assert_awaited_once_with(sb.machine_id)

    async def test_warm_pool_resumes_paused_machine(self):
        client = _make_fake_client(status="suspended")
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        await provider.acquire(hint_id="session-1")
        client.machines.resume.assert_awaited_once_with(sb.machine_id)
        client.machines.wake.assert_not_awaited()

    async def test_warm_pool_deletes_machine_that_fails_to_wake(self):
        from boxd.errors import BoxdError

        client = _make_fake_client(status="hibernated")
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        client.machines.wake.side_effect = BoxdError("wake failed")
        sb2 = await provider.acquire(hint_id="session-1")
        assert sb2.machine_id != sb.machine_id
        client.machines.delete.assert_awaited_once_with(sb.machine_id)

    async def test_warm_pool_keeps_one_machine_per_hint(self):
        client = _make_fake_client()
        provider = _make_provider(client, warm_pool=True)
        a = await provider.acquire(hint_id="shared")
        b = await provider.acquire(hint_id="shared")
        await provider.release(a)
        await provider.release(b)
        assert provider._pool == {"shared": a.machine_id}
        client.machines.hibernate.assert_awaited_once_with(a.machine_id)
        client.machines.delete.assert_awaited_once_with(b.machine_id)
        await provider.shutdown()
        assert client.machines.delete.await_count == 2

    async def test_warm_pool_other_hint_gets_new_machine(self):
        client = _make_fake_client()
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        sb2 = await provider.acquire(hint_id="session-2")
        assert sb2.machine_id != sb.machine_id

    async def test_warm_pool_replaces_machine_that_is_gone(self):
        from boxd.errors import NotFoundError

        client = _make_fake_client()
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        client.machines.get.side_effect = NotFoundError("VM not found")
        sb2 = await provider.acquire(hint_id="session-1")
        assert sb2.machine_id != sb.machine_id
        assert client.machines.create.await_count == 2

    async def test_warm_pool_deletes_when_hibernate_fails(self):
        from boxd.errors import BoxdError

        client = _make_fake_client()
        client.machines.hibernate.side_effect = BoxdError("busy")
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        client.machines.delete.assert_awaited_once_with(sb.machine_id)
        assert provider._pool == {}

    async def test_failed_hibernate_spares_machine_taken_back_into_use(self):
        from boxd.errors import BoxdError

        client = _make_fake_client()
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")

        async def hibernate_while_another_session_acquires(machine_id):
            reused = await provider.acquire(hint_id="session-1")
            assert reused.machine_id == machine_id
            raise BoxdError("busy")

        client.machines.hibernate.side_effect = hibernate_while_another_session_acquires
        await provider.release(sb)
        client.machines.delete.assert_not_awaited()

    async def test_shutdown_deletes_pooled_machines_and_closes_client(self):
        client = _make_fake_client()
        provider = _make_provider(client, warm_pool=True)
        sb = await provider.acquire(hint_id="session-1")
        await provider.release(sb)
        await provider.shutdown()
        client.machines.delete.assert_awaited_once_with(sb.machine_id)
        assert provider._pool == {}
        client.close.assert_awaited_once()

    def test_client_is_rebuilt_for_a_new_event_loop(self):
        # Harness cleanup at process exit runs release() in a fresh event loop.
        from harnessx.sandbox.boxd import BoxdSandboxProvider

        provider = BoxdSandboxProvider(api_key="test-key", region="nyc")

        async def get():
            return provider._get_client(), provider._get_client()

        first_a, first_b = asyncio.run(get())
        second, _ = asyncio.run(get())
        assert first_a is first_b
        assert second is not first_a

    def test_config_falls_back_to_env(self, monkeypatch):
        from harnessx.sandbox.boxd import BoxdSandboxProvider

        monkeypatch.setenv("BOXD_API_KEY", "env-key")
        monkeypatch.setenv("BOXD_ORG", "env-org")
        monkeypatch.setenv("BOXD_REGION", "fra")
        provider = BoxdSandboxProvider()
        assert (provider.api_key, provider.org, provider.region) == ("env-key", "env-org", "fra")

    def test_provider_import_error_without_package(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "boxd":
                raise ImportError("No module named 'boxd'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        with pytest.raises(ImportError, match="pip install harnessx"):
            from harnessx.sandbox.boxd import BoxdSandboxProvider

            BoxdSandboxProvider()

    def test_sandbox_module_lazy_import(self):
        from harnessx import sandbox
        from harnessx.sandbox.boxd import BoxdSandboxProvider

        assert sandbox.BoxdSandboxProvider is BoxdSandboxProvider

    def test_sandbox_config_target_resolves(self, monkeypatch):
        from harnessx.core.config_schema import SandboxConfig
        from harnessx.core.harness import HarnessConfig, _instantiate_runtime
        from harnessx.sandbox.boxd import BoxdSandboxProvider

        monkeypatch.setenv("BOXD_API_KEY", "env-key")
        config = HarnessConfig(sandbox_provider=SandboxConfig(_target_="harnessx.sandbox.boxd.BoxdSandboxProvider"))
        runtime = _instantiate_runtime(config)
        assert isinstance(runtime.sandbox_provider, BoxdSandboxProvider)
