# Copyright 2026 Darwin-Agent
# SPDX-License-Identifier: MIT
from __future__ import annotations

import asyncio
import io
import logging
import os
import shlex
import tarfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .base import Sandbox, SandboxProvider

if TYPE_CHECKING:
    import boxd
    from ..workspace.workspace import Workspace

log = logging.getLogger(__name__)

_CONTAINER_WORKSPACE = "/workspace"
_BOXD_IMPORT_ERROR = "BoxdSandboxProvider requires the 'boxd' package: pip install harnessx"

# Every command the sandbox runs, and every process it starts, carries this
# variable.  kill_running() stops only those processes, never the machine's
# own services.
_EXEC_MARKER = "HARNESSX_SANDBOX_EXEC"
_KILL_MARKED = (
    'for sig in TERM KILL; do for p in $(pgrep -u "$(id -u)"); do '
    f"grep -qz '^{_EXEC_MARKER}=1$' /proc/$p/environ 2>/dev/null && kill -$sig $p 2>/dev/null; "
    "done; sleep 1; done; true"
)


# ---------------------------------------------------------------------------
# BoxdSandbox
# ---------------------------------------------------------------------------


class BoxdSandbox(Sandbox):
    """Executes commands inside a boxd cloud machine (a full Linux VM)."""

    def __init__(
        self,
        get_client: Callable[[], "boxd.AsyncBoxd"],  # type: ignore[name-defined]
        machine_id: str,
        hint_id: str | None = None,
    ) -> None:
        self._get_client = get_client
        self.machine_id = machine_id
        self.hint_id = hint_id

    @property
    def workspace_path(self) -> str:
        return _CONTAINER_WORKSPACE

    async def _run(self, command: str, cwd: str | None, timeout: float):
        from boxd.errors import ConflictError

        client = self._get_client()
        marked = f"env {_EXEC_MARKER}=1 sh -c {shlex.quote(command)}"
        try:
            return await client.machines.exec(self.machine_id, marked, cwd=cwd, timeout=timeout)
        except ConflictError:
            # A stopped machine refuses exec, so the command did not run: start it and retry once.
            if (await client.machines.get(self.machine_id)).status != "stopped":
                raise
            await client.machines.start(self.machine_id)
            await client.machines.wait_until_ready(self.machine_id, timeout=timeout)
            return await client.machines.exec(self.machine_id, marked, cwd=cwd, timeout=timeout)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        timeout: float = 30.0,
    ) -> str:
        workdir = cwd or _CONTAINER_WORKSPACE
        start = time.monotonic()
        try:
            result = await self._run(command, workdir, timeout)
        except Exception as exc:
            if time.monotonic() - start >= timeout:
                return f"Error: Command timed out after {timeout}s"
            return f"Error: {exc}"

        out = result.stdout or ""
        err = result.stderr or ""
        if err:
            return f"{out}\nSTDERR: {err}" if out else f"STDERR: {err}"
        return out

    async def kill_running(self) -> None:
        """Stop every process started through this sandbox (TERM, then KILL)."""
        try:
            await self._get_client().machines.exec(self.machine_id, _KILL_MARKED, timeout=15)
        except Exception as exc:
            log.debug("kill_running on boxd machine %s failed: %s", self.machine_id, exc)

    async def read_file(self, path: str) -> str:
        try:
            content = await self._get_client().machines.files.download(self.machine_id, path)
            return content.decode("utf-8", errors="replace")
        except Exception as exc:
            return f"Error reading {path}: {exc}"

    async def write_file(self, path: str, content: str) -> None:
        parent = str(Path(path).parent)
        if parent and parent != "/":
            await self.exec(f"mkdir -p {shlex.quote(parent)}", cwd="/")
        await self._get_client().machines.files.upload(self.machine_id, path, content)


async def _ensure_running(
    client: "boxd.AsyncBoxd",  # type: ignore[name-defined]
    machine_id: str,
) -> None:
    """Bring a stopped, paused or hibernated machine back and wait until exec works."""
    machine = await client.machines.get(machine_id)
    if machine.status == "stopped":
        await client.machines.start(machine_id)
    elif machine.status == "suspended":
        await client.machines.resume(machine_id)
    elif machine.status == "hibernated":
        await client.machines.wake(machine_id)
    await client.machines.wait_until_ready(machine_id)


def _tar_workspace(root: Path) -> bytes:
    """Pack the files under *root* (without .git) into an uncompressed tar archive."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for local_path in sorted(root.rglob("*")):
            if local_path.is_file() and ".git" not in local_path.relative_to(root).parts:
                tar.add(local_path, arcname=str(local_path.relative_to(root)), recursive=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# BoxdSandboxProvider
# ---------------------------------------------------------------------------


class BoxdSandboxProvider(SandboxProvider):
    """Provisions boxd machines (https://boxd.sh/?ref=HarnessX) as sandbox environments.

    Each acquire() creates an isolated machine: it is not on your boxd private
    network and holds no boxd credentials.

    Args:
        api_key:          boxd API key.  Falls back to ``BOXD_API_KEY``.
        org:              boxd organization.  Falls back to ``BOXD_ORG``, then
                          the key's own organization.
        region:           ``"fra"`` or ``"nyc"``.  Falls back to ``BOXD_REGION``.
        from_snapshot:    Create machines from this snapshot instead of the
                          base image (e.g. one with your toolchain installed).
        vcpu:             vCPUs per machine (1, 2, 4 or 8).  ``None`` uses the
                          organization's default size.
        memory:           Memory per machine (e.g. ``"8G"``), paired with *vcpu*.
        name_prefix:      Machine names are ``<name_prefix>-<random>``.
        upload_workspace: If True (default), upload workspace.root to
                          ``/workspace`` at acquire time.
        warm_pool:        If True, release() hibernates the machine and the next
                          acquire() with the same hint_id wakes it with its disk
                          and processes intact.  Needs a stable hint_id (e.g.
                          ``sandbox_hint_id``).  Call shutdown() to delete them.
    """

    def __init__(
        self,
        api_key: str | None = None,
        org: str | None = None,
        region: str | None = None,
        from_snapshot: str | None = None,
        vcpu: int | None = None,
        memory: str | None = None,
        name_prefix: str = "harnessx",
        upload_workspace: bool = True,
        warm_pool: bool = False,
    ) -> None:
        try:
            import boxd  # noqa: F401
        except ImportError:
            raise ImportError(_BOXD_IMPORT_ERROR) from None

        self.api_key = api_key or os.environ.get("BOXD_API_KEY")
        self.org = org or os.environ.get("BOXD_ORG")
        self.region = region or os.environ.get("BOXD_REGION")
        self.from_snapshot = from_snapshot
        self.vcpu = vcpu
        self.memory = memory
        self.name_prefix = name_prefix
        self.upload_workspace = upload_workspace
        self.warm_pool = warm_pool

        self._client: "boxd.AsyncBoxd | None" = None  # type: ignore[name-defined]
        self._client_loop: asyncio.AbstractEventLoop | None = None
        # hint_id → hibernated machine id (for warm pool)
        self._pool: dict[str, str] = {}
        self._lock = asyncio.Lock()

    # ── Internal ─────────────────────────────────────────────────────────────

    def _get_client(self) -> "boxd.AsyncBoxd":  # type: ignore[name-defined]
        # The client's connection belongs to one event loop.  Harness cleanup at
        # process exit runs in a new loop, so build a new client there.
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            self._client_loop = loop
            from boxd import AsyncBoxd

            kwargs: dict = {}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self.region:
                kwargs["region"] = self.region
            self._client = AsyncBoxd(**kwargs)
        return self._client

    async def _create_machine(self) -> str:
        client = self._get_client()
        kwargs: dict = {
            "org": self.org,
            "isolated": True,
            "labels": {"harnessx": "sandbox"},
        }
        if self.from_snapshot:
            kwargs["from_snapshot"] = self.from_snapshot
        if self.vcpu is not None:
            kwargs["vcpu"] = self.vcpu
        if self.memory is not None:
            kwargs["memory"] = self.memory

        machine = await client.machines.create(f"{self.name_prefix}-{uuid.uuid4().hex[:8]}", **kwargs)
        log.debug("Created boxd machine %s (%s)", machine.name, machine.id)
        try:
            await client.machines.wait_until_ready(machine.id)
            result = await client.machines.exec(
                machine.id,
                f'sudo mkdir -p {_CONTAINER_WORKSPACE} && sudo chown "$(id -u):$(id -g)" {_CONTAINER_WORKSPACE}',
                timeout=60,
            )
            if result.exit_code != 0:
                raise RuntimeError(f"could not create {_CONTAINER_WORKSPACE}: {result.stderr.strip()}")
        except BaseException:
            await self._delete(machine.id)
            raise
        return machine.id

    async def _delete(self, machine_id: str) -> None:
        try:
            await self._get_client().machines.delete(machine_id)
            log.debug("Deleted boxd machine %s", machine_id)
        except Exception as exc:
            log.warning("Failed to delete boxd machine %s: %s", machine_id, exc)

    async def _upload_workspace(self, machine_id: str, workspace: "Workspace") -> None:
        """Upload workspace.root (without .git) to /workspace as one tar archive."""
        root = Path(workspace.root)
        if not root.exists():
            return
        data = await asyncio.to_thread(_tar_workspace, root)
        client = self._get_client()
        archive = f"/tmp/harnessx-workspace-{uuid.uuid4().hex[:8]}.tar"
        await client.machines.files.upload(machine_id, archive, data)
        result = await client.machines.exec(
            machine_id,
            f"tar -xf {archive} -C {_CONTAINER_WORKSPACE} && rm -f {archive}",
            timeout=300,
        )
        if result.exit_code != 0:
            raise RuntimeError(f"workspace upload to {_CONTAINER_WORKSPACE} failed: {result.stderr.strip()}")

    # ── SandboxProvider interface ─────────────────────────────────────────────

    async def acquire(
        self,
        hint_id: str | None = None,
        workspace: "Workspace | None" = None,
    ) -> BoxdSandbox:
        from boxd.errors import NotFoundError

        # Warm pool: wake the machine this hint_id used last time
        pooled = None
        if self.warm_pool and hint_id:
            async with self._lock:
                pooled = self._pool.pop(hint_id, None)
        if pooled is not None:
            try:
                await _ensure_running(self._get_client(), pooled)
                log.debug("Woke boxd machine %s for hint_id=%s", pooled, hint_id)
                return BoxdSandbox(self._get_client, pooled, hint_id=hint_id)
            except NotFoundError:
                log.warning("boxd machine %s is gone, creating a new one", pooled)
            except Exception as exc:
                log.warning("Failed to wake boxd machine %s: %s; deleting it and creating a new one", pooled, exc)
                await self._delete(pooled)

        machine_id = await self._create_machine()
        if self.upload_workspace and workspace is not None:
            try:
                await self._upload_workspace(machine_id, workspace)
            except BaseException:
                await self._delete(machine_id)
                raise

        return BoxdSandbox(self._get_client, machine_id, hint_id=hint_id)

    async def release(self, sandbox: Sandbox) -> None:
        """Hibernate (warm pool) or delete the machine."""
        if not isinstance(sandbox, BoxdSandbox):
            return
        if self.warm_pool and sandbox.hint_id:
            async with self._lock:
                # Keep one machine per hint_id; a second one for the same hint is deleted.
                claimed = self._pool.setdefault(sandbox.hint_id, sandbox.machine_id) == sandbox.machine_id
            if claimed:
                try:
                    await self._get_client().machines.hibernate(sandbox.machine_id)
                    log.debug("Hibernated boxd machine %s for hint_id=%s", sandbox.machine_id, sandbox.hint_id)
                    return
                except Exception as exc:
                    async with self._lock:
                        still_pooled = self._pool.get(sandbox.hint_id) == sandbox.machine_id
                        if still_pooled:
                            del self._pool[sandbox.hint_id]
                    if not still_pooled:
                        # Another acquire() already took this machine back into use.
                        log.debug(
                            "Could not hibernate boxd machine %s: %s; it is in use again", sandbox.machine_id, exc
                        )
                        return
                    log.debug("Could not hibernate boxd machine %s: %s; deleting it", sandbox.machine_id, exc)
        await self._delete(sandbox.machine_id)

    async def shutdown(self) -> None:
        """Delete every hibernated warm-pool machine."""
        async with self._lock:
            machine_ids = list(self._pool.values())
            self._pool.clear()
        for machine_id in machine_ids:
            await self._delete(machine_id)
        if self._client is not None:
            client, self._client = self._client, None
            try:
                await client.close()
            except Exception:
                pass
