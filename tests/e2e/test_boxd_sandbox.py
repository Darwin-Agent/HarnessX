# Copyright 2026 Darwin-Agent
# SPDX-License-Identifier: MIT
"""Live tests for BoxdSandboxProvider against real boxd machines.

Skipped unless BOXD_API_KEY is set.  Every machine these tests create is
deleted by the provider's own release() / shutdown() before the test ends.

    BOXD_API_KEY=bxd_... pytest tests/e2e/test_boxd_sandbox.py -v -s

Optional: BOXD_ORG, BOXD_REGION (default ``nyc``), HXE2E_BOXD_NAME_PREFIX
(default ``hx-e2e``).  The agent test also needs a model key (see README.md).
"""

from __future__ import annotations

import asyncio
import os

import pytest

from harnessx.workspace.workspace import Workspace

pytestmark = pytest.mark.skipif(not os.environ.get("BOXD_API_KEY"), reason="BOXD_API_KEY not set")


def _make_provider(**kwargs):
    from harnessx.sandbox.boxd import BoxdSandboxProvider

    return BoxdSandboxProvider(
        region=os.environ.get("BOXD_REGION", "nyc"),
        name_prefix=os.environ.get("HXE2E_BOXD_NAME_PREFIX", "hx-e2e"),
        **kwargs,
    )


async def _wait_until_absent(sb, pattern: str) -> str:
    """``ps`` output once no process matches *pattern* (the kill has a short grace period)."""
    for _ in range(10):
        ps = await sb.exec("ps -eo cmd")
        if pattern not in ps:
            break
        await asyncio.sleep(1)
    return ps


async def _assert_gone(provider, machine_id: str) -> None:
    from boxd.errors import NotFoundError

    with pytest.raises(NotFoundError):
        await provider._get_client().machines.get(machine_id)


async def test_boxd_sandbox_lifecycle(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "hello.txt").write_text("hello from the host\n")

    provider = _make_provider()
    sb = await provider.acquire(workspace=Workspace(root=tmp_path, agent_id="boxd_e2e"))
    print(f"\nmachine {sb.machine_id}")
    try:
        machine = await provider._get_client().machines.get(sb.machine_id)
        assert machine.networking.isolated is True

        assert await sb.exec("pwd") == "/workspace\n"
        assert await sb.exec("cat src/hello.txt") == "hello from the host\n"
        assert await sb.exec("echo out; echo err >&2") == "out\n\nSTDERR: err\n"

        await sb.write_file("/workspace/out/notes.md", "héllo wörld\n")
        assert await sb.read_file("/workspace/out/notes.md") == "héllo wörld\n"
        assert await sb.list_dir("/workspace") == ["out/", "src/"]
        assert await sb.glob_files("**/*.txt") == ["src/hello.txt"]
        assert "hello from the host" in await sb.grep_files("hello")

        timed_out = await sb.exec("sleep 30; echo late", timeout=2)
        assert "timed out" in timed_out
        assert "sleep 30" not in await _wait_until_absent(sb, "sleep 30")

        await sb.write_file("/workspace/loop.sh", "while true; do sleep 1; done\n")
        await sb.exec("nohup sh /workspace/loop.sh >/dev/null 2>&1 &")
        await sb.exec("nohup sleep 600 >/dev/null 2>&1 &")
        ps = await sb.exec("ps -eo cmd")
        assert "sleep 600" in ps and "loop.sh" in ps
        await sb.kill_running()
        ps = await sb.exec("ps -eo cmd")
        assert "sleep 600" not in ps and "loop.sh" not in ps
        assert await sb.exec("echo still-works") == "still-works\n"
    finally:
        await provider.release(sb)
    await _assert_gone(provider, sb.machine_id)


async def test_boxd_warm_pool_keeps_disk_and_processes():
    from boxd.errors import NotFoundError

    provider = _make_provider(warm_pool=True)
    created: list[str] = []
    try:
        sb = await provider.acquire(hint_id="boxd-e2e-session")
        created.append(sb.machine_id)
        print(f"\nmachine {sb.machine_id}")
        await sb.write_file("/workspace/state.txt", "turn 1\n")
        await sb.exec("nohup sleep 900 >/dev/null 2>&1 &")
        await provider.release(sb)

        sb2 = await provider.acquire(hint_id="boxd-e2e-session")
        created.append(sb2.machine_id)
        assert sb2.machine_id == sb.machine_id
        assert await sb2.read_file("/workspace/state.txt") == "turn 1\n"
        assert "sleep 900" in await sb2.exec("ps -eo cmd")
        await provider.release(sb2)
    finally:
        await provider.shutdown()
        # A failed assertion can leave a machine outside the pool: delete every one this test made.
        for machine_id in set(created):
            try:
                await provider._get_client().machines.get(machine_id)
            except NotFoundError:
                continue
            await provider._delete(machine_id)
    for machine_id in set(created):
        await _assert_gone(provider, machine_id)


async def test_agent_runs_bash_in_boxd(provider, tmp_path):
    from harnessx import BaseTask
    from harnessx.bundles import context
    from harnessx.core.builder import HarnessBuilder
    from harnessx.core.model_config import ModelConfig
    from harnessx.tools.builtin import build_default_tools

    sandbox_provider = _make_provider()
    harness_config = (
        HarnessBuilder().slot(
            tool_registry=build_default_tools(),
            workspace=Workspace(root=tmp_path, agent_id="boxd_e2e"),
            sandbox_provider=sandbox_provider,
        )
        | context
    ).build()
    harness = ModelConfig(main=provider).agentic(harness_config)
    try:
        result = await harness.run(
            BaseTask(
                description=(
                    "Use the Write tool to create /workspace/fib.py that prints the first 10 Fibonacci "
                    "numbers starting 0 1, one per line. Then use the Bash tool to run `python3 fib.py` "
                    "and `hostname`. Reply with the last number printed and the hostname."
                ),
                max_steps=10,
                token_budget=50_000,
                max_cost_usd=0.5,
            )
        )
        sb = harness._sandbox
        print(f"\nmachine {sb.machine_id}\n{result.final_output}")
        assert result.exit_reason == "done"
        assert "fib" in await sb.exec("ls /workspace")
        assert await sb.exec("python3 /workspace/fib.py | tail -1") == "34\n"
        hostname = (await sb.exec("hostname")).strip()
        assert "34" in result.final_output
        assert hostname in result.final_output
    finally:
        machine_id = harness._sandbox.machine_id if harness._sandbox else None
        await harness.cleanup()
    if machine_id:
        await _assert_gone(sandbox_provider, machine_id)
