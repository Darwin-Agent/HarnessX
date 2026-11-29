# Workspace & Sandbox

Workspace defines where tools read/write files during a run.
Sandbox defines where those tools execute.

---

## Workspace root

By default, HarnessX derives workspace from `HARNESSX_HOME`:

```
~/.harnessx/workspaces/{agent_id}/{project}/
```

Common subdirectories used at runtime:

- `sessions/`: session index + state checkpoints
- `configs/`: resolved harness config snapshots

---

## Sandbox modes

| Mode | Description |
|---|---|
| Local | Tool execution happens on host via local sandbox provider |
| Remote | Tool execution is forwarded to a remote sandbox service |

Configure in **Settings → Workspace**.

---

## Local workspace behavior

Before run start, workspace initialization may stage:

- skill files
- system prompt fragments
- workspace templates

If skill loading is enabled in config, matching skills are copied into the workspace so tools can access them as regular files.

---

## Remote sandbox

For remote mode, set:

1. remote sandbox URL
2. optional remote workspace directory

HarnessX then forwards tool calls (read/write/bash/etc.) to that remote endpoint.

---

## boxd sandbox

`BoxdSandboxProvider` runs every tool call in a [boxd](https://boxd.sh/?ref=HarnessX) cloud machine, a full Ubuntu VM with Python, Node, git and Docker installed.
Each `Harness` gets its own machine on its first `run()` and keeps it for later runs until `await harness.cleanup()`, which deletes it.
The machine is isolated: it is not on your boxd private network and holds no boxd credentials.
It has internet access, and its own HTTPS URL and SSH stay reachable like any boxd machine's.

```bash
export BOXD_API_KEY=$(boxd auth keys create harnessx)
```

```python
from pathlib import Path

from harnessx import BaseTask
from harnessx.bundles import context
from harnessx.core.builder import HarnessBuilder
from harnessx.core.model_config import ModelConfig
from harnessx.providers.anthropic_provider import AnthropicProvider
from harnessx.sandbox.boxd import BoxdSandboxProvider
from harnessx.tools.builtin import build_default_tools
from harnessx.workspace.workspace import Workspace

ws = Workspace(root=Path("/tmp/agent-work"), agent_id="demo")
harness_config = (
    HarnessBuilder().slot(
        tool_registry=build_default_tools(),
        workspace=ws,
        sandbox_provider=BoxdSandboxProvider(region="nyc"),
    )
    | context
).build()
harness = ModelConfig(main=AnthropicProvider("claude-sonnet-4-6")).agentic(harness_config)
try:
    result = await harness.run(BaseTask(description="Run `uname -a` with the Bash tool and tell me the output."))
    print(result.final_output)
finally:
    await harness.cleanup()  # deletes the machine
```

In YAML the provider reads its settings from `BOXD_API_KEY`, `BOXD_ORG` and `BOXD_REGION`:

```yaml
sandbox_provider:
  _target_: harnessx.sandbox.boxd.BoxdSandboxProvider
```

- `acquire()` uploads the files under `workspace.root` (without `.git` and empty directories) to `/workspace` as one archive. Files the agent writes stay in the machine. `workspace.extra_mounts` are not uploaded.
- `release()` deletes the machine. Always call `harness.cleanup()`: HarnessX only cleans up at process exit for a `Harness` that is still referenced then. Every machine carries the label `harnessx=sandbox`, so `Boxd().machines.list(labels={"harnessx": "sandbox"})` finds any left over.
- `warm_pool=True`: `release()` hibernates the machine instead, and the next `acquire()` with the same hint wakes it with its files and running processes. Set a stable `sandbox_hint_id`, or every run leaves its own hibernated machine. Call `await provider.shutdown()` when you are done: it deletes the hibernated machines. The harness does not call it for you.
- `from_snapshot="my-snapshot"` starts machines from a snapshot with your tools already installed. `vcpu=4, memory="16G"` picks a bigger size.
- Live tests: `BOXD_API_KEY=... pytest tests/e2e/test_boxd_sandbox.py -v -s`.

---

## File manager (Lab)

In local mode, Workspace settings provide an inline file manager:

- browse files under workspace root
- edit supported text files
- save directly through backend APIs

Path traversal outside workspace root is blocked.

---

## Environment variables

- `HARNESSX_HOME`: override agent home root (default `~/.harnessx`)
- `HARNESSX_AGENT`: default agent id
- `HARNESSX_PROJECT`: default project name
- `HARNESSX_WORKSPACE`: legacy direct workspace override
