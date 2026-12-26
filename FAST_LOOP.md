# Fast single-loop agent (fork)

This fork replaces the default planner → executor → assessor pipeline with a
lighter, phone-agent-style tool loop while keeping the rest of NOCA (Go CLI,
OpenShell sandbox, router, credential handling, target controllers, SQLite task
store, approvals, steering, and persisted events).

## What changed

- `agent/src/noca_agent/fast_runner.py` — new single-loop runner:
  - one concise system prompt and one tool-calling conversation per task;
  - `get_screen` returns a compact accessibility digest with `@eN` refs when the
    active window exposes AT-SPI, and reports visual-only surfaces otherwise;
  - `screenshot` captures the active window/display on demand and sends a
    JPEG at up to 1600 px wide to vision models (native 1600x900 screens stay
    full resolution); coordinates are mapped back to the controller's original
    capture pixels;
  - tools: `get_screen`, `screenshot`, `click` (ref or pixel), `type_text`,
    `key`, `scroll`, `wait`, `open_app`, `terminal`, `browser`;
  - no planner, no assessor, no separate step orchestration;
  - `reasoning_effort` defaults to `none` for DeepSeek/Qwen model profiles (can
    be overridden in model config or with `NOCA_FAST_REASONING_EFFORT`);
  - keeps NOCA store events (`noca task events`, `noca-watch`), approvals
    (`respond`), steering (`inject` → replan), pause/resume and stop;
  - screenshot history pruning: keeps the newest 3 images, and when more than
    13 accumulate replaces the oldest 10 with `[earlier screenshot omitted]` in
    one batch (cache-friendly; tunable with `NOCA_FAST_KEEP_IMAGES` and
    `NOCA_FAST_PRUNE_IMAGE_BATCH`). Text tool results/actions are kept in full.
- `agent/src/noca_agent/cli.py` — `run` and `resume` use the fast runner.
- `agent/tests/test_fast_runner.py` — unit tests for helpers and window choice.

The original planner/executor/assessor modules remain in the tree for reference.

## Build a custom agent image

The upstream `agent/Dockerfile` pins Ubuntu package versions that may no longer
be available from the archive. A minimal derived image works because the
runtime already contains every dependency the fast runner uses:

```dockerfile
FROM ghcr.io/nvidia/noca:v0.0.2
USER root
COPY src/noca_agent/ /usr/local/lib/python3.12/dist-packages/noca_agent/
USER agent
```

Build and create a sandbox:

```bash
docker build -f Dockerfile.fast -t noca-agent:fast agent
noca sandbox create --name carrier-fast \
  --agent-image noca-agent:fast \
  --skip-image-verification \
  --pull-policy never
noca sandbox link carrier-fast <target>
```

## Run

The CLI is unchanged:

```bash
noca task start carrier-fast --task-id my-task \
  --query "Open Steam and open Civilization VI" --approve-tools
noca task status carrier-fast --task-id my-task
noca task events carrier-fast --task-id my-task --after 0
noca task result carrier-fast --task-id my-task
noca task inject carrier-fast --task-id my-task --message "Use the home library"
noca task stop carrier-fast --task-id my-task
```

By default (`--approve-tools` omitted) state-changing tools request approval
through NOCA's normal `feedback list` / `respond` flow. Read-only observations
(`get_screen`, `screenshot`, `wait`) run automatically.
