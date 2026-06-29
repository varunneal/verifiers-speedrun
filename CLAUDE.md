# nanogpt-speedrun environment

A verifiers v1 environment for ML autoresearch. An LLM agent iteratively modifies and submits GPT training scripts to GPU hardware (Modal), aiming to reach a target validation loss in minimal wall-clock time.

## Verifiers v1

This environment is built on the [verifiers](https://github.com/PrimeIntellect-ai/verifiers) v1 API. Local clone at `/Users/varun/Projects/verifiers/`.

Key v1 concepts:
- **Taskset** — defines tasks, tools, stop conditions, rewards, metrics
- **Harness** — drives the LLM conversation loop (we use `bash_edit`: bash + file edit + MCP tools)
- **Toolset** — MCP server exposing tools to the model via `@vf.tool` methods
- **Trace** — full record of one rollout (messages, rewards, metrics, info)
- **State** — per-rollout mutable dict shared between tools and scoring (transient, not persisted)

Reference paths in verifiers repo:
- `verifiers/v1/harnesses/bash_edit/` — our harness (bash + edit + MCP)
- `verifiers/v1/mcp/toolset.py` — Toolset base class
- `verifiers/v1/taskset.py` — Taskset base class
- `verifiers/v1/trace.py` — Trace model
- `verifiers/v1/decorators.py` — @reward, @metric, @stop, @tool, @group_reward
- `environments/code_golf_v1/` — simple example environment

## Architecture

The agent gets: `bash`, `edit` (from harness), and `modal_run_training` (our MCP tool).

Flow: agent writes/edits a training script locally → calls `modal_run_training(script_path, run_id)` → tool reads file, submits to Modal, writes full log to `runs/<run_id>.log` → returns summary → agent inspects log with bash, iterates.

## File structure

```
nanogpt_speedrun/
├── __init__.py          # exports NanoGPTSpeedrunTaskset
├── baseline.py          # standalone training script (the starting point given to agent)
├── prompts.py           # SYSTEM_PROMPT, TASK_PROMPT templates
├── state.py             # SpeedrunState (typed State subclass)
├── servers/
│   └── speedrun.py      # SpeedrunToolset — modal_run_training tool
└── taskset.py           # NanoGPTSpeedrunTaskset (tasks, tools, rewards, stops)

modal_app.py             # Modal app — deploy this to make GPU runs work
environment.py           # v0 compat bridge (imports from nanogpt_speedrun)
submit.py                # standalone CLI submission tool (not used by the env)
pyproject.toml           # package config, harness = bash_edit
```

## Key design decisions

- **Harness**: `bash_edit` — agent has full shell + file editing + our MCP tools
- **Submission budget**: configurable `max_submissions` (default 10) — the agent's compute budget
- **Logs on disk**: modal_run_training writes full log to `runs/<run_id>.log`, returns only a summary to keep context clean
- **Rewards**: `speed_reward` (absolute: time vs baseline) + `fastest_in_group` (relative: best rollout wins)
- **State → info**: `finalize()` copies structured run data from transient state into `trace.info` for persistence in `results.jsonl`
- **Data**: FineWeb tokenized with SentencePiece (vocab_size=4096), 50 train shards (~5B tokens) + 1 val shard at `/data/sp4096/` on Modal

## Commands

```bash
# Test import
.venv/bin/python -c "from nanogpt_speedrun import NanoGPTSpeedrunTaskset; print('OK')"

# Deploy Modal app (required before runs work)
uv run modal deploy modal_app.py

# Run eval (uses bash_edit harness by default via pyproject.toml)
uv run vf-eval nanogpt-speedrun

# Install verifiers from local source
uv pip install -e /Users/varun/Projects/verifiers/ --force-reinstall --no-deps
```
