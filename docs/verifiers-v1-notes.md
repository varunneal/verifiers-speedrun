# verifiers v1 — API notes for nanogpt-speedrun

Non-obvious facts for the upcoming work (`run` tool over the SSOT, host-side `verify` in
finalize/scoring, wiring rewards/state). Refs are `file:line` into `verifiers/v1/`. Complements
`PLAN.md` §8 — read that first for the mapping; this is the source-checked API layer.

## Runtimes
- `make_runtime(cfg, name=None) -> Runtime`; `RuntimeConfig` is a discriminated union on `type`
  (`subprocess`|`docker`|`prime`|`modal`) — `runtimes/__init__.py:27,43`. `runtime_is_local(cfg)`
  reads locality without provisioning (`__init__.py:49`).
- Contract (all async, on `Runtime`): `start`/`stop`/`cleanup`, `run(argv,env)->ProgramResult`,
  `run_program` (the one non-replayable main program), `run_background(argv,env,log)`,
  `run_uv_script(script,args,env)`, `read(path)->bytes`, `write(path,bytes)`, `expose(port)->url`
  — `base.py:137-278`. `ProgramResult(exit_code,stdout,stderr)` `base.py:58`.
- `ModalConfig`/`PrimeConfig` take an image **NAME** only (`image: str` → `Image.from_registry`,
  `modal.py:30,94`) — **NO volumes, NO programmatic build** (fields: image/workdir/network_access/
  region/cpu/memory/gpu/disk, `modal.py:30-51`). This is WHY data must be baked into a published
  image.
- `gpu` is a Modal-style string ("H100", "H100:8"). Modal passes it **raw** (`modal.py:98`); only
  Prime splits it via `parse_gpu` → (type,count) (`prime.py:81`, `base.py:65`).
- **Gotcha:** `ModalRuntime.start` always sets `encrypted_ports=[SERVICE_PORT]` AND
  `block_network=not network_access` (`modal.py:100,102`). So `network_access=False` → Modal
  rejects "open ports + block_network" → clean-room network isolation is currently incompatible
  (deferred). Prime has no such conflict (`prime.py:103`).
- `is_local`: subprocess/docker True, modal/prime False (`base.py:107`, `modal.py:56`,
  `prime.py:59`) — remote runtimes reach in-sandbox servers via tunnel/`expose`.

## Toolset / MCP (`mcp/toolset.py`, `mcp/server.py`)
- Placement (`ToolsetConfig`, `toolset.py:23-69`): default = own `runtime` per rollout
  (subprocess/host). `colocated=True` → runs in the **harness's OWN runtime** (shared fs, no
  tunnel) — **required** so a tool can read files bash/edit wrote. In a *sandbox* colocation costs
  a per-rollout upload+`uv pip install` of verifiers+env pkg (`toolset.py:42-46`). `shared`/`fork`
  = eval-wide.
- A `@vf.tool` method gets **only `self.config` + `self.state`** — **no runtime handle** is injected
  (`server.py:251` `_with_state` wraps `fn(*args,**kwargs)`; state via contextvar `server.py:174`).
  Spawning a GPU box inside a tool (`make_runtime(...)` by hand) is possible but unprecedented —
  nothing in the framework wires it.
- Tool the model sees = `<server_name>_<method>`; `server_name` = `TOOL_PREFIX` classvar, else
  snake-cased class name (`server.py:159,284`); `<method>` = fn name or `@vf.tool(name=...)`.

## Harness (`harness.py`, `harnesses/bash_edit/`)
- `HarnessConfig.runtime: RuntimeConfig = SubprocessConfig()` — WHERE the harness runs; settable to
  a GPU modal/prime box (`harness.py:45`). `SUPPORTS_MCP` defaults False, opt-in (`harness.py:71`).
- `bash_edit` = bash + edit + task MCP tools; sets `SUPPORTS_MCP=True`, `APPENDS_SYSTEM_PROMPT=True`
  (`bash_edit/harness.py:36-37`). Program cwd = `/tmp/<name>` on subprocess (`subprocess.py:56`,
  name=trace.id), else `workdir` = `/app` on container/sandbox (`modal.py:33`, `docker.py:26`).

## Taskset lifecycle (`taskset.py`) — the big one
- Signatures: `load_tasks()->list`, `tools(task)->list[Toolset]`, `user(task)`,
  `setup(task,runtime)`, `finalize(task,trace,runtime)`, `validate(task,runtime)->bool`,
  `score(trace,runtime)`, `score_group(traces)` — `taskset.py:66-164`.
- Call order per rollout (`rollout.py`): `runtime.start` → `taskset.setup` (:168) → `harness.setup`
  → serve tools/user → `harness.run` (:221) → `taskset.finalize` (:242) → `taskset.score` +
  `harness.score` concurrently (:254) → `runtime.stop` (finally). `score_group` runs later in the
  Episode over traces only (no live runtime).
- **ONE runtime per rollout**: `make_runtime(cfg, name=trace.id)` (`rollout.py:143`) shared across
  setup/harness/colocated-tools/finalize/score. So `finalize`/`score` receive the **SAME warm**
  runtime the agent used. To get a **FRESH clean box** (our `verify`) you must call `make_runtime`
  yourself, host-side, inside finalize/score — nothing hands you one.
- `score()` runs all `@metric` first, then all `@reward` (`taskset.py:107-140`) — a metric can
  stash into `trace.metrics`/`info`/`state` for a reward to read (the code_golf pattern).
- `validate()` is a per-task, **model-free** ground-truth hook run ONLY by the `validate` CLI
  (`cli/validate.py:85-88` does `setup`+`validate`, no finalize/score, no model). It does **not**
  exercise finalize/score — put shared `verify` logic in a helper callable from both `finalize` and
  `validate` if you want a model-free plumbing test of the re-run path.

## Decorators (`decorators.py`)
- Args injected **by parameter name** (`invoke`, `decorators.py:46`). `@reward`/`@metric`: any of
  `task,trace,runtime` (`taskset.py:115`). `@group_reward`: `task,traces` (`taskset.py:151`).
- `@reward(weight=,priority=)` returns `float` (keyed by method name) or `dict[str,float]` (each
  keyed) — scaled by weight, summed into `trace.reward` (`decorators.py:101`). `@metric` recorded,
  not summed (`:89`). `@group_reward` returns `list[float]` aligned to `traces` (`:118`).
  `@stop(self,trace)->bool` (`:79`). `@tool` (`:68`). All handlers must be async.

## Trace / State (`trace.py`, `state.py`)
- `trace.info: dict[str,Any]` — free-form, **persists to results.jsonl** (`trace.py:249`). Use it
  for our structured run/verify records.
- `trace.state: StateT` — transient, `exclude=True`, **never dumped/wired** (`trace.py:257`).
- `State` = strict pydantic (`extra="forbid"`, `types.py:17-20`) — declare typed fields WITH
  defaults; **no `[]` / `.get`** (`state.py:23`). Synced tool↔scoring via the state channel,
  **last-write-wins** whole-object RMW → concurrent same-turn tool calls can clobber; keep mutations
  sequential (`server.py:251`). ⇒ the old dict-access `SpeedrunState` is broken. (Note: `trace.metrics`
  is a plain dict, `.get` fine — the strictness is only on `State`.)

## Canonical example — `environments/code_golf_v1/code_golf_v1/taskset.py`
- `@metric evaluate` does `runtime.write`+`runtime.run` in the rollout's runtime, returns a dict
  (:65-78); `@reward correct` reads `trace.metrics` (:80); `@group_reward` compares siblings
  (:84-96). This is the pattern: heavy runtime work in a metric → cheap trace-reading rewards.

## Implications for nanogpt-speedrun
- `verify` = call `make_runtime(ModalConfig(gpu=...))` for a **fresh** box **host-side inside
  finalize/score** (or a helper also called from `validate()`); the runtime passed to finalize is
  the warm agent box, not clean.
- Tools get no runtime → the `run` iteration tool must `make_runtime` itself (dev) or run on the
  warm colocated box (training) — the framework won't inject a GPU box into a `@vf.tool`.
- Bake data into a published registry image (runtimes take image-name-only); network isolation stays
  deferred (Modal's `encrypted_ports` blocks `block_network`).
- State must be a typed `State` subclass with defaults; persist scored results into `trace.info`.
