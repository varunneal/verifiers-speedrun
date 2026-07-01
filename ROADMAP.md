# nanogpt-speedrun — execution roadmap

Step-by-step build toward `PLAN.md`, decomposed into **subagent-sized steps**. Each step has a
single deliverable and a gate we check together. Near phases are detailed; far phases are
sketched and firm up as we reach them. Section refs (§N) point into `PLAN.md`.

## Execution model

- **One step = one subagent** with a tight spec. Parallel code steps run in isolated git
  worktrees; the parent merges.
- **Gate types we watch:**
  - **Code gate** (free): review diff + unit tests before moving on.
  - **GPU gate** ($): a real Modal/Prime run — flagged and run deliberately.
- **Decision pauses:** a step that surfaces a real architectural fork stops for a decision.
  Everything before P1.d uses `make_runtime` **only host-side** (clean), so the thorny
  dev-vs-training fork doesn't bite early.
- No GPU spend or registry push without explicit go-ahead.

---

## Phase 0 — training image + SSOT GPU path + baseline e2e (§10 Phase 0)

| Step | Goal | Owner | Gate |
|---|---|---|---|
| **P0.a** | Build the **training image** (torch + torchrun + tokenized FineWeb baked in); publish to a public registry. NOT just data — the full run image. Registry: **`ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1`**. Torch: **pin to latest stable (`2.12.1`)** — repeat this pin-to-latest policy on future rebuilds. | **Collaborative** (registry auth) | (1) **shard integrity**: `load_data_shard` reads magic `20240520` + token count on a sampled shard (truncated bake passes `ls`, fails this); (2) `import torch` + `torchrun` work inside; (3) image pulls anonymously. |
| **P0.b** | `run_training_job(code, runtime_cfg) -> (loss, time, logs)`: `make_runtime` → `start` → `write` → torchrun → read → `stop`. Host-side spawn, SSOT (§7). **stdout-parse here is throwaway scaffold** — replaced by `frozen_runner` emission in P1.c. | Subagent (solo) | unit test w/ mocked Runtime (lifecycle order + parse). |
| **P0.c** | Make `baseline.py` correct at `world_size=1`. **PRESERVE THE EFFECTIVE BATCH** (`8·64·1024`) and every optimization hyperparameter — only distributed *mechanics* change (Muon all-gather degeneracy, `8 % world_size` assert). Same batch on 1 GPU ⇒ ~8× wall-time, intended (§3). | Subagent (solo) | static review; trajectory hyperparams unchanged. |
| **P0.d** | GPU-dispatch smoke test, **no rollout**: `make_runtime(gpu="H100", image=ours)` → baseline at tiny `n_steps` → assert sane (loss, time) (§10). | **GPU gate** (cheap) | plausible loss + time. |
| **P0.e** | **Calibrate task difficulty.** `target_loss`/`baseline_time` *emerge from what the reference baseline actually does* — still up in the air. Run baseline(s), observe, set provisional numbers in config (today's 3.28/600 are placeholders). | **GPU gate** (~1 h H100) | provisional reference numbers recorded; revisitable. |

P0.b + P0.c run in parallel (worktrees) while we do P0.a. P0.d/e gate once all land.

## Phase 1 — frozen runner + `run` tool (§10 Phase 1)

| Step | Goal | Owner | Gate |
|---|---|---|---|
| **P1.a** | `frozen_runner`: `get_train_loader()`, `timer`, `validate(model)` (owns val CE from `model(inputs)->logits`, chunked), `finish(model)` (§2). **Deps: stdlib + torch only** (no image rebuild). | Subagent (solo) | unit tests: validate CE math + timer. |
| **P1.b** | Cleave `baseline.py` → reference `train.py` (`import frozen_runner`, torchrun entrypoint) + frozen module; model forward returns logits (§2 contract). | Subagent (solo) | static review. |
| **P1.c** | SSOT ships `frozen_runner` + `train.py`; reads (loss, time) from `frozen_runner`'s emission, not stdout. Removes P0.b's scaffold parse. | Subagent (solo) | code review. |
| **P1.d** | Build the `run` iteration tool over the SSOT. Placement resolved per §7 (impl, not architecture): colocated tool, host-spawn in dev / local-on-warm-box in training. | Subagent (solo) | code review. |
| **P1.e** | Gate: refactored baseline runs through `frozen_runner`, reports sane (loss, time). | **GPU gate** | matches P0.e. |
| **P1.f** | **Housekeeping:** delete `modal_app.py` dispatch + stdout-trust `SpeedrunToolset` now superseded by P0.b/P1.c. Repo carries exactly **one** GPU path. | Subagent (solo) | import test + grep clean. |

## Phase 2 — `verify` (host-side re-run) + stats (§10 Phase 2)

| Step | Goal | Owner | Gate |
|---|---|---|---|
| **P2.a** | Stats module: one-sided t-test + spot-check gate (§6). | Subagent (solo) | unit tests (mockable). |
| **P2.b** | `verify` in `finalize`: host-side fresh-box re-run via SSOT, nullify-or-keep (§2, §7). **Decision: finalize-runs / reward-reads split.** | Subagent (solo) | code review. |
| **P2.c** | **Define the submission interface** — the agent's concrete submit action (tool-call shape) + the reported-N artifact. `@reward` reads verified result off `trace.info`; min-N floor (§6). **Decision: N self-runs vs verify-all-N fallback.** | Subagent (solo) | unit test accept/reject. |
| **P2.d** | Gate: submitting baseline code passes `verify`, matches Phase-0 time. | **GPU gate** | pass + time match. |

## Phases 3–7 (outline — firms up as we reach them)

- **P3** Track A polish (§10 P3, §9): prompt fragments + composer → drift test → static/AST honesty checks → rewards/metrics/stops → short agent smoke test (GPU gate).
- **P4** Track B (§10 P4, §3–4): frozen optimizer/init/base-LR → two-layer tamper check → LR-sweep driver (runner-injected multiplier) → AUC scoring + `track` flag. **Decisions: cooldown exposure, LR grid.**
- **P5** Budget/metering (§11) — deferred. **Decision: metric (research-time clock).**
- **P6** LLM judge honesty axis (§10 P6).
- **P7** internet / sp8192 / larger sweeps / difficulty ladder.

---

## Decision points, in surfacing order

1. **P0.a** — registry/auth + how many shards to bake *(now)*
2. **P2.b/c** — verify in finalize-vs-reward; N self-runs vs verify-all-N
3. **P4** — cooldown-fraction exposure + LR-multiplier grid
4. **P5** — budget metric

## Status

- [x] P0.a — training image on GHCR (public, all 50 shards, torch 2.12.1). **Canonical tag: `sp4096-v1a`.**
      - single-stage Dockerfile (multi-stage `COPY` overflowed colima disk); pushed as `sp4096-v1`
      - **gotcha:** colima's containerd image store emits a MIXED media-type manifest (OCI manifest + 1 Docker-typed layer); Modal's `umoci` rejects it. Fixed by relabeling that layer OCI via a direct GHCR manifest `PUT` → **`sp4096-v1a`** (uniform all-OCI, ~1s, no rebuild). Modal-verified (builds+boots+torch imports).
      - [x] durable fix: `docker/normalize_manifest.py` (metadata-only relabel, idempotent, self-verifying) wired into `build_and_push.sh` after push → future rebuilds auto-normalize to uniform-OCI
      - `sp4096-v1` was relabeled in place during testing (now also uniform-OCI)
- [x] P0.b — SSOT `run_training_job` — `nanogpt_speedrun/training.py` + test (7 passed)
- [x] P0.c — baseline `world_size=1` — 2 minimal edits, trajectory preserved
- [x] **P0.d — GPU-dispatch gate PASSED** (`scripts/p0d_verify_on_modal.py`, `GPU=any`): on real GPU, all 50+1 shards integrity-pass, torch 2.12.1+cu130, `cuda.is_available()=True`, torchrun present. Validates image + `make_runtime` + GPU path end-to-end.
      - **finding:** `gpu="H100"` sandboxes wouldn't schedule (H100 *sandbox* scarcity — queued forever, 0 containers); `gpu="any"` scheduled in seconds. Functions ≠ Sandboxes for GPU capacity. For P0.e/real runs we want to pin H100 (retry when capacity frees, or accept `any`/A100 — a hardware decision).
- [ ] P0.e — task-difficulty calibration (needs a full baseline run on pinned hardware)
- [x] P1.c — SSOT ships trusted `frozen_runner.py` + reads `result.json` (18 SSOT tests); `train.py` now flat-imports frozen_runner. **Full suite: 59 tests.**

**Parallel work (pure code, no GPU/image dependency):**
- [x] P1.a+P1.b — `frozen_runner.py` + `train.py` (21 tests); timer=import→finish bracket, val CE identical to baseline, `result.json` emission
  - ⚠ P1.c must reconcile: `train.py` uses `from nanogpt_speedrun import frozen_runner`; PLAN §2 wants flat `import frozen_runner` (SSOT ships `frozen_runner.py` alongside `train.py` in the box workdir)
  - `finish()` called on all ranks (validate does a collective all_reduce); official time now includes periodic validation (§5) → reference baseline_time larger than baseline's old self-report
- [x] P2.a — stats module — `nanogpt_speedrun/stats.py` + test (20 passed); t-CDF via incomplete-beta (torch's StudentT.cdf unimplemented in 2.12.1)
- **Full suite: 48 tests passing** (SSOT 7 + stats 20 + frozen_runner 21)
