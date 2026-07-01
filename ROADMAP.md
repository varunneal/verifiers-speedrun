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

1. ~~P0.a — registry/auth + shards~~ ✓ (GHCR, all 50 shards)
2. **Image deps — OPEN (now):** bake `numpy` + `build-essential`/`python3-dev` into the image (one rebuild) vs. the per-run `setup_cmd` bridge. `torch.compile` needs the C toolchain; agents likely want numpy. See P1.e notes.
3. **Reference GPU — OPEN (now):** H100 (sandbox-scarce) vs A100 (more available). Affects the reference `baseline_time`; real timed runs MUST pin one type (not `any`).
4. **P2.b/c** — verify in finalize-vs-reward; N self-runs vs verify-all-N
5. **P4** — cooldown-fraction exposure + LR-multiplier grid
6. **P5** — budget metric

## Status

**Committed:** `60ef793` on branch **`phase0-foundation`** (not pushed) · **59 tests green**

### Done + committed
- [x] **P0.a** — training image on GHCR (public, 50 shards, torch 2.12.1). Canonical tag **`sp4096-v1a`** (uniform-OCI).
      - colima's containerd store emits a MIXED-media-type manifest → Modal `umoci` rejects it. Durable fix: `docker/normalize_manifest.py` auto-relabels after push (wired into `build_and_push.sh`). Single-stage Dockerfile (multi-stage `COPY` overflowed colima disk).
- [x] **P0.b** — SSOT `run_training_job` (`nanogpt_speedrun/training.py`). Now also takes `setup_cmd=` (pre-torchrun box setup, outside the timer — see P1.e).
- [x] **P0.c** — baseline `world_size=1` (trajectory preserved).
- [x] **P0.d** — GPU-dispatch gate PASSED on real GPU: image pull + `make_runtime` + shard integrity + torch+CUDA + torchrun, end-to-end.
- [x] **P1.a+b** — `frozen_runner.py` + `train.py` (timer=import→finish bracket, val CE identical to baseline, `result.json` emission). `finish()` runs on all ranks; official time includes periodic validation (§5).
- [x] **P1.c** — SSOT ships trusted `frozen_runner`, reads `result.json`; `train.py` flat-imports it.
- [x] **P2.a** — stats module (one-sided t-test + spot-check gate; t-CDF via incomplete-beta since torch's StudentT.cdf is unimplemented in 2.12.1).

### P1.e — IN PROGRESS (first real GPU runs of the baseline)
The GPU path had never actually run. Three real bugs surfaced + fixed via `gpu=any` smokes:
1. **numpy-free loader** — the torch-only image has no numpy; `load_data_shard` now uses `readinto(bytearray)` + `torch.frombuffer` (identical tokens).
2. **C toolchain missing** — `torch.compile`/Triton needs a C compiler the slim image lacks. Bridged via `run_training_job(setup_cmd=...)` → `apt-get install build-essential python3-dev` BEFORE torchrun (outside the timer). **Temporary — durable fix = decision #2 (bake into image).**
3. **precision bug** — baseline cast only `embed` to bf16, leaving fp32 Linears → bf16×fp32 matmul crash. Fixed: cast Embedding + all Linear to bf16 (matches `optimizer_factory` + modded-nanoGPT; no autocast).
- ✅ **Milestone: the model runs on GPU** — `step:0/250 val_loss:8.48162` (correct random-init loss ≈ ln 4096). Forward + compile + data + `validate` all work.
- ⛔ **Still unvalidated: the training loop** (backward + Muon/AdamW step). The only smoke to reach it OOM'd on the 22 GB card `gpu=any` gave — the baseline needs ≥40 GB VRAM (H100 80 GB / A100 40 GB). Not a bug; hardware. **Next: one smoke on an adequate-memory GPU to validate the loop → then the full run = P0.e.**

### Not started
- [ ] **P0.e** — calibration (needs the loop validated on the pinned GPU; sets provisional `target_loss`/`baseline_time`).
- [ ] **P1.d** `run` tool · **P1.f** delete old `modal_app.py`/toolset (hold until P1.e green) · **P2.b/c/d** verify+reward+submission (coupled taskset cluster) · **P3+**.

### Ops notes
- **H100 sandbox scarcity:** H100 *sandboxes* were unschedulable for hours (queued, 0 containers, no bill) while `gpu=any` scheduled instantly (but gives small ~22 GB cards). Modal queues a GPU sandbox **indefinitely and free while pending** → an overnight run can wait for capacity: long client timeout (`RUN_TIMEOUT`) + `caffeinate -dimsu` (Option X). Functions ≠ Sandboxes for GPU pools.
- **Overnight/one-off runner:** `scripts/run_baseline_h100.py` (env: `GPU` / `TRAIN_STEPS` / `RUN_TIMEOUT` / `TAG` / `SETUP_CMD`). `scripts/p0d_verify_on_modal.py` is the image gate (`GPU`, `PROVISION_TIMEOUT`).
