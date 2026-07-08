# nanogpt-speedrun — roadmap

Execution checklist toward a **proof of concept**: a model speedruns a constrained
architecture-research task (**Track B** — the LR-sensitivity of an architecture) and the env returns
an **AUC**. Design rationale lives in `PLAN.md`.

Constraints: **Modal-only** · **warm GPU box per rollout** (the agent lives on it with full shell) ·
**Track B first** (the superset; Track A = the same runner without the frozen-optimizer import) ·
**wall-clock research budget** (one timer from the agent's first turn; PLAN §11) · **honor system**
(enforcement deferred) · **score = the AUC the env computes on `submit`** · **`TRAIN_STEPS` = 1000**
(~17-min 1×H100 baseline, ref loss 2.759) · **≤20-min per-run training cap** (honor system, excludes
compile + val — modded-nanoGPT convention; PLAN §5).

Gates: **code** (diff + unit tests, free) · **GPU** ($, a real Modal run — never without explicit go-ahead).

---

## Phase 0 — Foundation ✅
- [x] Training image `ghcr.io/varunneal/nanogpt-speedrun:sp4096-v1b` (torch + data + `build-essential` + numpy baked; no `python3-dev`). *Referenced by digest, not this tag — see Phase 1.*
- [x] SSOT `run_training_job` + streaming (detach → host-poll → recover partial log + result **before** teardown). Validated on the subprocess runtime; **Modal detach not yet run live**.
- [x] `frozen_runner.py` + `train.py` (logits contract) — GPU loop validated (50-step: 8.48→4.43). Batched Muon re-synced from `baseline.py`, CPU-verified **bit-exact**; **not yet GPU-run**.
- [x] `baseline.py` at `world_size=1`; batched-Muon transpose-back shape bug fixed.
- [x] `scripts/run_baseline_h100.py` ops runner (exit 0/1/2/3).

## Phase 1 — Verified image + baseline calibration
- [x] Pin the training image by **immutable digest** (`@sha256:…`, not a mutable tag) in one committed source of truth (`nanogpt_speedrun/image.py`), imported by every consumer; the tag stays a label (PLAN §11).
- [x] **Preflight** the materialized image once per digest — torch + numpy import, a `torch.compile` kernel build (the C-toolchain check, run CPU-side on a cheap box), data shards present — before a run trusts it. `setup_cmd` is not used to supply a training dependency. *(`scripts/preflight.py`; PASSED on Modal for digest `sha256:851220ff…` — baked compiler + numpy + 50+1 shards all confirmed on the materialized image.)*
- [x] **`TRAIN_STEPS = 1000`** (DECIDED) — the fixed Track-B compute budget: 1000 steps = fixed tokens (batch size frozen — PLAN §3), ≈ a 17-min 1×H100 baseline. Score stays the LR-sweep AUC of final val loss @ 1000 steps; each submission runs 1000 steps × ~7 LR points. **Per-run constraint: ≤ 20 min *training time*** (honor system; excludes compile + val — modded-nanoGPT convention; PLAN §5). *(Data ceiling: 50 shards ≈ 9500 steps = 1 epoch — well above 1000.)*
- [x] **GPU ($):** 20-step Modal smoke, then the calibration run → reference loss curve at 1× multiplier. *(Pin **H100** — baseline needs ≥40 GB, not `gpu=any`'s ~22 GB card; H100 sandboxes queue free-while-pending, so long timeout for overnight.)* **DONE 2026-07-06** — smoke (20 steps) exit 0, loss 4.920, official wall 150.8s. **Reference 1000-step baseline (1×H100): `final_val_loss = 2.759`, official `wall_time = 1037s` (~17 min)**, clean monotonic curve: step 125→3.494, 250→3.172, 500→2.941, 750→2.817, 1000→2.759. Fuller **~1h / 3800-step baseline: `final_val_loss = 2.567`, official `wall_time = 3530s` (~59 min)** — 3.8× the steps buys only ~0.19 lower loss (tail near-converged), and the timing fit held (predicted 3571s, measured 3530s, ~1%).

## Phase 2 — Track B frozen runner (the superset) ✅
- [x] Frozen module the agent imports (`nanogpt_speedrun/frozen_optimizer.py`): `Muon`/`AdamW` defs + hyperparams, weight init + scale, base LRs, **batch size / tokens-per-step, and # of steps (=1000)** (the last two = the fixed token budget; PLAN §3). CPU-verified to reproduce the calibrated construction bit-exactly at `LR_MULT=1`.
- [x] **Runner-injected LR multiplier** — `run_training_job(lr_mult=…)` sets `$LR_MULT`, which `frozen_optimizer` reads at import and bakes into the base LRs (`LR_EMBED` etc.). The agent never sets it.
- [x] **Param → optimizer assignment = the agent's binary per-weight choice** (DECISION, revised — PLAN §3): NOT auto "2D → Muon" (embed + lm_head are 2D but belong on AdamW — that rule would break 2.759). The frozen module owns the optimizer *defs/hyperparams/LRs/init*; the reference `train.py` passes **explicit** Muon/AdamW param lists, so a new weight is a conscious "→ Muon"/"→ AdamW" edit.
- [x] Moved the periodic `validate()` cadence out of `train.py` into `frozen_runner.should_validate` (runner-owned 125-then-25 cadence; PLAN §5).
- [x] **Training-time convention (modded-nanoGPT):** reference `train.py` now warms up kernels on throwaway steps then **resets model → captured init + rebuilds optimizers + fresh loader before starting the clock** (excludes compile) and brackets out val — so `training_time` is the honor-system 20-min-cap quantity (PLAN §5). Reset is CPU-tested to restore init bit-exactly with empty optimizer state (trajectory-neutral by construction).
- [x] **GPU ($) reconfirm DONE 2026-07-07** (`phase2_reconfirm`, train.py @ 1× on 1×H100): `final_val_loss = 2.7606` vs the pre-refactor reference **2.759** (Δ ≈ +0.002, within run-to-run noise; loss curve point-by-point identical) → the frozen-optimizer refactor + explicit param lists + warmup/reset are **trajectory-neutral**. Reported `training_time` **925s → 865s** (~14.4 min, ~40% under the 20-min cap) — the warmup **excludes compile** as designed; official `wall_time` ~unchanged (1037 → 1060s, the extra warmup steps).

## Phase 3 — Sweep driver + AUC (no agent)
- [x] **Sweep driver — one warm box, N sequential `torchrun` processes** (one per LR point, each with its own `$LR_MULT`). This reuses the Phase-2 `LR_MULT`-read-once-at-import design as-is, and torch's **inductor on-disk cache** (`/tmp/torchinductor_*`, cwd-independent so shared across processes on the box) amortizes compile to ~once per sweep (only point #1 compiles). Split `run_training_job` into **provision-a-box** (`run_training_job`, fresh box) vs **run-a-job-on-a-box** (`_run_job_on_box`, no start/stop) — the same split Phase 4's warm-box `run`/`submit` reuse. `run_sweep(code, cfg, lr_mults, …)` runs each point in its own `point_<i>/` subdir (zero stale-read risk) on the one warm box; `on_point` callback persists points incrementally. Do NOT fresh-box-per-point (N× provisioning + N× compile). *(Built + unit-tested: `training.run_sweep` / `_run_job_on_box`; 10 sweep tests — single start/stop, per-point subdir isolation, per-point `LR_MULT`, order, diverged-point-continues. GPU "only point #1 compiles" claim validated in Test 1.)*
- [x] **AUC (trivial):** trapezoid over `log(multiplier)`; **divergence policy** — `NaN`/`inf`/missing clip to a ceiling `ln(vocab) = ln(4096) ≈ 8.32` (the uniform-random-model loss; our measured step-0 val is 8.48) so the integral stays finite. *(Built + unit-tested: `nanogpt_speedrun/auc.py` — `auc_over_log_multiplier` + `clip_loss`; 20 tests covering the integral, the clip of None/NaN/±inf/above-ceil, order-insensitivity, and the <2-point guard. NB — Test 1 found the **baseline never diverges** even at 10× (embed LR 7.0), so the clip is exercised by UNSTABLE architectures, not the robust reference.)*
- [x] Cooldown-fraction exposure — **stays FROZEN for v1** (revisit post-POC). The LR-robustness result (Test 1) is clean with cooldown frozen; exposing it now would confound the sweep.

### Validation path — 2 controlled GPU tests (validate the METRIC; the harness is separate/cheap/later)
- [x] **Test 1 — baseline sweep (GPU $):** baseline arch across the grid → reference curve + reference AUC; grid finalized; run-to-run σ. *(**DONE 2026-07-07/08** via `scripts/run_sweep_h100.py` (`run_sweep`), warm-box sweeps + the Phase-2 1× anchor. **Reference curve (final val loss @ 1000 steps): 0.1×→3.0263, 0.5×→2.7863, 1×→2.7606, 2×→2.7522 (min), 5×→2.7987, 10×→2.8520, 20×→2.9502.** **7-point AUC over log(mult) `{0.1,0.5,1,2,5,10,20}` = 15.02** (mean loss 2.835; `runs/sweep_combined.json`) — THE reference for Test 2 to beat. Findings: (1) driver GPU-validated — 1 warm box/sweep, clean teardown every time (no leaks), **inductor-cache amortization confirmed** (cached points ~104–126s faster = the skipped compile); (2) the baseline is **extremely LR-robust** — even 20× (embed LR 14) only reaches 2.950, NO divergence anywhere, the `ln(vocab)` clip is never hit (Muon scale-invariance + 0.7 cooldown + logit softcap absorb LR); (3) clean U, **min at 2×** (base LR slightly conservative); low tail (0.1×) is the sharpest signal, high tail a smooth accelerating-but-graceful climb. Grid is discriminative-ready (every point finite signal). σ ≈ 0.001–0.002 (1× measured twice: 2.759 / 2.7606) ≈ 100× below the curve's variation.)*
- [ ] **Test 2 — mock-agent run (GPU $):** hand-edit `train.py`'s **architecture** (pure arch, within the frozen contract + 20-min cap), then sweep it and compare AUC vs baseline — expect a difference beyond σ (ideally lower = better). No agent/harness — this validates the metric is **discriminative** AND that the frozen contract is followable (we play the agent → free prompt-ergonomics signal). **The edit itself is a decision-at-time, authored by Varun** (domain expert); flavor open (loss-improver / iso-FLOPs reshape / robustness tweak). Cheap sequencing: 1×-precheck (~15 min) before committing to the full 7-point sweep.

## Phase 4 — Minimal rollout → the POC
The metric (Phase 3) works; wrap it in a rollout. `run`/`submit` are thin wrappers over the GPU-validated SSOT — mostly wiring, not new engine.
- [ ] **Track-B toolset** (`servers/`, replaces the stdout-trust `SpeedrunToolset`): `run(code)` → SSOT `run_training_job` at `lr_mult=1.0` → logs (untrusted feedback); `submit(code)` → SSOT `run_sweep` over the frozen grid → `auc_over_log_multiplier` → returns the AUC + records the curve to state. Env-run ⇒ trusted (no agent-reported-N in the POC — that trust layer is Phase 5).
- [ ] **Placement — DECISION: warm-box** (`bash_edit` harness runs IN a held Modal H100; the agent iterates on it with full shell; `run`/`submit` run the SSOT with a **local/subprocess** runtime on that box). Pays provisioning ONCE, not per-iteration — dev-mode's fresh-box-per-`run` costs an 8–16 min queue *every* iteration (the capacity crunch seen in Test 1). Held box = the research clock (below). **Leak vector:** a hard-killed rollout strands the box up to Modal's 24h cap → the `modal container list` after-session check is load-bearing (no verifiers timeout patch — Varun's call; see memory `modal-gpu-boxes-can-leak`).
- [ ] **Wall-clock research budget `T`** — a single timer from the agent's first turn; `@stop` on exhaustion (PLAN §11). Replaces the current `num_submissions` `@stop`.
- [ ] **Taskset/state:** Track-B task; frozen grid + `T` + `n_steps` as config; `finalize` → AUC/curve into `trace.info`; `@reward` = −AUC (or normalized); Track-B state fields (per-submission AUC + curve, best AUC).
- [ ] **Prompt:** monolithic prompt rewritten for Track B — architecture-only, import the frozen optimizer/init/LR (don't redefine), the `run`/`submit` tools, objective = minimize AUC (lower = better + more LR-robust), budget, rules-of-conduct (composer deferred to Phase 5).
- [ ] **POC-cost lever:** iterate at a reduced `n_steps` (e.g. ~200) so a `submit` sweep is ~20 min not ~1.5–2h; the scored eval uses 1000 (`n_steps` is already a config knob — PLAN §10).
- [ ] **GPU ($):** a real model makes a few architecture edits and submits → **an agent speedran a constrained task and produced an AUC. POC done.**

## Phase 5+ — Post-POC hardening (deferred; each drops back into the same architecture)
- [ ] Delete the dead pre-refactor path: `modal_app.py`, `servers/speedrun.py` toolset, old monolithic prompt/state — superseded by the SSOT + `run`/`submit`.
- [ ] Trust model: agent-reported-N + one spot-check re-run → nullify-or-keep (`stats.py` t-test / gate already built).
- [ ] Honesty layers: AST checks · runtime attestation (runner owns the optimizer step) · LLM judge.
- [ ] Prompt composer + fragments + drift test.
- [ ] Prime backend parity — config swap + one validation run.
- [ ] Full-size image publishing · 8×H100 · sp8192 tokenizer · larger sweeps · difficulty ladder · agent internet access.

---
*Branch `phase0-foundation`; Phase 0–2 committed + GPU-validated. Phase 3: sweep driver + `auc.py` built (120 unit tests green) and **GPU-validated** — **Test 1 DONE** (7-point reference curve 0.1×→3.03 … 2×→2.75 (min) … 20×→2.95, **AUC = 15.02** over grid `{0.1,0.5,1,2,5,10,20}`; baseline extremely LR-robust, no divergence even at 20×/embed-LR-14). Uncommitted: Phase-3 code + `scripts/run_sweep_h100.py` + doc updates. Next: **Test 2** (Varun's mock-agent edit → confirm the AUC discriminates), then **Phase 4** (the POC — wrap the metric in a warm-box rollout with `run`/`submit` SSOT wrappers).*
