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
- [ ] **Sweep driver — one warm box, N sequential `torchrun` processes** (one per LR point, each with its own `$LR_MULT`). This reuses the Phase-2 `LR_MULT`-read-once-at-import design as-is, and torch's **inductor on-disk cache** (shared across processes on the box) amortizes compile to ~once per sweep (only point #1 compiles). Requires splitting `run_training_job` into **provision-a-box** vs **run-a-job-on-a-box** (the same split Phase 4's warm-box `run`/`submit` reuse). Do NOT fresh-box-per-point (7× provisioning + 7× compile).
- [ ] **AUC (trivial):** trapezoid over `log(multiplier)`; **divergence policy** — `NaN`/`inf` (e.g. 10× → embed LR 7.0 → blowup) clip to a ceiling `ln(vocab) = ln(4096) ≈ 8.32` (the uniform-random-model loss; our measured step-0 val is 8.48) so the integral stays finite. Unit-test the integral + the clip.
- [ ] Cooldown-fraction exposure — start frozen, revisit.

### Validation path — 2 controlled GPU tests (validate the METRIC; the harness is separate/cheap/later)
- [ ] **Test 1 — baseline sweep (GPU $):** baseline arch across the grid → reference curve + reference AUC. Run the **1× point twice** to get run-to-run σ (defines "noticeable" for Test 2). **Finalize the grid** here — learn whether the 0.02× / 10× tails give signal or a flat clipped noise floor (if the latter, tighten toward the middle where architectures differ).
- [ ] **Test 2 — mock-agent run (GPU $):** hand-edit `train.py`'s **architecture** (pure arch, within the frozen contract + 20-min cap), then sweep it and compare AUC vs baseline — expect a difference beyond σ (ideally lower = better). No agent/harness — this validates the metric is **discriminative** AND that the frozen contract is followable (we play the agent → free prompt-ergonomics signal). **The edit itself is a decision-at-time, authored by Varun** (domain expert); flavor open (loss-improver / iso-FLOPs reshape / robustness tweak). Cheap sequencing: 1×-precheck (~15 min) before committing to the full 7-point sweep.

## Phase 4 — Minimal rollout → the POC
- [ ] `bash_edit` harness, **warm-box placement** (the harness runs in a Modal GPU box; the agent iterates on it with full shell access; `run_training_job`'s fresh-box path is reserved for `verify`).
- [ ] **Wall-clock research budget `T`** — a single timer from the agent's first turn; `@stop` on exhaustion (PLAN §11).
- [ ] Existing monolithic prompt, lightly edited for Track B (composer deferred).
- [ ] Tool `run` — one training run at 1× multiplier on the warm box, returns logs (untrusted).
- [ ] Tool `submit` — env runs the full sweep on the warm box, returns the AUC.
- [ ] **GPU ($):** a real model makes a few architecture edits and submits → **an agent speedran a constrained task and produced an AUC. POC done.**

## Phase 5+ — Post-POC hardening (deferred; each drops back into the same architecture)
- [ ] Delete the dead pre-refactor path: `modal_app.py`, `servers/speedrun.py` toolset, old monolithic prompt/state — superseded by the SSOT + `run`/`submit`.
- [ ] Trust model: agent-reported-N + one spot-check re-run → nullify-or-keep (`stats.py` t-test / gate already built).
- [ ] Honesty layers: AST checks · runtime attestation (runner owns the optimizer step) · LLM judge.
- [ ] Prompt composer + fragments + drift test.
- [ ] Prime backend parity — config swap + one validation run.
- [ ] Full-size image publishing · 8×H100 · sp8192 tokenizer · larger sweeps · difficulty ladder · agent internet access.

---
*Branch `phase0-foundation` @ `42a4e98`; Phase 0–2 committed + GPU-validated (Phase 2 reconfirm: loss 2.7606 ≈ ref 2.759, training_time 865s excl compile); 90 unit tests green. Next: Phase 3 sweep driver + the 2-test metric-validation path.*
