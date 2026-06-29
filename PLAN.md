# nanogpt-speedrun — design & implementation plan

Status: **planning / early draft.** This document distills a long design brief into
durable notes for future sessions, then lays out a phased implementation plan. It is
deliberately opinionated where the brief left a decision open — every such call is
flagged **[DECISION]** with the reasoning, so it's easy to revisit.

The current repo is an *extremely rough* first cut. Treat the existing code as a
proof-of-concept of the plumbing (verifiers v1 taskset + Modal dispatch), **not** as
the design we're building toward. Several core ideas below are not yet implemented.

---

## 1. What this project is

An environment for measuring **how good a given LLM is at ML auto-research**. The
concrete task is a [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt)-style
speedrun: an LLM agent iteratively writes/edits GPT training scripts, runs them on GPU,
inspects results, and improves — aiming to reach a **target validation loss in minimum
end-to-end wall-clock time**.

We want to simulate what a *highly competent researcher* can do:
- **Maximum freedom to experiment** — full shell, free GPU access, smoke tests, scratch
  runs, write whatever code it wants. (Internet access is desirable long-term — real
  researchers read papers and try lots of things — but **out of scope for now**.)
- **A rigorous, tamper-proof submission process** — the single most important property
  is guarding against **reward hacking**. Experimentation is a sandbox; *submission* is
  a sealed, audited channel.

Built on **Prime Intellect's verifiers v1** framework (our fork lives at
`../verifiers`, package `verifiers.v1`). v1 gives us tasksets, swappable harnesses,
swappable runtimes, a typed message-graph trace, and reward/metric/stop decorators.
This doubles as an **RL training environment** (prime-rl trains on the returned traces),
not just an eval — so the reward shaping matters for more than leaderboards.

### Key difference from modded-nanoGPT

modded-nanoGPT times **training only**. We time **everything end-to-end**: torch.compile
time, training, *and* validation. Fast as possible, start to finish. (See §5 for the
nuance on how to time validation without perverse incentives.)

### Data / tokenizers (already set up)

- FineWeb (`sample-10BT`), tokenized with **SentencePiece**, two small vocabs to keep the
  vocab/embedding dimension from dwarfing the FLOPs:
  - `sp4096` — vocab 4096 (current default)
  - `sp8192` — vocab ~8192 (alternate)
- Shards are uint16 binary with a 256×int32 header (`tokenize_fineweb.py`), hosted on HF
  (`varunneal/fineweb-tokenized`): 50 train shards (~5B tokens) + a val shard.
- Baseline model: ~162M-param GPT (Muon for the 2D block params + AdamW for embed/head/
  scalars), RMSNorm, rotary, ReLU² MLP. See `nanogpt_speedrun/baseline.py`.

---

## 2. The core anti-reward-hacking idea (most important section)

The whole design hinges on a clean split between two surfaces:

| Surface | Who controls it | Properties |
| --- | --- | --- |
| **Experimentation** | the agent | full freedom: bash, GPU, edit any file, run anything, smoke-test, sweep |
| **Submission** | the *system* (frozen) | sealed val loop, sealed timing, signed artifacts, statistical verification |

The agent writes the model + training logic. It does **not** get to write — or touch at
submission time — the **validation loop**, the **data spec for val**, the **timing
instrumentation**, or the **artifact emission**. Those live in a *frozen runner* the
system injects at submission time.

### Artifacts: the unforgeable unit

A successful run produces a **log file artifact the agent may not tamper with**. The
artifact schema (the baseline script already gestures at this — `FINAL_VAL_LOSS:`,
`WALL_TIME:`) should be a consistent, machine-parsable dump of:

1. **The exact code** used to generate it (verbatim, hashed).
2. **The exact environment variables** used.
3. **Val-loss metrics** in a fixed, consistently parsable format (per-validation-step
   losses + final + timing).

**[DECISION] Sign artifacts, verify algorithmically — no LLM judge.** v1 ships an LLM
judge (`verifiers/v1/judge.py`) but we don't need it. Make verification deterministic:
the frozen runner emits the official metrics and **HMAC-signs** the artifact with a
secret the agent never sees (lives in the system/runner, injected out of band). The agent
can read artifacts but cannot forge a valid signature. Verification = recompute the
signature + recompute the stats. Cheap, deterministic, un-gameable.

### Why this matters concretely (current code is hackable)

Today `SpeedrunToolset.run_training` trusts the agent's script stdout: it greps for
`FINAL_VAL_LOSS:`/`WALL_TIME:` from text the **agent's own script printed**, and
`speed_reward` rewards off that. An agent can simply `print("FINAL_VAL_LOSS:0.0")`. The
plan replaces stdout-trust with **system-emitted, signed metrics from a frozen val loop**.

### How to freeze the val loop while keeping the script editable

The training script the agent writes must conform to a **contract** rather than being
fully free-form *at submission time*:

- The agent defines the model, optimizer wiring, training step, LR schedule, # steps.
- The **validation function, val-data loading, timing, validation cadence, and metric
  printing come from a frozen module** (`runner.py` / `harness_eval.py`) that the
  *submission runner* supplies — even if the agent has a local copy, the official run
  uses the system's copy. The agent calls into it; it cannot redefine it.
- The submission runner stitches the agent's script into the frozen scaffold in a fresh
  sandbox the agent does not control, runs it, and the **frozen code** (not the agent's)
  prints + signs the official metrics.

This keeps experimentation maximally free (during scratch runs the agent can do anything,
including its own fake val loop for fast iteration) while the **official number can only
come from the sealed path**.

---

## 3. The tracks (increasingly constrained)

The brief describes a progression. **[DECISION] One Taskset, a `track` config flag**
selecting the variant, rather than 2–3 separate packages — they share ~90% of the
machinery (frozen runner, signing, stats, data). Split into packages only if they
diverge hard.

### Track A — "open speedrun" (the current rough draft, ≈ modded-nanoGPT)

- Agent has full freedom over the entire training script.
- Goal: minimum end-to-end wall-clock to reach the target val loss.
- Submission: N signed run artifacts; verified mean below target (§6); reported value =
  mean wall-time.
- This is the baseline environment and the first thing to get fully working.

### Track B — "architecture research / LR-sensitivity" (the novel extension)

The interesting research contribution. Constrain the agent so it's *only* doing
**architecture** research, and measure **learning-rate robustness** of the architecture.

**Frozen / not allowed to touch (in addition to Track A's frozen val loop):**
- The **optimizers** (Adam + Muon definitions *and* their hyperparameters).
- The **base learning rate** (the per-parameter LRs in the baseline).
- The **initialization scale** + weight-init scheme (co-tuned with LR — must be frozen
  too, or the LR-sensitivity measurement is confounded).

**Allowed to touch:**
- The **architecture** (depth/width, head dim, MLP ratio, norm placement, etc.).
- **# steps**.
- **[DECISION — tentative]** *maybe* the **cooldown fraction** (the one LR-schedule knob:
  schedule is steady-then-cooldown; cooldown fraction is the only exposed dial). Leaning
  toward exposing it, but not committed — start with it frozen, revisit.

**The metric: area under an LR-sensitivity curve.** We sweep a **held-out set of LR
multipliers** (not random — a fixed held-out grid), e.g.
`{0.02, 0.05, 0.1, 0.5, 1, 2, 5, 10}×`. The multiplier scales **both Adam and Muon LRs
across all parameters** (it multiplies the per-param LRs uniformly). We run the agent's
architecture at each multiplier.

- **x-axis:** LR multiplier (log-spaced).
- **y-axis:** **[DECISION] final val loss at a fixed compute budget** (fixed # steps or
  fixed wall-time), *not* time-to-target. Rationale: at bad LR multipliers the target may
  never be reached, making time-to-target undefined/infinite and the AUC ill-posed. Final
  loss at fixed budget is always well-defined. (Alternative considered: time-to-target —
  cleaner story but breaks at the tails. Keep as a possible secondary metric.)
- **Score:** integrate val loss over **log(LR multiplier)** → **AUC**. Lower AUC = better
  *and* more LR-robust architecture. This measures an architecture's sensitivity to /
  robustness against learning rate.

**Track B submission** = a bundle of signed artifacts, one per held-out LR multiplier,
plus a **tamper proof** that the agent did not modify the frozen optimizer / init / base
LR (see §4).

---

## 4. Enforcing the Track B constraints (tamper detection)

Two complementary mechanisms; use both:

1. **Frozen modules, not editable sections.** Put the optimizer defs, init scheme, and
   base per-param LRs in a **separate frozen module** the submission runner supplies (same
   trick as the val loop). The agent's script *imports* `Adam`, `Muon`, `init_weights`,
   `BASE_LRS` from the frozen module; the official run uses the system copy. Then "did the
   agent touch the optimizer" is enforced by construction — there's nothing to diff.
2. **Diff / AST check as backstop.** If some optimizer wiring must live in the agent's
   file, the runner does an AST-level comparison of the relevant nodes against the frozen
   reference and rejects the submission on mismatch. Cheaper to reason about if mechanism
   (1) covers most of it.

The LR multiplier is applied by the **frozen runner**, not the agent — the agent never
sees or sets it during a sweep; it's injected per-run.

---

## 5. Timing & validation cadence

The brief flagged a real tension: timing validation end-to-end could perversely penalize
validating between steps. Resolution:

**[DECISION] Time everything end-to-end (compile + train + val), but enforce a fixed,
frozen validation cadence** — e.g. validate **every X = 250 steps and always at the end**.
Because cadence is fixed and frozen, val time becomes a uniform overhead nobody can game
(can't skip val to look faster; can't validate constantly to cherry-pick). The
current baseline validates on a variable schedule (`125`, then `25` near the end) and
prints its own metrics — that schedule + the metric printing **move into the frozen
runner**.

- Compile time counts (it's real wall-clock the researcher pays).
- The official wall-time is measured by the frozen timer, not the agent's `time.perf_counter`.

---

## 6. Submission & statistical verification

A submission is **N run artifacts**, not one. Training is noisy; one lucky run below
target is not a real result.

- **Loss test:** verify with statistical confidence that the *true mean* final val loss
  is below the target. Use a **one-sided test** on the N per-run final losses (sample mean
  + std → one-sided t-test, reject if `p < 0.05` that mean ≥ target). modded-nanoGPT has
  the standard formula/snippets for exactly this — reuse that approach.
- **Reported value (the score):** the **mean wall-time across the N runs** — *only valid
  if the loss test passes*. If it fails, the submission is rejected (no time credit).
- **Min N:** enforce a floor (TBD, e.g. ≥ 3–5) so the test has power.
- All N artifacts must be **signed** and their **code hashes must match** the submitted
  code (all runs are the same script).

The agent's end goal is therefore: produce a script + a bundle of signed runs whose
verified mean loss clears the target, minimizing mean wall-time. The baseline script
corresponds to a reference artifact bundle.

---

## 7. Infrastructure: Modal vs. alternatives

The brief leans **away from Modal** as the primary interaction surface (fiddly to work
with) and toward "give the agent an H100 + SLURM/sbatch, or just exec."

### What exists today (the "dispatch" pattern)

The harness runs in a cheap CPU runtime; the agent calls a custom `modal_run_training`
MCP tool that dispatches to a **separately deployed** Modal app
(`modal deploy modal_app.py`, looked up via `modal.Function.from_name`). Two-tier: the
GPU lives behind a tool, not under the agent's shell. The agent can't smoke-test freely —
every GPU touch goes through one heavyweight tool with a submission counter. **This
conflicts with the "maximum experimentation freedom" goal.**

### Key framework fact — runtimes are interoperable by config (verified)

**v1's `Runtime` is a backend-agnostic contract; the concrete backend is one config
field.** The harness and taskset depend *only* on the abstract `Runtime` (`start`/`stop`/
`cleanup`, `run`/`run_background`, `run_uv_script`, `read`/`write`, `expose`). `env.py`
selects the runtime purely from `--harness.runtime.type` (or toml
`runtime = { type = ... }`); harness/taskset code never changes. There are **exactly four
backends**, all with a `gpu` knob:

| backend | where | GPU | local-testable | provisioning |
| --- | --- | --- | --- | --- |
| `subprocess` | your machine | needs local GPU | yes | none |
| `docker` | local container | `--gpus` (needs nvidia-container-toolkit) | yes (local GPU) | none |
| `prime` | remote sandbox | `gpu_type`/`gpu_count` | no (needs creds/capacity) | auto, **fresh per rollout**, 24h cap |
| `modal` | remote function | `gpu` spec | no | auto, per rollout |

So **`modal ↔ prime ↔ docker ↔ subprocess` is a one-line config swap with identical
training code/env** — genuine, by-design interoperability. This is the boon.

**Three caveats (all confirmed by reading the source):**

1. **No SLURM backend.** Only the four above. A SLURM/sbatch runtime is *pluggable* — write
   a `Runtime` subclass implementing the ~8-method contract — but it does **not** exist.
   Real work item; do it only if we target an owned cluster.
2. **The current env throws the interop away.** `modal_run_training` is a bespoke tool
   calling a *separately-deployed* Modal app via `modal.Function.from_name` — it **bypasses
   the Runtime layer** and is hardcoded to Modal, so it gets zero interop. **Interop is only
   "free" if GPU execution is routed through the Runtime abstraction**, not a hand-rolled
   tool. That's the design change, not a config flip.
3. **Per-rollout provisioning, no reuse knob.** `prime`/`modal` spin up a fresh sandbox/
   function on `runtime.start()` and tear it down on `stop()`; there's no "reuse one
   persistent box." Fresh-box-per-run is a *feature* for submission tamper-proofing
   (clean room) but costs provisioning time, and means holding a GPU for an entire
   think-heavy rollout is wasteful.

### Testing story (your stated pain)

Modal really is easier for "just run the baseline" (invoke a deployed function) vs prime
(provision a sandbox: creds/capacity/region). This is **independent of the interop** above.
For *local, no-remote* testing use `subprocess` or `docker --gpus` — both need a local GPU;
with no local GPU, remote is mandatory regardless of backend. The fix is exactly the
backend-as-config design: don't commit to one backend.

### [DECISION] Backend-agnostic, routed through the Runtime; default modal-dev / prime-prod

- **Don't hardcode a backend.** Make the GPU backend a single config knob and route all GPU
  execution through the v1 `Runtime` (drop the bespoke `modal.Function.from_name` path).
  Then: **`modal` for dev/testing** (resolves the "just run the baseline" pain),
  **`prime` for prod**, **`docker`/`subprocess` for local-GPU dev** — same code path.
  (Supersedes the earlier "prefer prime" lean: we don't have to choose, and shouldn't.)
- **SLURM** stays a *possible* future `Runtime` subclass, not a near-term assumption.

### [DECISION] Decouple experimentation from submission, GPU behind a per-run runtime

Two ways the GPU can be wired; pick the second:

- *(A) Harness runs IN a GPU runtime* (`--harness.runtime.type prime --harness.runtime.gpu
  H100`): agent gets raw bash on the H100 — max freedom — but **holds a GPU for the whole
  rollout** (idle while it reads logs / thinks / edits) and re-provisions per rollout.
  Expensive.
- **(B) Harness runs cheap (subprocess/CPU); GPU lives behind a per-run tool** that spins up
  a backend-selected `Runtime`, writes the script + frozen runner into it, runs `torchrun`,
  collects the signed artifact, and tears down. GPU is held *only during a run*; backend is
  one config knob; each run is a clean room (great for tamper-proof submission).

Give the agent **two paths over (B)**: an **unlimited/cheap "scratch run"** (smaller/faster,
no signing, for smoke tests — preserves the experimentation freedom the brief demands) and a
**budgeted "submit run"** (full frozen val loop, signed artifact, counts against budget).
This keeps smoke-test freedom *and* cost control *and* reward-hacking rigor.

Whatever the backend: experimentation freedom and submission rigor are *independent* of it.
The frozen-runner + signing design works on any runtime.

---

## 8. Mapping to verifiers v1 (how the pieces land)

- **Taskset** (`taskset.py`): owns tasks, tools, rewards, metrics, stops; a `track` config
  field selects A vs B. Reads target loss, budget, sweep grid from config.
- **`setup(task, runtime)`**: provision the frozen runner + frozen modules + baseline +
  data spec into the runtime before the agent starts.
- **Toolset(s)** (`servers/`): two tools over a backend-selected `Runtime` (§7 option B) —
  a cheap unlimited **`scratch_run`** (smoke tests) and a budgeted **`submit_run`** (sealed
  frozen val loop + sign + record). Both spin up / tear down a GPU runtime per run rather
  than calling the bespoke `modal.Function.from_name` path.
- **Harness:** `bash_edit` (bash + edit + MCP) — already the default; good fit. The agent
  gets a real shell. (`SUPPORTS_MCP = True`.)
- **`finalize(task, trace, runtime)`**: scrape signed artifacts from the runtime, verify
  signatures + stats, copy structured results into `trace.info` (state is transient).
- **`@reward`**: from the **verified** submission only (Track A: speedup vs baseline given
  the loss test passes; Track B: −AUC or a normalized transform).
- **`@group_reward`**: relative "fastest/best in group" across a task's rollouts — useful
  RL signal (already prototyped as `fastest_in_group`).
- **`@stop`**: submission-budget exhaustion (already prototyped as `budget_exhausted`).
- **State** (`SpeedrunState`): per-rollout run records, best result, counts.

---

## 9. Phased implementation plan

Rough ordering; each phase should leave the env runnable.

**Phase 0 — Route GPU through the Runtime (backend-agnostic).** Replace the bespoke
`modal.Function.from_name` dispatch with a tool that runs `torchrun` via a config-selected
v1 `Runtime` (§7 option B). Confirm the *same* code runs the baseline end-to-end on `modal`
(dev) and `prime` (prod) by flipping `runtime.type`. No backend lock-in; SLURM deferred to a
future custom `Runtime` subclass.

**Phase 1 — Frozen runner + signed artifacts.** Split `baseline.py` into *agent-editable*
(model/optim-wiring/train-step/schedule/#steps) vs *frozen* (val loop, val data, timing,
cadence, metric emission, HMAC signing). Build the artifact schema + signer + a
deterministic verifier. Replace the stdout-trust path. This kills the current reward hack.

**Phase 2 — Submission flow + stats.** The `submit` channel: N runs of one script in the
sealed scaffold → signed bundle → one-sided t-test vs target → mean wall-time. Wire the
submission budget here. Reward = verified speedup.

**Phase 3 — Track A polish.** Prompts, rewards, group rewards, metrics, stop conditions;
make `vf-eval` produce sensible traces. This is a complete, un-hackable open-speedrun env.

**Phase 4 — Track B (constrained / LR-sweep).** Frozen optimizer/init/base-LR modules +
tamper backstop; LR-multiplier sweep driver in the frozen runner; AUC scoring; per-track
prompt + config flag. Decide cooldown-fraction exposure here.

**Phase 5 — later / nice-to-have.** Internet access for the agent (paper reading); the
`sp8192` tokenizer variant as an alternate task; larger sweeps; difficulty ladder.

---

## 10. Open questions / [DECISION]s to revisit

- **Infra backend — RESOLVED (don't lock in):** v1 runtimes are interoperable by config
  (`modal`/`prime`/`docker`/`subprocess`, all GPU-capable) — so route GPU through the
  `Runtime` and keep backend a config knob: modal for dev, prime for prod. SLURM is *not* a
  backend; it's a future custom `Runtime` subclass if we ever target an owned cluster. The
  current bespoke Modal-dispatch tool must be replaced to actually get this (Phase 0).
- **GPU wiring (open):** confirm option B (GPU behind a per-run tool) over option A (harness
  in a GPU runtime) once we measure provisioning latency/cost on prime — A may be acceptable
  if per-rollout sandbox spin-up dominates anyway.
- **Target val loss:** TBD — set once the baseline + frozen runner are stable and we can
  measure a real reference time.
- **Track B y-axis:** committed to *final loss at fixed budget* over *time-to-target*
  (tails are ill-posed) — but worth empirically sanity-checking once Track A works.
- **Cooldown fraction in Track B:** expose as the one schedule knob, or freeze it? Start
  frozen, revisit.
- **N (min runs per submission)** and the exact test (t-test vs the modded-nanoGPT
  formula): pin down in Phase 2.
- **LR-multiplier grid:** finalize the held-out values + spacing for Track B.
- **One package vs several:** start single-package with a `track` flag; split only on hard
  divergence.

---

## Appendix — current repo state (for orientation)

```
nanogpt_speedrun/
├── baseline.py          # standalone training script — to be split into editable/frozen (Phase 1)
├── prompts.py           # SYSTEM_PROMPT, TASK_PROMPT
├── state.py             # SpeedrunState
├── servers/speedrun.py  # SpeedrunToolset.modal_run_training — TRUSTS AGENT STDOUT (hackable; Phase 1/2 replaces)
└── taskset.py           # Taskset: rewards/metrics/stops (speed_reward currently off unsigned stdout)
modal_app.py             # separately-deployed Modal GPU app (dispatch pattern; revisit in Phase 0)
tokenize_fineweb.py      # FineWeb → signed uint16 shards (done; sp4096 + sp8192 on HF)
```

Known gaps vs. this plan: no frozen runner, no artifact signing, no statistical
submission, no Track B, GPU is behind a dispatch tool rather than under the agent's shell.
</content>
</invoke>
