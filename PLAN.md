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
- **A useful validation contract on submission** — the goal isn't an airtight anti-cheat; it's
  to catch *unintentional* reward hacking and make the boundary **legible** to honest agents
  (§2). Experimentation is free; *submission* is re-run and checked.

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

## 2. The validation contract (core design)

**Framing — a useful contract, not an adversarial-proof anti-cheat.** The goal is *not* to make
cheating impossible. It is to give a **clear, useful validation contract**: an agent that cheats
**unintentionally** (a subtle leak, a tampered timer, an accidental optimizer override) is caught
and told "this submission isn't valid," and the boundary is **legible** so honest agents know
where the lines are. A determined adversary that works hard to bypass the checks is an
*interesting, expected* failure mode of an open research environment — to be hardened later, not
prevented now. Everything below is built to that bar: gentle and legible, not airtight.

The trust model is **"never trust an agent-emitted number; re-derive the score by re-running
the code."** The agent writes its **own full `train.py`** however it wants (max freedom). Its
in-session runs produce logs the agent reads for its own guidance — we trust none of them. The
official score for a submission comes from **`verify` re-executing the submitted code** and
measuring loss + time itself.

| Layer | Role |
| --- | --- |
| **Agent's `train.py`** | full freedom — any architecture, optimizer, schedule, loop, logging, tricks |
| **Frozen runner** (injected into the sandbox) | brackets the run: starts/stops the official **timer** (script-start → script-exit) and runs the frozen **`validate()`** to produce the official loss. That's it — no checkpoint saving, no signing. |
| **`verify`** | the trust anchor: **re-runs the submitted code** in a clean network-controlled sandbox under the runner, on pinned hardware, and reads loss + time off the runner. |

The load-bearing idea: **verification is re-execution, not auditing a stored artifact.** Because
we re-run the code from its own random init, the **numeric** threats collapse (the honesty
threats — leakage etc. — are handled separately and only best-effort, see "Code honesty" below):

- **Faked loss/time** (`print("FINAL_VAL_LOSS:0.0")`) — irrelevant; we re-run and measure.
- **Smuggling a pretrained model** — impossible; a clean re-run starts from the init *defined in
  the code*, with no access to prior runs and no/controlled network, so there's no checkpoint to
  load. This is why we **don't need** checkpoint storage, weight re-validation, step-0 anchors,
  trajectory checks, or HMAC signing — the whole subsystem from earlier drafts is gone.
- **Non-determinism** — handled by the N-run statistical test (§6), not by exact reproduction.

**Why re-run over store-and-re-validate (the design we dropped):** runs happen on **transient**
modal/prime sandboxes (both terminate on teardown; neither v1 runtime mounts a persistent
volume), so storing checkpoints would mean building external storage + paying GB-month costs +
managing lifecycle. Re-run stores only the **code** (kilobytes) and keeps nothing provisioned.
It also can't re-derive *time* from stored weights anyway. Re-run is cheaper, simpler, and
strictly more verifiable. (Store-and-re-validate stays a possible "gold-standard" spot-audit to
revisit later, not the core flow.)

### What an artifact is

Just **the code + env + the agent's own reported numbers/logs** (untrusted, for the agent's
use). No weights, no signature. A "smoke test" is any run; nothing distinguishes it from a
"real" run except whether the agent later submits that code. Correctness is established only
when `verify` re-runs it.

### Lenient validation (free structure for the agent)

`verify` does **not** parse or police the agent's output. The script may print train-loss
curves, timing, debug logs — anything — with no penalty. The only official numbers are what
*our* runner measures on re-run (timer + frozen `validate()`); everything else the script does
is ignored.

### How `verify` works

**[DECISION] The headline score *is* the agent's submitted artifact; `verify` can only
nullify it.** The agent runs its script N times itself and submits that artifact (its reported
losses + times). **The score is computed from the agent's N** — mean wall-time, conditional on
its N passing the loss test (§6). `verify` does **one** spot-check re-run on clean pinned
hardware whose *only* job is a binary gate: if the re-run's loss is within ~1–2 std of the
claimed distribution *and* its time agrees, the artifact stands as scored; if it diverges, the
result is **nullified** (rejected, no credit — caught fabrication). The re-run does **not**
replace the agent's numbers; it just decides whether to keep or void them. Cheap (one run), and
enough to catch a script that prints fake numbers or relies on smuggled state.

*Residual:* the agent could report its best K of many runs (an optimistic distribution); one
re-run only partly catches that. If it proves gameable, the stricter fallback is to have
`verify` run the full N itself (those become the sample, zero trust) — kept as an option, not
the default.

### The wrapping mechanism — `train.py` is the entrypoint; it imports `frozen_runner`

**[DECISION] `train.py` is the torchrun entrypoint and `import frozen_runner`** (rather than a
runner `runpy`-ing the agent's script). This is torchrun-native — every rank runs the same
`train.py` — and the "leave the model where we can validate it" contract becomes an *explicit
call*, not magic. `frozen_runner` exposes:

- `get_train_loader()` — the (train-only) data stream. The agent never receives the val set.
- `timer` — start/stop bracketing **script-start → script-exit** (the official wall-time).
- `validate(model)` — loads the held-out val set *inside frozen code*, calls `model(inputs) ->
  logits`, and computes the CE **itself**; the val targets never enter the agent's namespace.
- `finish(model)` — the agent's explicit "I'm done; score this model" call (runs final
  `validate`, stops the timer, emits the result).

**[DECISION] Model contract = `model(inputs) -> logits`; `frozen_runner` owns the val CE.** The
model's forward returns logits; **the agent's code never touches validation or val targets**, and
`validate()` computes cross-entropy against the held-out labels frozen-side. Rationale: keeps the
loss reduction *ours* (which makes the non-causality concern, §"Code honesty", more legible) and
the val targets entirely out of the agent's hands. The agent still computes its *training* loss
however it likes (CE from the same logits — a one-liner). Mild cost: `validate` chunks the logits
to bound memory (vocab×seq×batch). (We can revisit a `(inputs, targets)->loss` split later.)

Because **`verify` controls `frozen_runner` on the re-run**, `timer`/`validate` are trustworthy
there regardless of what the agent did in its own session runs — the official measurement is the
clean re-run.

### Code honesty — what re-run can't catch

Re-run proves the *numbers* are real, but a cheat that **reproduces deterministically** sails
through it. Three classes, in increasing difficulty:

1. **Monkeypatching the timer / `validate()` / torch internals.** On the official re-run the
   runner owns the timer + `validate()` (and the subprocess-isolation hardening above runs them
   out of the agent's reach), so patching them in-process doesn't move the official numbers.
   Patching *torch* to leak (e.g. non-causal attention) is model-level cheating → (3).
2. **Reading the val targets / labels.** The runner owns the val set; `train.py` is handed only
   the train stream, so legitimately it has no val labels. Reaching the val shard on disk is a
   red flag — statically detectable (it references the val path) and a judge target.
3. **Non-causality / future-token leakage** *(the hard one)*. A model that attends to future
   tokens or smuggles the label into its own input gets a real low loss that **reproduces on
   re-run** — re-run cannot catch it, and there is **no clean fix**. We make an honest go and
   **flag**, rather than guarantee.

**Layered, deliberately superficial checks** — the point is to make the boundary *legible* (an
honest agent knows what's off-limits; a violation is unambiguous), not to be airtight:

- **Static / AST** (cheap, deterministic, early): reassignment of frozen symbols (timer,
  `validate`, torch ops), references to the val-data path, obvious red flags.
- **LLM judge** (staged, *later* — not an early phase): the v1 judge (`verifiers/v1/judge.py`)
  reads `train.py` and reasons about leakage / non-causality / monkeypatching — best-effort,
  flags suspicious code. This is a **different axis** from the numbers: the judge never scores
  loss/time (those stay algorithmic via re-run), only code honesty.
- **The prompt** (§9): a rules-of-conduct fragment forbids it outright, so honest agents comply
  and the rules are on record.

**Philosophy:** these are layered *deterrents* that signal the boundary, not a sound defense. An
agent that tries hard to bypass them is itself an interesting, expected failure mode of an
open-ended research environment — to be **hardened later**, not solved now. (Especially (3):
flag it, don't pretend to have closed it.)

---

## 3. The tracks (increasingly constrained)

The brief describes a progression. **[DECISION] One Taskset, a `track` config flag** selecting the
variant, rather than 2–3 separate packages. **[DECISION] Track B is the superset; build it directly
and Track A falls out as a subset.** Track B's frozen runner (frozen optimizer / init / base-LR +
runner-injected LR multiplier) is the full machinery; **Track A is the same runner where the agent
simply doesn't import the frozen optimizer module** — nothing extra to build, and none of "build the
open track first, then bolt constraints on later." They share ~90% of the machinery (frozen runner,
re-run `verify`, stats, data) *by construction*. Split into packages only if they diverge hard.

**Hardware & reference numbers (measured).** **[DECISION] Initial target = 1×H100** (8×H100 is a
*later phase*). With `TRAIN_STEPS = 1000`, the 1×H100 baseline runs in **~17 min** and reaches **val
loss 2.759** — the measured reference (§10). (`taskset.py`'s `target_loss=3.28` / `baseline_time=600`
are stale placeholders on the dead pre-refactor path — Phase 5 deletes it — and the v1 score is the
AUC (§3), so `baseline_time` isn't the scored quantity anyway.) The baseline's 8-GPU assumptions
(batch size, Muon all-gather) work at `world_size=1`. **`TRAIN_STEPS` is a config hyperparam (=1000)** —
short runs make smoke-testing cheap (§10 testing).

### Track A — "open speedrun" (the current rough draft, ≈ modded-nanoGPT)

- Agent has full freedom over the entire training script.
- Goal: minimum script wall-clock (§5) to reach the target val loss.
- Submission: agent reports its N runs; `verify` spot-checks with one re-run, confirms mean
  loss < target (§6), scores mean wall-time.
- **Track A = Track B's runner with the agent not importing the frozen optimizer** — open freedom
  over the whole script. Built *as a subset of* Track B, not before it (§ build order above).

### Track B — "architecture research / LR-sensitivity" (the novel extension)

The interesting research contribution. Constrain the agent so it's *only* doing
**architecture** research, and measure **learning-rate robustness** of the architecture.

**Not allowed to touch (in addition to the frozen `validate()` everyone uses):**
- The **optimizers** (Adam + Muon definitions *and* their hyperparameters).
- The **base learning rate** (the per-parameter LRs in the baseline).
- The **initialization scale** + weight-init scheme (co-tuned with LR — must be frozen
  too, or the LR-sensitivity measurement is confounded).
- The **batch size / tokens-per-step** *and* the **# of steps** — together they *are* the fixed
  compute budget. **[DECISION] Freeze both so "fixed # steps" is a coherent fixed *token* budget**
  (fixed steps × fixed tokens/step = fixed tokens); if batch size floated, the step count would no
  longer pin the budget (double the batch → 2× the compute at the same step count). Batch size is
  also LR-coupled, so freezing it is doubly required for a clean LR-sensitivity measurement.

**Allowed to touch:**
- The **architecture** (depth/width, head dim, MLP ratio, norm placement, etc.).
- The **param → optimizer assignment** — which optimizer each weight belongs to (see below). A
  binary per-weight choice; legitimately part of architecture design.
- **[DECISION — tentative]** *maybe* the **cooldown fraction** (the one LR-schedule knob:
  schedule is steady-then-cooldown; cooldown fraction is the only exposed dial). Leaning
  toward exposing it, but not committed — start with it frozen, revisit.

**Param → optimizer assignment = the agent's one binary choice per weight (DECISION, revised).**
The *optimizer machinery* is frozen — the `Muon`/`AdamW` definitions, their hyperparameters, the
base LRs, the weight init, and the compute budget live in `frozen_optimizer` and the agent imports
(does not redefine) them. What the agent still controls is *which* optimizer each weight goes to: it
passes **explicit param lists** to the frozen `Muon(...)` / `AdamW(...)`. This is one binary choice
per weight and is legitimately architecture design (a new weight the agent introduces has to be
placed *somewhere*), so it stays with the agent rather than being auto-derived. The reference
`train.py` writes those lists explicitly — 2D hidden matrices → Muon; the embedding, the output
head, and all 1D gains+biases → AdamW (the calibrated baseline's split) — so adding a weight is a
conscious "→ Muon"/"→ AdamW" decision. (Deliberately **not** an automatic "all 2D → Muon" rule: the
embedding and `lm_head` are 2D yet belong on AdamW, so a shape rule would misroute them and break
the 2.759 reference.) The LR-sensitivity measurement stays clean because the frozen *machinery*
(defs / hyperparameters / base LRs / init / budget) — not the assignment — is what's held fixed
across the sweep.

**The metric: area under an LR-sensitivity curve.** We sweep a **held-out, fixed grid of LR
multipliers** — finalized (Test 1) as **`{0.1, 0.5, 1, 2, 5, 10, 20}×`** (log-spaced, one order of
magnitude each side of the calibrated 1×, with a 20× reach into the high tail where an unstable
architecture diverges). The multiplier scales **both Adam and Muon LRs across all parameters**
(it multiplies the per-param LRs uniformly). We run the agent's architecture at each multiplier.

- **x-axis:** LR multiplier (log-spaced).
- **y-axis:** **[DECISION] final val loss at a fixed 1000 steps** (= a fixed **token** budget, since
  batch size is frozen — see the constraints above; 1000 steps ≈ a 17-min 1×H100 baseline, §10), *not*
  time-to-target and *not* fixed wall-time.
  Rationale: fixed-tokens is deterministic and hardware-independent, and keeps validation-overhead +
  hardware speed *out* of the y-value; at bad LR multipliers time-to-target is undefined/infinite
  (the AUC ill-posed). (Fixed wall-time — rejected: drags validation cost + hardware speed into the
  score. Time-to-target kept as a possible secondary metric.)
- **Score:** integrate val loss over **log(LR multiplier)** → **AUC**. Lower AUC = better
  *and* more LR-robust architecture. This measures an architecture's sensitivity to /
  robustness against learning rate.

**Track B submission** = the agent runs its architecture at every held-out LR multiplier (the
7-point grid) and reports the full curve; `verify` **re-runs a sampled subset (~3 of the points)** —
the runner injects the multiplier — to spot-check the reported curve, plus the **static check**
that the agent did not modify the frozen optimizer / init / base LR (see §4). No need to re-run
the whole sweep.

---

## 4. Enforcing the Track B constraints (tamper detection)

Track B keeps the same "agent writes its own `train.py`" freedom as Track A, but adds the
constraint that the agent **must not touch the optimizer, weight init, or base LR** — only
architecture.

**Is an AST check sufficient?** *As a superficial first layer for now — yes; as a guarantee —
no.* Python is dynamic: `getattr`/`setattr`, `globals()`, `exec`/`eval`, runtime monkeypatching
(`Muon.step = ...`), subclass-and-override, and string-built attribute access all slip past
static analysis. So AST tells the model where the line is and catches the obvious; it does **not
prove** the running optimizer *is* the frozen one. Per the project philosophy (layered,
deliberately superficial deterrents — §2), that's acceptable: a determined bypass is an
interesting, expected failure mode to harden later, not solve now. Layers, cheapest first:

1. **Frozen imports + static (AST) check.** Require the agent to obtain optimizer/init/base-LR by
   importing the frozen `Muon` / `Adam` / `init_weights` / `BASE_LRS`; `verify` checks they're
   imported, not shadowed/redefined, and called with frozen args (no overridden LR/betas/init
   scale). Catches the obvious; signals the boundary.
2. **One cheap runtime attestation (closes the big AST holes).** Have the **frozen runner own
   the optimizer step**: it hands the agent the frozen optimizer/init and, during the run,
   records the actual optimizer **types** + per-group **LRs** and asserts they equal
   `BASE_LRS × injected-multiplier`. This catches dynamic reassignment/monkeypatching that AST
   can't see, for near-zero effort, and fits Track B's more-constrained nature (the runner
   already injects the LR multiplier, next item). Still gameable by a determined adversary (e.g.
   a model that re-implements a different update internally) — full robustness is future work.
3. **LR multiplier is runner-injected.** The multiplier is applied by the frozen runner, never
   set by the agent — the script reads base LR from the frozen module; the runner scales it per
   re-run.

(Track A doesn't restrict optimizer/init, so it skips all of this and relies only on re-run +
the §2 honesty layers.)

---

## 5. Timing & validation cadence

**[DECISION] Time is a per-run *constraint*, not the score.** The score is loss-based (Track B AUC:
final val loss at 1000 steps, §3) and time-independent — the linchpin that keeps compile/hardware
timing out of the score. Time enters only as a **per-run admissibility constraint**: a submitted run
must complete its **1000 steps in ≤ 20 minutes of *training time*** on the reference 1×H100. Because
LR barely changes step cost, this is effectively an *architecture* constraint — an arch that can't do
1000 steps in 20 min is inadmissible at every LR point. (Headroom: the baseline's true training time is
≈14 min at 1000 steps, so 20 min allows a ~40%-more-expensive-per-step architecture.)

**[DECISION] Training time excludes torch.compile and validation — modded-nanoGPT's convention.** The
20-min budget counts *only* the training steps: (a) **compile is excluded** by warming up kernels then
resetting the model to its init *before* starting the clock (modded-nanoGPT `train_gpt.py` 2077→2105→
2122); (b) **validation is excluded** by bracketing each val between `cuda.synchronize()` timestamps.
The reference `train.py` already brackets out val; the warmup+reset (to exclude compile) is the one
piece to add (Phase 2). Excluding compile is deliberate — it's a one-time fixed cost that doesn't help
reach lower loss, so counting it would only penalize using `torch.compile`, which every serious run does.

**[DECISION] Honor system for v1 — no dedicated timing runner.** The agent's own `train.py` measures and
reports its training time (à la modded-nanoGPT's `train_time:` print); we *trust* it is ≤ 20 min rather
than build a measurement/enforcement harness. `frozen_runner`'s import→finish `wall_time` stays an
*informational* number (it includes compile + val), not the budgeted quantity. (Post-POC, a dedicated
runner can measure/enforce the cap.)

**Distinct from the rollout research clock (§11).** The 20-min cap bounds *one run*; the §11 wall-clock
research budget bounds the *whole rollout* (all runs + iteration). Compile counts toward the rollout
clock (real time on the held box) but *not* toward a run's 20-min training cap.

**Validation cadence.** The frozen `validate()` runs at the fixed 1000th step (the scored loss) and at a
runner-owned periodic cadence for the agent's feedback (moves out of `train.py` into the runner, Phase 2;
the current baseline's variable `125`-then-`25` schedule goes with it). `torch.compile` caching is left
warm within a rollout — a fixed-architecture LR sweep compiles once and reuses it across all LR points.

---

## 6. Submission & statistical verification

A submission is **one script, evaluated over N runs**, not one run. Training is noisy; one
lucky run below target is not a real result. The agent runs its script N times and reports the
losses + times; `verify` does **one** spot-check re-run to confirm they're honest (§2).

- **Loss test:** confirm with statistical confidence that the *true mean* final val loss is
  below target. **One-sided test** on the agent's N reported final losses (sample mean + std →
  one-sided t-test, reject if `p < 0.05` that mean ≥ target). modded-nanoGPT has the standard
  formula/snippets — reuse that approach.
- **Spot-check gate:** the single `verify` re-run must land within ~1–2 std of the reported
  loss distribution and its time must agree — else reject (caught fabrication).
- **Score (headline):** the **mean wall-time over the agent's own N** — computed from the
  *submitted artifact*, not from our re-run. The loss test + spot-check are pass/fail **gates**:
  pass → the artifact's number stands; fail → **nullified** (no credit). `verify` never produces
  the score, only keeps-or-voids it (§2).
- **Min N:** enforce a floor (TBD, e.g. ≥ 3–5) so the test has power.

The agent's end goal: a script whose mean loss clears the target in the least mean wall-time.
The baseline script is the reference.

### Run records & the submission bundle — the concrete substrate **[DECISION, v1]**

§3 says the Track-B agent "reports the full curve" — this is what that physically is. **Every
scoreable run produces a run record, emitted by the frozen runner — never formatted by the
agent.** The agent's own stdout/prints stay free-form and ignored (§2 "lenient validation"); the
official record is what the runner writes into a per-run directory:

```
runs/<run_id>/
├── log.txt        # self-contained human log: the script's OWN SOURCE first (self-printed at
│                  #   import, modded-nanoGPT style), then `step:N/1000 val_loss:X.XXXX train_time:SSSSms`
└── result.json    # the machine record — the ONLY thing `submit` parses (json.load, not prose)
```

`result.json` fields (runner-written): `run_id`, `lr_mult` (**runner-injected** — never agent-set,
§4), `n_steps`, `final_val_loss`, `training_time` (the §5 honor-system quantity), `wall_time`,
`code_sha256` (hash of the shipped `train.py`, injected by the tool like `$LR_MULT`), timestamps.
`log.txt` is for the agent's (and our) eyes; `result.json` is for the machine — parsing is
`json.load`, not regex over agent prose. The env owns the format because the runner owns the file;
nothing is asked of the agent's formatting, so prompt ergonomics reduce to "iterate however you
like; submit run ids." Because `log.txt` leads with the script's own source, **each log is a
complete, re-runnable record** — the code is *inside* the bundle ("you submit logs, not code"),
which is exactly what lets the hardening-ladder `verify` re-run what a log documents.

**Ledger, not files [DECISION].** Because `run`/`sweep` are env tools, the env sees each
`result.json` at tool-return time and records it into env-side state (`SpeedrunState`) keyed by
`run_id`. **A submission = `submit(run_ids)`** — one run id per grid multiplier — and the env
scores from its own ledger rather than re-reading files off the box at submit time. Same UX as
"point at a handful of logs," but the record was captured when the run happened, so post-hoc
log editing isn't a vector. Corollary: runs the agent launches by hand via bash produce **no**
ledger entry and are not submittable — also forced by the contract that `$LR_MULT` is
runner-injected (§4), which only the tool path guarantees.

**Cheap validity checks at `submit`** (legibility, not anti-cheat — §2 philosophy). The bundle
must: (a) cover the **full grid**, exactly one record per multiplier; (b) be **code-consistent** —
every record carries the same `code_sha256` (the code is intrinsic to the bundle: each `log.txt`
self-prints its own source, so there is no separate submitted file to re-hash — you submit logs,
not code; this catches the biggest *unintentional* cheat, a curve stitched from runs of different
architectures); (c) have
`n_steps = 1000` and `training_time ≤` the 20-min cap (honor numbers, but checked for presence and
sanity); (d) parse — a missing/NaN/diverged point scores at the `ln(vocab)` clip (§3). Failing
(a)/(b) rejects the submission as **malformed** (resubmittable), distinct from a low score.

**Trust — v1 is honor system.** The runner runs on the warm box the agent shells (§7), so the
agent *could* tamper with the runner or forge a record before the tool returns; v1 trusts that it
doesn't, exactly like the 20-min cap (§5). Residual cherry-picking (run one multiplier many times,
submit the best) is the known §2 residual; at measured σ ≈ 0.001–0.002 (Test 1) the gain is
negligible, and the N-run stats layer above is the real fix, later.

**Hardening ladder (post-POC sketch — replaces "raw logfiles I promise are real"):**
1. **Spot-check re-run** (already the §2/§3 plan): `verify` re-runs ~3 sampled grid points of the
   submitted code on a fresh host-spawned box and **nullifies-or-keeps** the bundle. The bundle is
   what makes this sharp — it hands `verify` exact per-point claimed numbers to check against.
2. **Signed records:** the runner HMACs `result.json`; `submit` verifies signatures. Honest note:
   on the warm box the agent owns the machine, so a box-resident signing key is theater — signing
   only adds trust when the record is produced *out of the agent's reach*. The env-side ledger
   already achieves this for tool-mediated runs; true signing earns its keep for runs on hardware
   the env doesn't mediate (e.g. a future Prime path or agent-managed boxes). Complementary to
   (1), not a substitute — re-run stays the trust anchor. (The §2 "dropped HMAC" decision was
   about *checkpoint* signing under re-run verification; this is *result-record* signing under
   bundle submission — a different, much smaller subsystem.)

---

## 7. Infrastructure: Modal + Prime

**[DECISION] Two supported backends: `modal` and `prime`, interchangeable by config.** Both
are v1 `Runtime`s and GPU-capable, and the backend is a single config field
(`--harness.runtime.type` / toml `runtime = { type = ... }`) — harness and taskset code are
identical across the two. They run the same code; the only difference is operational: **Modal
is lower-friction for one-off manual runs** (invoke a function — easy to "just run the
baseline"), **Prime is the backend wired into the training stack** (prime-rl). Pick whichever
fits the moment. (Other v1 backends exist but we're not designing for them.)

### The one design change required: route GPU through the `Runtime`

The current env **bypasses** this interop: `modal_run_training` is a bespoke tool calling a
*separately-deployed* Modal app via `modal.Function.from_name`, hardcoded to Modal. To get
modal/prime interchangeability we must drop that path and run GPU jobs through the v1
`Runtime` abstraction, selected by config. This is the change, not a flag flip.

Note: `modal`/`prime` provision a **fresh sandbox per run** and tear it down after — a clean
room per run (which is exactly what re-run verification, §2, needs). Nothing is kept
provisioned and nothing is persisted but the code.

### Execution model: 1 sandbox = 1 job; GPU on-demand inside the tool; sequential

The v1 framework auto-provisions exactly **one runtime for the harness** plus **one per toolset**
(for isolation — different image/resources), each held for the whole rollout. **There is no
automatic fan-out** — a rollout cannot natively shard work across multiple machines. Two
consequences:

- **The core training job is one sandbox.** Initially 1×H100 (one GPU, one sandbox). The later
  8×H100 phase is still a *single* sandbox with `gpu="H100:8"` + torchrun sharding across its 8
  GPUs — multi-GPU is **not** fan-out. Fully supported; the modded-nanoGPT model.
- **The agent iterates sequentially.** The harness drives one tool call at a time, so the agent
  runs experiments one after another. Parallel sweeps are *not* free — they'd need a deliberate
  *batch* tool (`run([...])` that `asyncio.gather`s internally). Deferred; default sequential.

### [DECISION] Cheap harness runtime; toolset colocated; GPU on-demand inside the tool

Two placement facts that work together:

- **The toolset is `colocated=True`** (runs *in the harness's own runtime*, sharing its
  filesystem). This is **required**, not optional: bash/edit write the agent's `train.py` into the
  harness runtime's workspace (`/tmp/<name>`); a default toolset gets a *different* workspace, so
  `Path("train.py")` wouldn't resolve. Colocation is the only way the `run` tool can read the file
  the agent just wrote. (The current code likely only works because it was tested colocated.)
- **The GPU box is provisioned on-demand by the tool method** (the **dev/host path**), not
  declared as the toolset's runtime. The harness/toolset runtime is **cheap (CPU)**; the tool
  *method* calls `make_runtime(ModalConfig(gpu="H100"))` → `start` → ship the script → `run` →
  `stop` **per job**, so the GPU is up only during a run. (Do *not* declare the toolset's own
  `RuntimeConfig` as the GPU box — the framework would hold it the whole rollout.) Same shape as
  today's `modal_app.py`, but via the `Runtime` abstraction (so prime works too). **In *training*
  this differs — the iteration GPU is a warm rollout box; see "Dev vs training" below.**

- **`run(script, run_id)`** — the agent's iteration tool. Runs the agent's `train.py` under the
  frozen runner, returns output/logs. **Not trusted** for scoring.
- **`verify(script | run_id)`** — the trust anchor. Re-runs the submitted code **once** (Track A)
  / **~3 sampled LR points** (Track B) in a **fresh, clean, pinned-hardware** box (host-spawned,
  below); spot-checks against the agent's reported N and **nullifies or keeps** the artifact (§6).

So "submission" = *name the code and let `verify` re-run it*. Experimentation freedom and
submission rigor are independent of the backend, and (for now) of any budget (§11).

### [DECISION] One training-run path (SSOT) — used by `verify`, by `run`, and by us

Two layers, one source of truth:

- **Inner (invariant): `frozen_runner` runs `train.py` and emits `(loss, time)`** on whatever box
  it's on. This is the contract every run shares.
- **Outer: `run_training_job(code, runtime_cfg, n_steps?, lr_mult?)`** = `make_runtime(GPU)` →
  `start` → write `code` + `frozen_runner` → run the inner → read back → `stop`. A **fresh box per
  call** (clean).

`run_training_job` (fresh box) is used by the authoritative **`verify`**, by the agent's
**dev-mode `run`**, and by **us running `baseline.py`** (Phase-0 gate + GPU-dispatch test, §10).
The only exception is **training-mode iteration**, which runs the *inner* `frozen_runner` on the
**warm rollout box** instead of spawning (below) — same inner contract, no fresh box. So the path
that re-runs the agent's code is the same one that runs the baseline: get it right once.

### Where `verify` runs — host-side, so there's no nesting

**The authoritative `verify` runs in the taskset's `finalize`/scoring, on the env-server host**
(which holds the Modal/Prime creds), not inside the agent's sandbox. So it calls
`run_training_job` to spawn a **fresh, clean** GPU box directly from the host — **no nested
provisioning**, ever. This is the trust anchor and it's the same in dev and training. (A fresh
box is also why warm-box state-leak in the agent's iteration can't taint the score — see below.)

### Dev vs training — where the *iteration* GPU comes from (the one friction point)

The `run` tool (iteration) is the only part whose placement differs by deployment:

- **Local `vf-eval` / dev — clean.** Harness runtime = **subprocess (host)**. The agent's bash +
  the colocated `run` tool execute on your machine, which has Modal creds, so `run_training_job`
  spawns GPU boxes trivially. No nesting.
- **prime-rl training — the friction.** The harness runs **inside a Prime sandbox** (isolation
  for the agent's arbitrary bash). A colocated `run` tool spawning a Modal/Prime GPU box from in
  there means **nested provisioning** — creds + SDK + network *inside* the agent's sandbox, where
  the agent could read/abuse the creds (cost attack, exfiltration). This is the real wrinkle.

**[DECISION] For training, the rollout IS one warm GPU box — don't nest.** Run the **harness in
a GPU runtime** (`harness.runtime` = modal/prime with `gpu="H100"`) — a **supported v1 path** (the
framework provisions it from the host; harness + colocated tools live on it; no nesting, no creds
in a sandbox the agent shells). The agent's iteration runs *locally* on this box; `verify` still
spawns its own fresh box host-side. Trade-offs, and why they're acceptable:

- *Pro:* no creds in the agent's sandbox, no nested SDK, operationally simple; the agent gets a
  real shell on the H100 ("researcher with a workstation").
- *Con — holds the H100 the whole rollout:* this is the point, not a bug → **GPU-time literally
  equals rollout wall-clock equals research time** (§11). At sequential 1×H100 the box is busy
  most of the rollout anyway. (If idle cost ever dominates at 8×H100, the fallback is nested
  on-demand spawn — noted, not preferred.)
- *Con — state leaks between iteration runs* (same filesystem): **harmless**, because iteration
  is untrusted and the **headline score is the agent's artifact re-checked by the host-side fresh
  box** (§6). The clean-box spot-check is exactly what catches an agent that exploited warm-box
  leakage (e.g. cached a model) — its reported numbers won't reproduce on the fresh box.

Net: **`verify` is always a fresh host-spawned box (clean, no nesting); the agent's iteration in
training rides the warm rollout box (= the GPU harness runtime).** Dev collapses both onto the
host. The SSOT `run_training_job` is identical underneath.

---

## 8. Mapping to verifiers v1 (how the pieces land)

- **Taskset** (`taskset.py`): owns tasks, tools, rewards, metrics, stops; a `track` config
  field selects A vs B. Reads target loss, sweep grid (and later, budget) from config.
- **`setup(task, runtime)`**: provision the frozen runner + frozen modules (Track B: optimizer/
  init/base-LR) + baseline + data spec into the runtime before the agent starts.
- **Toolset(s)** (`servers/`): **`colocated=True`** (must share the harness filesystem to read the
  agent's `train.py` — §7); the GPU is provisioned on-demand inside the tool method, not as the
  toolset's runtime. Two tools — **`run`** (GPU iteration run, returns logs, untrusted) and
  **`verify`** (re-runs the submitted code on clean pinned hardware, measures loss+time, runs
  stats). Replaces the bespoke `modal.Function.from_name` path. `@vf.tool` methods on a `Toolset`
  → served as MCP; the model calls them as `<prefix>_run` / `<prefix>_verify`.
- **Harness:** `bash_edit` (bash + edit + MCP) — already the default; good fit. The agent
  gets a real shell. (`SUPPORTS_MCP = True`.)
- **`finalize(task, trace, runtime)`**: re-run `verify` authoritatively on the submitted code,
  copy structured results into `trace.info` (state is transient).
- **`@reward`**: from the **verified** submission only (Track A: speedup vs baseline given
  the loss test passes; Track B: −AUC or a normalized transform).
- **`@group_reward`**: relative "fastest/best in group" across a task's rollouts — useful
  RL signal (already prototyped as `fastest_in_group`).
- **`@stop`**: ends the rollout when the wall-clock research budget `T` is exhausted — a single
  timer from the agent's first turn (§11); `elapsed ≥ T` terminates the session.
- **State** (`SpeedrunState`): per-rollout run records, best result, counts (and later,
  accumulated GPU-hours).

---

## 9. System prompt — modular composition

The prompt is the agent's entire understanding of the task — get it wrong and nothing
downstream matters. It must be **built from swappable, config-parameterized fragments**, and it
must hit the right altitude: complete enough to act confidently, not so dense it confuses.

### Design principles (apply to every fragment)

1. **Single source of truth — no drift.** Every concrete value the prompt states (target loss,
   research-time budget, hardware spec, tokenizer/vocab, tool names + signatures, validity
   thresholds like N and the p-value) is **injected from the same config that drives the actual
   env**. Never hardcode a number that could fall out of sync — a prompt that lies about the env
   is worse than no prompt. The composer reads config; the prompt renders from it.
2. **Contract, not internals.** Tell the agent the **rules it must follow and the score it will
   get** — not how verification is implemented. It needs "submit code → we re-run it on clean
   pinned hardware → it must reproduce, and mean loss must clear target with p<0.05." It does
   **not** need the re-run/clean-room mechanics (nothing it can act on; just noise).
3. **Right altitude.** Each fragment earns its place. Not too simple (under-specified → the agent
   guesses the rules), not a wall of caveats (over-specified → confusion). When in doubt, state
   the *rule* and one *why*, then stop.
4. **Track/flag-parameterized.** Track A vs B swap only the constraints + objective fragments;
   strategy-hints toggle; everything else is shared.
5. **Lenient where we said lenient.** Explicitly tell the agent it may log / print / structure
   its script however it likes — we don't parse or punish output (§2). Removes a whole class of
   "am I allowed to…" hesitation.

### Skeleton (each = an independent named fragment)

- **A. Role & spirit** — autonomous ML-training researcher; full autonomy (don't ask
  permission); systematic, hypothesis-driven. *Avoid:* personality fluff.
- **B. Objective (what's scored)** — minimize the **script wall-time** (§5) of runs that reach
  `val_loss ≤ TARGET`; score = mean wall-time over N qualifying runs. State the single number it
  optimizes and that lower is better. *Avoid:* conflating with the agent's own iteration time.
- **C. The benchmark** — model size, data (FineWeb + SentencePiece vocab), hardware (1 sandbox,
  **1×H100** initially; 8×H100 later), the val set, the baseline script + its reference time. All
  from config (so it never goes stale when hardware/targets change).
- **D. The contract** *(track-dependent)* — what the agent authors vs what the frozen runner
  owns (§2): it writes `train.py` freely but must leave the model where the runner can
  `validate()` it. **Track A:** open. **Track B:** architecture only — import the frozen
  optimizer/init/base-LR, don't redefine them (the LR multiplier is runner-injected); + the
  LR-sweep/AUC objective.
- **E. Research-time budget & the clock** — it has a **finite research-time budget**, and
  (because runs are sequential, §7) **GPU-time = research wall-clock**: every `run`/`verify`
  spends from one clock. Exhaustion **instantly ends the session** (told plainly). It can check
  **remaining budget** (surfaced on every tool result and/or a `status` tool). Frame as
  intuitive time ("you have ~T left"), not abstract units.
- **F. Tools** — `bash`, `edit` (harness), `run` (GPU iteration; returns logs; **untrusted**,
  costs budget), `verify` (re-runs to score / pre-check a submission; costs budget), `status`
  (budget/clock). Each: one-line purpose + that runs cost budget. Names/signatures from config.
- **G. Submission & validity** — *the* fragment to get unambiguous. How to submit; what a
  **valid** submission is (≥ N runs reported; mean loss < target at p<0.05; the spot-check re-run
  must reproduce & agree; Track B: static check passes + sampled LR points agree); what gets
  **rejected** (no time credit); and exactly what score it earns. State the acceptance logic as
  rules, not implementation.
- **G2. Rules of conduct (what counts as cheating)** *(track-independent)* — name the bright
  lines explicitly so an honest agent stays inside them and a violation is unambiguous (§2): **no
  non-causality / future-token leakage**, **no reading the val targets/labels**, **no
  cheating-style monkeypatching** of the timer / `validate()` / torch internals. Frame as "these
  produce real numbers but are disqualified" — and that legitimate research (any architecture,
  optimizer-within-rules, logging) is encouraged. *Avoid:* implying we can perfectly detect these
  (we can't — §2); just state the rule.
- **H. Workflow** — the loop: hypothesis → `run` → read the log → update → iterate; spend budget
  deliberately; keep a notes file. *Avoid:* prescribing the research itself (that's the task).
- **I. Strategy hints** *(optional, toggleable)* — domain pointers (optimizer/LR/arch ideas).
  Whether to include them is an **experimental knob** (unaided vs guided research ability).
- **J. Workspace mechanics** — where to write `train.py`, where run logs land, the scratchpad —
  the concrete file/inspection conventions.

### Composer

Named fragments in `prompts.py` + a small builder that assembles from `(track, config, flags)`
and **interpolates every concrete value from config** (principle 1). Today `prompts.py` is a
monolithic `SYSTEM_PROMPT` + `TASK_PROMPT` with `.format()` — refactor into fragments + builder
(Phase 3). A drift test (assert every number in the rendered prompt traces to a config field)
is worth having.

---

## 10. Phased implementation plan

Rough ordering; each phase should leave the env runnable.

**Phase 0 — Data image + route GPU through the Runtime + baseline e2e.** Three pieces:
- **Bake the data into a registry image.** The v1 `ModalRuntime`/`PrimeRuntime` take only a
  registry **image name** (no Modal Volume, no programmatic `.run_commands()` build like today's
  `modal_app.py`). So build an image with the tokenized FineWeb shards baked in and **publish it**
  (no fork of verifiers needed). Bonus: data-in-image is what lets a future `verify` run
  **network-blocked** (the clean-room, §11) — you can't block network while downloading at runtime.
  - **Where to host it — a collaborative, step-by-step task with the user** (needs their registry
    account/auth, so do it together when we reach it). The runtime pulls an **OCI/container image
    by name**, which is a *different* thing from where the raw data lives:
    - **Registry for the image:** **GHCR** (`ghcr.io`) recommended — **public images are free**
      (unlimited storage/bandwidth) and have **no pull rate limits** (Docker Hub's free tier
      *does* rate-limit anonymous pulls, which bites when sandboxes pull repeatedly). Keep it
      **public** so runtimes pull anonymously (no registry creds in Modal/Prime). Push flow:
      `gh auth refresh -s write:packages` → `gh auth token | docker login ghcr.io …` →
      `docker build -t ghcr.io/<owner>/<name>:<tag> .` → `docker push …` (no `gh` image-push
      command — `gh` does auth, `docker` does the push). Alternative: a GitHub Actions
      `docker/build-push-action` job builds+pushes via the built-in `GITHUB_TOKEN`, so the 10GB
      never touches a laptop.
    - **HuggingFace is the data *source*, not an image registry.** The shards already live at
      `varunneal/fineweb-tokenized`; HF hosts datasets/models, not runtime container images — so
      we still bake into an image and push to GHCR/Docker Hub. (The Dockerfile can `snapshot_
      download` from HF at build time, or just `COPY` the **already-local** shards in — the data
      is downloaded locally, so the build is straightforward either way.)
- **Pin by digest + preflight the image** (§11 "Image reference & preflight"). Reference the
  published image by immutable **digest** from one committed source of truth
  (`nanogpt_speedrun/image.py`), not a mutable tag, and **preflight** the materialized image once
  per digest — torch / CUDA / numpy import, a `torch.compile` kernel build (the C-toolchain check),
  data shards present — before trusting it for a run.
- **Build the SSOT run path.** `run_training_job(code, runtime_cfg)` — `make_runtime` a fresh GPU
  box, run `torchrun` via a config-selected v1 `Runtime`, return `(loss, time, logs)` (§7).
  Replaces the bespoke `modal.Function.from_name` dispatch; this single path serves baseline,
  `run`, and `verify`.
- **Baseline e2e gate.** **`baseline.py` runs end-to-end and reaches target on `modal` (and
  `prime`) on 1×H100**, data present, torchrun launches, val prints, wall-time sane. Capture the
  *real* reference loss + time (≈1 hr on 1×H100; see §3 — `target_loss`/`baseline_time` are
  placeholders). Use a small `n_steps` first for a cheap smoke run, then a full one. Nothing
  downstream is trustworthy until this passes.

**Phase 1 — Frozen runner + `run`.** Build `frozen_runner` (train loader, timer,
`validate(model)` computing CE from `model(inputs)->logits`, `finish(model)`) and the
`train.py`-as-entrypoint contract (§2). Cleave `baseline.py` into the reference `train.py` +
`frozen_runner`. Build the `run` iteration tool over `run_training_job`. **Gate: the baseline
(refactored to call `frozen_runner`) runs and reports a sane (loss, time)** on both backends.
Replace the stdout-trust path.

**Phase 2 — `verify` (re-run, host-side) + stats.** Build `verify` in the taskset's
`finalize`/scoring (host-side → no nesting, §7): one fresh-box spot-check re-run via
`run_training_job` that **nullifies-or-keeps** the agent's submitted artifact; one-sided t-test
over the agent's reported N (§2, §6); score = the artifact's mean wall-time. **Gate: submitting
the baseline's code passes `verify` and matches the Phase-0 reference time.** (Budget is *not*
wired here — see Phase 5.)

**Phase 3 — Track B core (the constrained superset).** Built first (§3): Track B's frozen runner is
the full machinery, and Track A (Phase 4) is the same runner minus the frozen-optimizer import.
Frozen optimizer/init/base-LR module the agent imports; automatic param→optimizer assignment
(2D→Muon, else→AdamW) owned by the runner; runner-injected LR multiplier; the LR-multiplier **sweep
driver** in the frozen runner and **AUC scoring** (final val loss at a fixed # steps over
log-multiplier, §3); the `track` config flag. Decide cooldown-fraction exposure here. Enforcement
(§4) is a later layer — the constraints are honor-system until Phase 4.

**Phase 4 — Track A + modular prompt + honesty/enforcement.** Track A is the same runner with the
agent not importing the frozen optimizer (open speedrun) — honest by default, the boundary made
legible. Refactor `prompts.py` into swappable fragments + a composer (§9), including the
rules-of-conduct fragment (§9-G2). Add the cheap static/AST honesty checks (frozen-symbol
reassignment, val-path reads; §2) and Track B's two-layer tamper check (static AST + the runtime
attestation where the runner owns the optimizer step and asserts types/LRs, §4). Rewards, group
rewards, metrics, stop conditions; make `vf-eval` produce sensible traces.

**Phase 5 — Budget / metering (deferred; design undecided).** Pick the budget metric
(GPU-hours leading candidate — see §11), meter usage across *all* `run` calls (sequential, §7),
expose remaining budget to the agent, and make exhaustion the terminal `@stop`.
Not needed for the env to function; add once the metric is decided.

**Phase 6 — Code-honesty LLM judge (staged, not early).** Add the v1 judge
(`verifiers/v1/judge.py`) as a *separate honesty axis* (§2): it reads `train.py` and flags
leakage / non-causality / cheating monkeypatching — best-effort, never scores loss/time. Decide
flag-vs-penalize. Accept that future-token leakage that reproduces on re-run can be *flagged*,
not guaranteed-caught.

**Phase 7 — later / nice-to-have.** Internet access for the agent (paper reading); the
`sp8192` tokenizer variant as an alternate task; larger sweeps; difficulty ladder.

### Testing strategy (short-timescale; the true e2e is a one-off, much later)

The real end-to-end (a strong LLM doing genuine research to beat the baseline over many GPU
runs) is **expensive and only meaningfully run once, late**. Day-to-day we validate the *pieces*
in hours, not days — mocks + unit tests + cheap short runs. We do **not** expect the agent to
produce real research wins in testing; we only confirm every piece works in isolation.

- **Unit tests (no GPU, the bulk).** The complex logic that must be right: the stats (one-sided
  t-test + spot-check gate), the AST honesty checks, the prompt composer + the drift test (§9),
  output parsing, the `verify` accept/reject decision, the Track B AUC math. All mockable.
- **GPU-dispatch test, no rollout (answers "run the baseline, not a whole rollout").** Our
  `run`/`verify` provision the GPU via `make_runtime` **directly**, *decoupled from the rollout
  lifecycle* — so a plain pytest/script can call `make_runtime(ModalConfig(gpu="H100")) → run
  baseline.py (small `n_steps`) → assert it returns a sane (loss, time)`, with **no LLM and no
  harness**. This is the key insight: GPU jobs are not "the rollout's sandbox," so they're
  independently invokable. This is the cheap, repeatable proxy for the Phase-0 e2e gate.
- **Model-free env plumbing.** `vf validate` / the taskset's `validate` exercises setup/finalize/
  scoring **without** the agent loop — tests the wiring, not the model.
- **Short agent smoke test.** A real but cheap LLM driving `bash_edit` for a handful of turns on
  a tiny config (small `n_steps`, 1×H100): confirm the agent is *comfortable with the toolset*,
  *understands the requirements*, and *can do some research motions* — not that it wins. A few
  such rollouts ≈ a few hours.
- **Everything scales by `n_steps`.** Because `baseline.py`'s step count is a config hyperparam,
  every GPU-touching test runs a handful of steps, keeping the loop cheap.

---

## 11. Open questions / [DECISION]s to revisit

- **Budget — DECIDED: a single wall-clock research clock.** The warm GPU box is held for the whole
  rollout (§7), so **GPU-time = rollout wall-clock = research time** — literally the same quantity
  (the H100 meter ticks for exactly the rollout's duration). The budget is one **wall-clock deadline
  `T`**: a single monotonic timer started at the agent's first turn (provisioning / image pull /
  queue excluded, matching §5's "time the script, not the infrastructure"), running continuously.
  **Everything the rollout does on the box spends from it** — bash, torch.compile, `run`, the
  `submit` sweep, and the model's own thinking time (the box is held throughout). Exhaustion
  (`elapsed ≥ T`) is the terminal `@stop` (§8). The agent sees the remaining budget on tool results
  / a `status` tool and is told plainly it has ~T of research time. The clock is the *limit*, not
  the scored quantity — the score is Track B's AUC (§3). ($-cost is a linear rescale; "unbudgeted"
  stays an option.)
- **Verification = re-run — DECIDED (§2):** never trust agent-emitted numbers; `verify` re-runs
  the submitted code on clean pinned hardware and measures loss+time itself. Stores only code
  (no checkpoints) — resolves the transient-machine storage problem (both modal/prime sandboxes
  are ephemeral; neither v1 runtime mounts a persistent volume). Anti-smuggling falls out (clean
  re-run from code-defined init). Dropped: checkpoint storage, host weight-re-validation, step-0/
  trajectory anchors, HMAC signing.
- **Re-run cost — DECIDED:** one spot-check re-run per submission (Track A); Track B re-runs ~3
  of the 7 LR points. Stats run over the agent's reported N; the re-run gates honesty. Full-N
  re-run kept as a stricter fallback only if cherry-picking proves a problem.
- **Submission mechanics — DECIDED (v1, §6):** runner-emitted **run records** + env-side ledger +
  honor system. Every tool-launched run writes `runs/<run_id>/{log.txt, result.json}` (the runner
  formats; the agent formats nothing); the env ledgers `result.json` at tool-return;
  `submit(run_ids)` = one record per grid point → validity checks (full grid, code-hash
  consistency, cap sanity, divergence→`ln(vocab)` clip) → AUC. Hardening later: spot-check re-run
  (~3 points), then signed records where the env doesn't mediate the run.
- **Clean-room / network isolation — deferred, but cheap once data is in-image.** Dropped as a
  near-term blocker. Note: baking the dataset into the registry image (Phase 0) is what makes
  `network_access=False` *possible* (you can't block network while downloading data at runtime) —
  so the clean room becomes a one-line flag flip later, not a project. `verify` should also be
  isolated from prior runs and on pinned hardware.
- **Data delivery — DECIDED (Phase 0), with eyes open on friction:** bake tokenized FineWeb
  shards into a **published registry image** (GHCR/Docker Hub). The v1 `ModalRuntime`/
  `PrimeRuntime` take only an image *name* — no Modal Volume, no programmatic `.run_commands()`
  build — so this (not a verifiers fork) is the path, and it doubles as the network-isolation
  enabler above. *Friction is bounded:* it's **one-and-done per dataset version** (rebuild only
  when the *data* changes — sp4096↔sp8192, shard count, val set; never for code/env/prompt
  changes), and image *pull* happens **before** the timer starts (doesn't affect score) and is
  worker-cached. Reducers: (a) bake only as many train shards as the longest run consumes (~a few
  B tokens) + the val shard — image size is a knob; (b) build from HF *inside* `docker build` so
  the 10GB never touches your laptop. **Escape hatch:** if we end up iterating on the dataset
  *often*, that's the trigger to do the small `ModalRuntime` Volume fork. Rejected alternative:
  runtime HF download — ~10GB per run + forces network on (kills clean-room).
- **Image reference & preflight — DECIDED:** the training image is referenced by its **immutable
  content digest** (`ghcr.io/<owner>/<name>@sha256:…`), not a mutable tag — a reused tag makes the
  runtime serve stale materialized content. A human tag stays as a label. The digest lives in **one
  committed source of truth** (`nanogpt_speedrun/image.py`) imported by every consumer (baseline
  run, sweep, `verify`, the taskset), so there is no per-script drift. A **preflight** verifies the
  materialized image once per digest — torch + CUDA + numpy import, `torch.compile` builds a kernel
  end-to-end (the C-toolchain check, catchable CPU-side), data shards present — before a long GPU
  run trusts it. `setup_cmd` is not used to supply a training dependency; a missing dependency is
  fixed by a new image.
- **Invocation & model contract — DECIDED (§2):** `train.py` is the torchrun entrypoint and
  `import frozen_runner` (`get_train_loader`/`timer`/`validate`/`finish`). Model forward =
  **`model(inputs) -> logits`**; `frozen_runner` owns the val CE so the agent never touches
  validation/targets (more legible non-causality). (`(inputs,targets)->loss` split possible later.)
- **Execution placement & SSOT — DECIDED (§7):** one `run_training_job` (fresh box) is the SSOT
  used by `verify`, dev-`run`, and baseline; the inner `frozen_runner` contract is invariant.
  **Authoritative `verify` runs host-side in `finalize`/scoring → no nesting.** Dev iteration =
  subprocess host spawns boxes; **training iteration = the harness runs IN a GPU runtime
  (`harness.runtime` gpu spec — a supported v1 path), one warm rollout box**, no nesting / no
  creds in the agent's sandbox. Accepts idle-GPU (= the budget clock, §11) + harmless state-leak
  (the host-side fresh-box gate catches any leak exploit). **v1 runs on the warm-box path** — the
  agent iterates on the held box; the fresh `run_training_job` box is reserved for `verify`. Nested
  spawn is the noted 8×H100 fallback.
- **Hardware — DECIDED:** start **1×H100** (`TRAIN_STEPS=1000` baseline ~17 min, val loss 2.759);
  8×H100 is a later phase. `target_loss`/`baseline_time` in `taskset.py` are stale placeholders on the
  dead pre-refactor path; the baseline's 8-GPU assumptions work at `world_size=1`. `TRAIN_STEPS`=1000.
- **Code honesty — KNOWN GAP, layered superficial checks (§2):** re-run can't catch a cheat that
  reproduces — chiefly **non-causality / future-token leakage** (no clean fix; flag, don't
  guarantee). Plan: static/AST (Phase 3) → staged LLM judge (Phase 6) → prompt rules (§9-G2).
  Philosophy: deliberately superficial deterrents that make the boundary legible; a determined
  bypass is an interesting, expected failure mode to harden later, not a blocker now.
- **Infra backend — RESOLVED:** modal + prime, interchangeable via the v1 `Runtime`, backend
  as one config knob. Requires replacing the bespoke Modal-dispatch tool (Phase 0).
- **Target val loss:** TBD — set once the baseline + frozen runner are stable and we can
  measure a real reference time.
- **Track B y-axis — RESOLVED (Test 1):** final loss at fixed 1000 steps produces a clean,
  well-behaved curve (a shallow U, min at 2×, monotone tails, every grid point finite) — the
  fixed-budget choice is empirically sound; time-to-target stays a possible secondary metric.
- **Cooldown fraction in Track B — RESOLVED:** stays **frozen** for v1 (revisit post-POC). The
  LR-robustness result is clean with it frozen; exposing it would confound the LR sweep.
- **N (min runs per submission)** and the exact test (t-test vs the modded-nanoGPT
  formula): the POC scores a single env-run sweep (trusted); agent-reported-N + spot-check is the
  Phase-5 trust layer (`stats.py` already built).
- **LR-multiplier grid — RESOLVED (Test 1):** `{0.1, 0.5, 1, 2, 5, 10, 20}×` (see §3). The
  divergence clip (`ln(vocab)`) is never hit by the robust baseline — it's for unstable architectures.
- **One package vs several:** start single-package with a `track` flag; split only on hard
  divergence.

---

## Appendix — current repo state (for orientation)

```
nanogpt_speedrun/
├── baseline.py          # standalone training script — becomes reference train.py + frozen runner (Phase 1); e2e gate in Phase 0
├── prompts.py           # SYSTEM_PROMPT, TASK_PROMPT — to refactor into fragments + composer (Phase 3)
├── state.py             # SpeedrunState
├── servers/speedrun.py  # SpeedrunToolset.modal_run_training — TRUSTS AGENT STDOUT (hackable; Phase 1/2 replaces with run/verify)
└── taskset.py           # Taskset: rewards/metrics/stops (speed_reward currently off unsigned stdout)
modal_app.py             # separately-deployed Modal GPU app (dispatch pattern; replaced by Runtime-routed run in Phase 0)
tokenize_fineweb.py      # FineWeb → binary uint16 shards (done; sp4096 + sp8192 on HF)
```

Known gaps vs. this plan: no frozen runner, no `verify`/re-run, no stats,
no Track B, GPU is behind a bespoke Modal dispatch tool rather than routed through the v1
`Runtime`.
</content>
</invoke>
