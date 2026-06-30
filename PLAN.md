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

The trust model is **"never trust an agent-emitted number; re-derive the score by re-running
the code."** The agent writes its **own full `train.py`** however it wants (max freedom). Its
in-session runs produce logs the agent reads for its own guidance — we trust none of them. The
official score for a submission comes from **`verify` re-executing the submitted code on clean,
pinned hardware** and measuring loss + time itself.

| Layer | Role |
| --- | --- |
| **Agent's `train.py`** | full freedom — any architecture, optimizer, schedule, loop, logging, tricks |
| **Frozen wrapper** (injected into the sandbox) | brackets the run: starts/stops the official **timer** (script-start → script-exit) and runs the frozen **`validate()`** to produce the official loss. That's it — no checkpoint saving, no signing. |
| **`verify`** | the trust anchor: **re-runs the submitted code** in a clean network-controlled sandbox under the wrapper, on pinned hardware, and reads loss + time off the wrapper. |

The load-bearing idea: **verification is re-execution, not auditing a stored artifact.** Because
we re-run the code from its own random init on a clean machine, every threat collapses:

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
*our* wrapper measures on re-run (timer + frozen `validate()`); everything else the script does
is ignored.

### How `verify` works

**[DECISION] Single spot-check re-run.** The agent runs its script N times itself and reports
the losses + times; `verify` re-runs the code **once** on clean pinned hardware and accepts only
if the re-run's loss is within ~1–2 std of the claimed distribution *and* its time agrees. One
run per submission — cheap, and enough to catch fabrication (a script that prints fake numbers
or relies on smuggled state won't reproduce). The §6 stats run over the agent's reported N;
the re-run gates them. Score = reported mean wall-time (honest because the re-run checks it).

*Residual:* the agent could report its best K of many runs (an optimistic distribution); one
re-run only partly catches that. If it proves gameable, the stricter fallback is to have
`verify` run the full N itself (those become the sample, zero trust) — kept as an option, not
the default.

### The wrapping mechanism — how the wrapper times a free-form script

The agent writes `train.py` freely; the wrapper needs to time it and validate the result.
*Runner-as-entrypoint + injected handle:* `verify` (and the in-session `run`) invoke
**`wrapper.py`** (not the agent's script). The wrapper records the start time, executes the
agent's `train.py` (`runpy.run_path`, or the agent does `import frozen_runner`), then on exit
runs the frozen `validate()` on the produced model and records the stop time. The agent's only
obligation is to leave the trained model where the wrapper can validate it (e.g. call
`frozen_runner.finish(model)` / a known handle). Because **`verify` controls the wrapper on the
re-run**, the timer and `validate()` are trustworthy by construction — the agent can monkeypatch
anything in its *own* session runs and it changes nothing, since the official measurement is the
clean re-run. (Requirement: the re-run sandbox is clean + network-controlled + on pinned
hardware, so the code can't pull external weights and timing is comparable.)

### Code honesty — what re-run can't catch

Re-run proves the *numbers* are real, but a cheat that **reproduces deterministically** sails
through it. Three classes, in increasing difficulty:

1. **Monkeypatching the timer / `validate()` / torch internals.** On the official re-run the
   wrapper owns the timer + `validate()` (and the subprocess-isolation hardening above runs them
   out of the agent's reach), so patching them in-process doesn't move the official numbers.
   Patching *torch* to leak (e.g. non-causal attention) is model-level cheating → (3).
2. **Reading the val targets / labels.** The wrapper owns the val set; `train.py` is handed only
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

The brief describes a progression. **[DECISION] One Taskset, a `track` config flag**
selecting the variant, rather than 2–3 separate packages — they share ~90% of the
machinery (frozen wrapper, re-run `verify`, stats, data). Split into packages only if they
diverge hard.

### Track A — "open speedrun" (the current rough draft, ≈ modded-nanoGPT)

- Agent has full freedom over the entire training script.
- Goal: minimum script wall-clock (§5) to reach the target val loss.
- Submission: agent reports its N runs; `verify` spot-checks with one re-run, confirms mean
  loss < target (§6), scores mean wall-time.
- This is the baseline environment and the first thing to get fully working.

### Track B — "architecture research / LR-sensitivity" (the novel extension)

The interesting research contribution. Constrain the agent so it's *only* doing
**architecture** research, and measure **learning-rate robustness** of the architecture.

**Not allowed to touch (in addition to the frozen `validate()` everyone uses):**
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

**Track B submission** = the agent runs its architecture at every held-out LR multiplier (5–7
points) and reports the full curve; `verify` **re-runs a sampled subset (~3 of the points)** —
the wrapper injects the multiplier — to spot-check the reported curve, plus the **static check**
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
2. **One cheap runtime attestation (closes the big AST holes).** Have the **frozen wrapper own
   the optimizer step**: it hands the agent the frozen optimizer/init and, during the run,
   records the actual optimizer **types** + per-group **LRs** and asserts they equal
   `BASE_LRS × injected-multiplier`. This catches dynamic reassignment/monkeypatching that AST
   can't see, for near-zero effort, and fits Track B's more-constrained nature (the wrapper
   already injects the LR multiplier, next item). Still gameable by a determined adversary (e.g.
   a model that re-implements a different update internally) — full robustness is future work.
3. **LR multiplier is wrapper-injected.** The multiplier is applied by the frozen wrapper, never
   set by the agent — the script reads base LR from the frozen module; the wrapper scales it per
   re-run.

(Track A doesn't restrict optimizer/init, so it skips all of this and relies only on re-run +
the §2 honesty layers.)

---

## 5. Timing & validation cadence

**[DECISION] Time the script, not the infrastructure.** The official wall-time is the frozen
**wrapper's** measurement from **script-start to script-exit** — *excluding* sandbox
provisioning, queueing, and image pull (which the wrapper hasn't started timing yet). It
*includes* everything the script does: torch.compile, data loading, training, validation. So we
don't penalize the researcher for provisioning latency, but we do count the real cost of the
training program. Trustworthy because `verify` re-runs under *our* wrapper on **pinned hardware**
(§2) — not the agent's `time.perf_counter`.

**[DECISION] Score total script time of a run whose final model clears target — not
time-to-target.** Total time + final loss are both produced by the wrapper on the clean re-run,
so the score is fully un-fakeable. This matches §6 (mean wall-time, conditional on mean final
loss < target) and is exactly modded-nanoGPT's structure. (Time-to-target is *now* technically
feasible too — on a re-run our wrapper controls val cadence, so mid-run timestamps would be
ours — but total-time is simpler and we default to it.)

**Validation:** the frozen `validate()` runs at least at the end (the official loss). If we also
want intermediate val for comparability (uniform val overhead) or for the agent's feedback, the
wrapper can run it at a fixed cadence (e.g. every X = 250 steps). This is *not* a security
mechanism anymore — re-run handles that — just a measurement/comparability choice. The current
baseline's variable schedule (`125`, then `25`) moves into the wrapper.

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
- **Score:** **mean wall-time across the N runs** — *only valid if the loss test + spot-check
  pass*; otherwise rejected (no time credit).
- **Min N:** enforce a floor (TBD, e.g. ≥ 3–5) so the test has power.

The agent's end goal: a script whose mean loss clears the target in the least mean wall-time.
The baseline script is the reference.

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

- **The core training job is one sandbox, multi-GPU.** An 8×H100 run is a *single* sandbox with
  `gpu="H100:8"` and torchrun sharding across its 8 GPUs — not fan-out. Fully supported; this is
  the modded-nanoGPT model.
- **The agent iterates sequentially.** The harness drives one tool call at a time, so the agent
  runs experiments one after another. Parallel sweeps are *not* free — they'd need a deliberate
  *batch* tool (`run([...])` that `asyncio.gather`s internally). Deferred; default sequential.

### [DECISION] Cheap harness runtime; GPU provisioned on-demand inside the tool

Put the **toolset in a cheap (host/subprocess) runtime**, and have the tool *method* call
`make_runtime(ModalConfig(gpu="H100:8"))` → `start` → `run` → `stop` **per job**. This way the
GPU box is up **only during an actual training run**, not held idle while the agent thinks — and
modal/prime stays a one-line config swap (`make_runtime` by config). (Do *not* declare the
toolset's own `RuntimeConfig` as the GPU box — the framework would hold it the entire rollout.)
This is the same shape as today's `modal_app.py` dispatch, but via the `Runtime` abstraction
(so prime works too) instead of a bespoke `modal.Function`.

- **`run(script, run_id)`** — the agent's iteration tool. On-demand GPU sandbox, runs the agent's
  `train.py` under the frozen wrapper, returns output/logs, tears down. **Not trusted** for scoring.
- **`verify(script | run_id)`** — the trust anchor. Re-runs the submitted code **once** (Track A)
  / **~3 sampled LR points** (Track B), each in its own on-demand **clean, pinned-hardware**
  sandbox under the frozen wrapper; measures loss + time and spot-checks them against the agent's
  reported N (§6); returns pass/fail + score (mean wall-time). Re-run authoritatively at finalize.

So "submission" = *name the code and let `verify` re-run it*. Experimentation freedom and
submission rigor are independent of the backend, and (for now) of any budget (§11).

---

## 8. Mapping to verifiers v1 (how the pieces land)

- **Taskset** (`taskset.py`): owns tasks, tools, rewards, metrics, stops; a `track` config
  field selects A vs B. Reads target loss, sweep grid (and later, budget) from config.
- **`setup(task, runtime)`**: provision the frozen wrapper + frozen modules (Track B: optimizer/
  init/base-LR) + baseline + data spec into the runtime before the agent starts.
- **Toolset(s)** (`servers/`): two tools over a backend-selected `Runtime` (§7) — **`run`**
  (GPU iteration run, returns logs, untrusted) and **`verify`** (re-runs the submitted code on
  clean pinned hardware, measures loss+time, runs stats). Replaces the bespoke
  `modal.Function.from_name` path. These are `@vf.tool` methods on a `Toolset` → served as an MCP
  server; the model calls them as `<prefix>_run` / `<prefix>_verify`.
- **Harness:** `bash_edit` (bash + edit + MCP) — already the default; good fit. The agent
  gets a real shell. (`SUPPORTS_MCP = True`.)
- **`finalize(task, trace, runtime)`**: re-run `verify` authoritatively on the submitted code,
  copy structured results into `trace.info` (state is transient).
- **`@reward`**: from the **verified** submission only (Track A: speedup vs baseline given
  the loss test passes; Track B: −AUC or a normalized transform).
- **`@group_reward`**: relative "fastest/best in group" across a task's rollouts — useful
  RL signal (already prototyped as `fastest_in_group`).
- **`@stop`**: ends the rollout. Today a submission-count cap (`budget_exhausted`); the real
  stop condition depends on the budget decision (§11) — e.g. GPU-hours exhausted → instant
  session termination. Deferred.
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
  8×H100, torchrun), the val set, the baseline script + its reference time. All from config.
- **D. The contract** *(track-dependent)* — what the agent authors vs what the frozen wrapper
  owns (§2): it writes `train.py` freely but must leave the model where the wrapper can
  `validate()` it. **Track A:** open. **Track B:** architecture only — import the frozen
  optimizer/init/base-LR, don't redefine them (the LR multiplier is wrapper-injected); + the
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

**Phase 0 — Route GPU through the Runtime (modal + prime) + baseline e2e.** Replace the
bespoke `modal.Function.from_name` dispatch with a per-run tool that runs `torchrun` via a
config-selected v1 `Runtime` (§7). **Gate: `baseline.py` runs end-to-end and reaches the
target on both `modal` and `prime` by flipping `runtime.type`** — data is present, torchrun
launches, val prints, wall-time is sane. This is the foundational smoke test; nothing else is
trustworthy until it passes. Capture the baseline's reference time/loss here.

**Phase 1 — Frozen wrapper + `run`.** Build the frozen wrapper (script-start→exit timer +
frozen `validate()` on the produced model) and the wrapping mechanism (wrapper-as-entrypoint +
injected handle, §2). Build the `run` iteration tool (runs `train.py` under the wrapper on
modal/prime, returns logs). **Gate: the baseline runs under the wrapper and the wrapper reports
a sane (loss, time)** on both backends. Replace the stdout-trust path.

**Phase 2 — `verify` (re-run) + stats.** Build `verify`: one spot-check re-run on clean,
pinned-hardware under the wrapper; one-sided t-test over the agent's reported N + the re-run
honesty gate → mean wall-time (§2, §6). **Gate: submitting the baseline's code passes `verify`
and matches the Phase-0 reference time.** Reward = verified speedup. (Budget is *not* wired here
— see Phase 5.)

**Phase 3 — Track A polish + modular system prompt + cheap honesty checks.** Refactor
`prompts.py` into swappable fragments + a composer (§9), including the rules-of-conduct fragment
(§9-G2). Add the cheap static/AST honesty checks (frozen-symbol reassignment, val-path reads;
§2). Rewards, group rewards, metrics, stop conditions; make `vf-eval` produce sensible traces.
A complete open-speedrun env, honest by default with the boundary made legible.

**Phase 4 — Track B (constrained / LR-sweep).** Frozen optimizer/init/base-LR modules; the
two-layer tamper check (static AST + the runtime attestation where the wrapper owns the
optimizer step and asserts types/LRs, §4); LR-multiplier sweep driver in the frozen wrapper; AUC
scoring; per-track prompt fragments + config flag. Decide cooldown-fraction exposure here.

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

---

## 11. Open questions / [DECISION]s to revisit

- **Budget — UNDECIDED, deferred (Phase 5); but the metric clarified.** Because runs are
  **sequential** (§7), **GPU-hours = rollout wall-clock = total research time** — the three
  collapse into one quantity. So budget is cleanest framed as a single **research-time clock**
  ("you have ~T left"): intuitive to the agent, and the literal truth. It meters *all* `run`/
  `verify` calls (not just submissions); **exhaustion instantly ends the session**. ($-cost is a
  linear rescale of the same thing; "unbudgeted" stays an option.) Earlier drafts wrongly
  assumed concurrent sandboxes to "spend faster" — there's no fan-out. Today's `max_submissions`
  count is a placeholder. Still deferred (not needed for the env to function), but the prompt's
  budget fragment (§9-E) should speak in this research-time framing.
- **Verification = re-run — DECIDED (§2):** never trust agent-emitted numbers; `verify` re-runs
  the submitted code on clean pinned hardware and measures loss+time itself. Stores only code
  (no checkpoints) — resolves the transient-machine storage problem (both modal/prime sandboxes
  are ephemeral; neither v1 runtime mounts a persistent volume). Anti-smuggling falls out (clean
  re-run from code-defined init). Dropped: checkpoint storage, host weight-re-validation, step-0/
  trajectory anchors, HMAC signing.
- **Re-run cost — DECIDED:** one spot-check re-run per submission (Track A); Track B re-runs ~3
  of the 5–7 LR points. Stats run over the agent's reported N; the re-run gates honesty. Full-N
  re-run kept as a stricter fallback only if cherry-picking proves a problem.
- **Clean-room requirement (technical, deferred):** the `verify` sandbox should be
  network-controlled + isolated from prior runs and on pinned hardware. Noted, not a concern to
  solve now.
- **Code honesty — KNOWN GAP, layered superficial checks (§2):** re-run can't catch a cheat that
  reproduces — chiefly **non-causality / future-token leakage** (no clean fix; flag, don't
  guarantee). Plan: static/AST (Phase 3) → staged LLM judge (Phase 6) → prompt rules (§9-G2).
  Philosophy: deliberately superficial deterrents that make the boundary legible; a determined
  bypass is an interesting, expected failure mode to harden later, not a blocker now.
- **Infra backend — RESOLVED:** modal + prime, interchangeable via the v1 `Runtime`, backend
  as one config knob. Requires replacing the bespoke Modal-dispatch tool (Phase 0).
- **Target val loss:** TBD — set once the baseline + frozen wrapper are stable and we can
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
├── baseline.py          # standalone training script — becomes reference train.py + frozen wrapper (Phase 1); e2e gate in Phase 0
├── prompts.py           # SYSTEM_PROMPT, TASK_PROMPT — to refactor into fragments + composer (Phase 3)
├── state.py             # SpeedrunState
├── servers/speedrun.py  # SpeedrunToolset.modal_run_training — TRUSTS AGENT STDOUT (hackable; Phase 1/2 replaces with run/verify)
└── taskset.py           # Taskset: rewards/metrics/stops (speed_reward currently off unsigned stdout)
modal_app.py             # separately-deployed Modal GPU app (dispatch pattern; replaced by Runtime-routed run in Phase 0)
tokenize_fineweb.py      # FineWeb → binary uint16 shards (done; sp4096 + sp8192 on HF)
```

Known gaps vs. this plan: no frozen wrapper, no `verify`/re-run, no stats,
no Track B, GPU is behind a bespoke Modal dispatch tool rather than routed through the v1
`Runtime`.
</content>
</invoke>
