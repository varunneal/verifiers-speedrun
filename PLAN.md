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

The whole design hinges on a clean split between **what the agent authors** and **what the
frozen runner owns**. Every official run goes through the runner — there is no second,
"free" execution path (see §7: one unified `run`).

| Owned by | What | Why |
| --- | --- | --- |
| **Agent (contract)** | model architecture, optimizer construction, LR schedule, # steps | the research surface — the things worth studying |
| **Frozen runner** | weight init, data pipeline, val loop, val data, timing, the outer step loop, metric emission | everything that determines the *score* — so the score can't be faked |

The agent still has full freedom *around* this — bash, GPU, edit files, run as much as it
wants — but a **run's official loss and time are produced entirely by frozen code starting
from frozen init**. The agent fills a contract; it does not write the data loader or the
stopwatch. (This is tighter than "agent writes the whole script"; see "How freezing actually
works" below for why that weaker version is hackable.)

### Artifacts: the unforgeable unit

A successful run produces a **log file artifact the agent may not tamper with**. The
artifact schema (the baseline script already gestures at this — `FINAL_VAL_LOSS:`,
`WALL_TIME:`) should be a consistent, machine-parsable dump of:

1. **The exact code** used to generate it (verbatim, hashed).
2. **The exact environment variables** used.
3. **Val-loss metrics** in a fixed, consistently parsable format (per-validation-step
   losses + final + timing).

**[DECISION] Sign artifacts host-side, verify algorithmically — no LLM judge.** v1 ships an
LLM judge (`verifiers/v1/judge.py`) but we don't need it. The signing must happen **host-side**
(in the trusted `run` tool, outside the GPU sandbox) — *not* inside the sandbox, because the
agent runs arbitrary code there and would read the HMAC secret and forge. The tool signs what
**it** captured (host-measured wall-time + frozen-runner-emitted loss + code hash). The agent
can read artifacts, never forge one. Verification = recompute signature + recompute stats.

### Why this matters concretely (current code is hackable)

Today `SpeedrunToolset.run_training` trusts the agent's script stdout: it greps for
`FINAL_VAL_LOSS:`/`WALL_TIME:` from text the **agent's own script printed**, and
`speed_reward` rewards off that. An agent can simply `print("FINAL_VAL_LOSS:0.0")`. The
plan replaces stdout-trust with **host-signed metrics from a frozen runner**.

### How freezing actually works (and why the obvious versions are hackable)

Two tempting designs both fail:

- *"Agent writes the whole script; we stitch in a frozen `validate()`":* the agent's code
  shares the process with the frozen val, so it can monkeypatch it or just print fake metrics
  the tool picks up. And in-sandbox signing leaks the secret (above).
- *"Record the final checkpoint; re-validate it host-side for the authoritative loss":* fixes
  *loss* but is hackable on *time* — the agent trains a good model slowly in one run, saves it,
  then in a "2-second run" reloads and re-emits it. Decoupling training-time from the model
  breaks the timing metric.

The defense against both is the same: **the frozen runner owns enough of the loop to guarantee
training-from-scratch.** It controls weight init (frozen RNG), the data pipeline, the val loop,
the timer, and the outer step loop; the agent supplies model architecture, optimizer
construction, LR schedule, and # steps through a **contract** (e.g. a module exposing
`build_model()` / `build_optimizers(params)` / `lr_schedule(step)` / `STEPS`). The runner
imports those, runs *its* loop from frozen init, and the **host-side tool** times the whole
sandbox exec and signs the result.

This is tighter than "write the whole training script," but the freedom it removes (owning the
data loader / stopwatch) isn't research; the freedom it keeps (architecture, optimizer,
schedule) is exactly the interesting surface. It also makes Track B fall out naturally — that
track is just a stricter contract (architecture only) on the same runner.

**Open sub-question (Phase 1):** exactly where to draw the contract line — how much of the
training step the agent may author vs. the runner drives — trading freedom against
verifiability. Leaning: runner owns init/data/val/timer/outer-loop; agent owns
model/optimizer/schedule/steps and (optionally) the inner micro-step body.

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

1. **Frozen modules, not editable sections.** In Track B the optimizer defs, init scheme, and
   base per-param LRs move from the agent's contract into the **frozen runner** (in Track A the
   agent owns them). So the agent's contract only fills `build_model()`; init/optimizer/LR come
   from frozen code. "Did the agent touch the optimizer" is enforced by construction — there's
   nothing to diff.
2. **Diff / AST check as backstop.** If any optimizer wiring must live in the agent's
   contract, `verify` does an AST-level comparison of the relevant nodes against the frozen
   reference and rejects the bundle on mismatch. Cheaper to reason about if mechanism (1)
   covers most of it.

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
- The official wall-time is measured **host-side** (the `run` tool times the whole sandbox
  exec), not the agent's `time.perf_counter`.

Note: now that the frozen runner owns init/data/loop/timer (§2), forced cadence is **no longer
a security requirement** — the agent can't skip frozen val to fake a faster time, because it
doesn't own the loop. Keep the fixed cadence anyway for *comparability* (uniform val overhead
across submissions), not anti-hacking.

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

Note: `modal`/`prime` provision a **fresh sandbox per run** and tear it down after — costs
provisioning time, but a clean room per run is a *feature* for tamper-proof submission.

### [DECISION] GPU behind a per-run tool; one unified `run` + a `verify`

Don't run the harness *inside* a GPU runtime (it would hold an H100 idle while the agent
reads logs / thinks / edits). Instead the harness runs cheap, and a **tool spins up a
GPU `Runtime` per run**, executes the agent's contract under the frozen runner, collects a
host-signed artifact, and tears down. The backend (modal/prime) is one config knob.

**Unify on a single run path — every run always produces a signed artifact.** There is no
"scratch vs submit" duality: the agent always calls the same `run`, which always goes through
the frozen runner and always emits a signed artifact. A "smoke test" is just a `run` with few
steps — it produces a legit (but unimpressive) artifact, same as any other. This removes a
whole class of "did the scratch path cheat and get passed off as a submission" ambiguity:
every artifact is trustworthy by construction.

- **`run(contract, run_id)`** — the only execution tool. Runs the agent's contract in a fresh
  GPU sandbox under the frozen runner (init/data/val/timer/loop), and writes a **host-signed**
  artifact (code hash + env + per-val losses + timestamps + wall-time) to an agent-readable,
  agent-unforgeable location.
- **`verify(artifact_ids)`** — takes a set of artifacts and checks they're legitimate (valid
  host signatures, untampered, matching code hash across the set) and that they clear the bar
  (the one-sided statistical test that mean final loss < target); returns pass/fail + the
  score (mean wall-time). The agent calls it to confirm its bundle qualifies; scoring re-runs
  it authoritatively at finalize.

So "submission" is just *selecting a bundle of already-produced artifacts and verifying them* —
not a separate kind of run. Experimentation freedom and submission rigor are independent of the
backend, and (for now) of any budget (§11).

---

## 8. Mapping to verifiers v1 (how the pieces land)

- **Taskset** (`taskset.py`): owns tasks, tools, rewards, metrics, stops; a `track` config
  field selects A vs B. Reads target loss, sweep grid (and later, budget) from config.
- **`setup(task, runtime)`**: provision the frozen runner + frozen modules + baseline +
  data spec into the runtime before the agent starts.
- **Toolset(s)** (`servers/`): two tools over a backend-selected `Runtime` (§7) — **`run`**
  (spins up a GPU runtime, executes the agent's contract under the frozen runner, host-signs
  the artifact, tears down) and **`verify`** (checks an artifact bundle's signatures + runs the
  stats). Replaces the bespoke `modal.Function.from_name` path. These are `@vf.tool` methods on
  a `Toolset` → served as an MCP server; the model calls them as `<prefix>_run` / `<prefix>_verify`.
- **Harness:** `bash_edit` (bash + edit + MCP) — already the default; good fit. The agent
  gets a real shell. (`SUPPORTS_MCP = True`.)
- **`finalize(task, trace, runtime)`**: scrape signed artifacts from the runtime, re-run
  `verify` authoritatively (signatures + stats), copy structured results into `trace.info`
  (state is transient).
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

The agent's system prompt is large and load-bearing, and it **must be built from swappable
modular fragments**, not a single monolithic string. Different tracks/configs/experiments
need different combinations, and we want to A/B individual pieces cleanly.

**Fragments (each an independent, named block):**
- **Role / framing** — "you are an autonomous ML-training researcher…"
- **Environment facts** — hardware, data, tokenizer, val target, time limit.
- **Rules / contract** — the run contract (what the agent authors vs what the frozen runner
  owns, §2). **Track-dependent**: Track A = model/optimizer/schedule/steps; Track B tightens
  to architecture-only and swaps in the LR-sweep/AUC objective.
- **Tools** — `bash`, `edit`, `run`, `verify` and what each does.
- **Submission protocol** — `run` produces signed artifacts; `verify` a bundle; N-run
  requirement; statistical loss test.
- **Budget** — only once budget exists (§11): metric, how to check remaining, that running
  out **instantly terminates the session**.
- **Strategy hints** — optional, swappable, *toggleable*. Whether to include hand-holding
  hints is itself an experimental knob (measures unaided research ability vs guided).
- **Working style** — autonomy, scratchpad/notes discipline, hypothesis tracking.

**Design:** keep these as named pieces in `prompts.py` with a small composer that assembles
the prompt from `(track, config, flags)`. Today `prompts.py` is a monolithic `SYSTEM_PROMPT`
+ `TASK_PROMPT` with `.format()` — refactor into fragments + a builder (Phase 3).

---

## 10. Phased implementation plan

Rough ordering; each phase should leave the env runnable.

**Phase 0 — Route GPU through the Runtime (modal + prime).** Replace the bespoke
`modal.Function.from_name` dispatch with a per-run tool that runs `torchrun` via a
config-selected v1 `Runtime` (§7). Confirm the *same* code runs the baseline end-to-end on
both `modal` and `prime` by flipping `runtime.type`.

**Phase 1 — Frozen runner + contract + host-signed `run`.** Split `baseline.py` into the
*frozen runner* (init/data/val/timer/outer-loop, metric emission) and the *agent contract*
(model/optimizer/schedule/steps — see §2). Decide where the contract line sits. Build the
unified `run` tool (executes the contract under the runner, host-signs the artifact), the
artifact schema + signer + a deterministic verifier. Replace the stdout-trust path. This kills
the current reward hack.

**Phase 2 — `verify` + stats.** The `verify` tool: take a bundle of signed artifacts → check
signatures + matching code hash → one-sided t-test vs target → mean wall-time. Reward =
verified speedup. (Budget is *not* wired here — see Phase 5.)

**Phase 3 — Track A polish + modular system prompt.** Refactor `prompts.py` into swappable
fragments + a composer (§9). Rewards, group rewards, metrics, stop conditions; make `vf-eval`
produce sensible traces. This is a complete, un-hackable open-speedrun env.

**Phase 4 — Track B (constrained / LR-sweep).** Frozen optimizer/init/base-LR modules +
tamper backstop; LR-multiplier sweep driver in the frozen runner; AUC scoring; per-track
prompt fragments + config flag. Decide cooldown-fraction exposure here.

**Phase 5 — Budget / metering (deferred; design undecided).** Pick the budget metric
(GPU-hours leading candidate — see §11), meter usage across *all* `run` calls (and concurrent
sandboxes), expose remaining budget to the agent, and make exhaustion the terminal `@stop`.
Not needed for the env to function; add once the metric is decided.

**Phase 6 — later / nice-to-have.** Internet access for the agent (paper reading); the
`sp8192` tokenizer variant as an alternate task; larger sweeps; difficulty ladder.

---

## 11. Open questions / [DECISION]s to revisit

- **Budget — UNDECIDED, deferred (Phase 5):** *not* settled, and not needed yet. Candidate
  metrics: GPU-hours (leading — most principled), $ cost, or unbudgeted/"free". **GPU-hours**
  is appealing because it meters real compute regardless of how the agent parallelizes — the
  agent could run **multiple modal/prime sandboxes simultaneously** and all of it counts
  against one pool; **exhaustion instantly terminates the session** (the agent is told this).
  Whatever we pick, it meters *all* `run` calls, not just verified submissions — so it's
  decoupled from the run/verify split (§7). Today's `max_submissions` count is a placeholder,
  not the design.
- **Contract line (Phase 1):** exactly how much of the training step the agent authors vs the
  frozen runner drives — the freedom/verifiability trade in §2. Leaning: runner owns
  init/data/val/timer/outer-loop; agent owns model/optimizer/schedule/steps.
- **Infra backend — RESOLVED:** modal + prime, interchangeable via the v1 `Runtime`, backend
  as one config knob. Requires replacing the bespoke Modal-dispatch tool (Phase 0).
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
├── baseline.py          # standalone training script — to be split into frozen runner + agent contract (Phase 1)
├── prompts.py           # SYSTEM_PROMPT, TASK_PROMPT — to refactor into fragments + composer (Phase 3)
├── state.py             # SpeedrunState
├── servers/speedrun.py  # SpeedrunToolset.modal_run_training — TRUSTS AGENT STDOUT (hackable; Phase 1/2 replaces with run/verify)
└── taskset.py           # Taskset: rewards/metrics/stops (speed_reward currently off unsigned stdout)
modal_app.py             # separately-deployed Modal GPU app (dispatch pattern; replaced by Runtime-routed run in Phase 0)
tokenize_fineweb.py      # FineWeb → signed uint16 shards (done; sp4096 + sp8192 on HF)
```

Known gaps vs. this plan: no frozen runner, no host-signed artifacts, no `verify`/stats,
no Track B, GPU is behind a bespoke Modal dispatch tool rather than routed through the v1
`Runtime`.
</content>
</invoke>
