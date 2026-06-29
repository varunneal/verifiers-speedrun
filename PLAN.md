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

The trust model is **"produce artifacts freely; establish correctness at `verify` time"** —
*not* "constrain what the agent may write." The agent writes its **own full `train.py`** however
it wants (max freedom). A run always emits an artifact as a side effect; whether that artifact
is *verifiable* is decided later, by `verify()`, by auditing what the run actually produced.

| Layer | Role |
| --- | --- |
| **Agent's `train.py`** | full freedom — any architecture, optimizer, schedule, loop, tricks |
| **Frozen runner** (injected into the sandbox) | orchestrates the run: brackets execution, provides the val loop + val data + `frozen_runner.checkpoint_step(step, model)`, saves checkpoints, writes an attestation log |
| **Host tools (`run`/`verify`)** | the trust anchor *outside* the sandbox: measure wall-time, read artifacts back to the host, HMAC-sign them, and **re-validate saved checkpoints host-side** |

The load-bearing idea: **the real anchor is host-side re-validation of saved weights, not
in-sandbox control.** Because the official loss is recomputed host-side from the checkpoint's
*weights*, anything the agent does in-process — monkeypatch the val loop, print fake numbers,
skip `checkpoint_step` — is moot: it just yields an artifact that fails `verify`. This is what
lets the agent keep full script freedom.

### Artifacts: produced always, verified later

Every run produces an artifact (read back from the sandbox to host `runs/` before teardown; the
agent can `cat` it but not forge it — host-signed). It is **not** assumed correct. The artifact
records:

1. **The exact code** run (verbatim, hashed) + **env vars**.
2. **Frozen-runner attestation:** per-checkpoint `(step, wall-time, val-loss)` + cadence + a
   pointer to each saved checkpoint's weights.
3. **Host-measured total wall-time** (added by the `run` tool, not the script).

A **smoke test** is just a run whose script skips `checkpoint_step` or hacks the val loop —
that's fine, its artifact simply won't pass `verify`. A **submission-quality** run calls the
frozen hooks cleanly; `verify` confirms it.

**[DECISION] Sign host-side, verify algorithmically — no LLM judge.** Signing happens in the
trusted `run` tool *outside* the sandbox (in-sandbox signing would leak the HMAC secret to the
agent's code). The tool signs what it captured + a hash of each checkpoint's weights.

### Why this matters concretely (current code is hackable)

Today `SpeedrunToolset.run_training` greps `FINAL_VAL_LOSS:` / `WALL_TIME:` from text the
**agent's own script printed**, and rewards off it — `print("FINAL_VAL_LOSS:0.0")` wins. We
replace stdout-trust with host-signed artifacts whose loss is **re-derived host-side from saved
weights**.

### How `verify` establishes correctness

`verify(artifact_ids)`, host-side, over a bundle:

1. **HMAC** valid on each artifact (untampered since the run).
2. **Re-validate** each saved checkpoint's weights in a clean host-side sandbox → the
   *authoritative* loss curve. (Overrides any in-sandbox val number; in-process tampering can't
   survive this.)
3. **Anti-smuggle anchor:** the step-0 checkpoint must re-validate as *untrained* (≈ random-init
   loss) and the trajectory must be a dense, plausible decreasing curve to the final model — so
   you can't reload a pretrained model into a "2-second run." Manufacturing a consistent
   trajectory costs ≈ real training.
4. **Attestation consistency:** cadence complete, timestamps monotonic, claimed steps match.
5. **Stats:** one-sided test that mean final loss < target across the N runs (§6).

**Score = (host-measured total wall-time, host-re-validated final loss).** Both are measured
*outside* the sandbox, so neither is fakeable; the only residual attack (smuggle a good model
into a short run) is what the step-0 anchor + dense trajectory close. Note this means Track A
scores **total time of a run whose final model clears target** — not "time to reach target
mid-run," which would require trusting in-sandbox per-step timing (the one thing host
re-validation can't re-derive). See §5.

### The wrapping mechanism — how the frozen runner gets control of a free-form script

This is the key Phase-1 build question. The agent writes `train.py` freely; how does the frozen
runner orchestrate it?

- **Recommended (simple):** *runner-as-entrypoint + injected handle.* The `run` tool writes
  `train.py` + the frozen `runner.py` into the sandbox and invokes **`runner.py`** (not the
  agent's script). `runner.py` sets up frozen RNG/val-data/val-fn + the checkpoint dir +
  attestation log, then executes the agent's `train.py` (`runpy.run_path`, or the agent does
  `import frozen_runner`). The agent's loop calls `frozen_runner.checkpoint_step(step, model)`,
  which runs frozen val at cadence and serializes the model's weights. On exit the tool reads
  back `runs/<id>/`, measures total wall-time, and HMAC-signs host-side.
  - *Honest caveat:* it's one process, so the agent **can** monkeypatch `checkpoint_step`. That
    doesn't matter, because correctness rests on host-side re-validation of the saved *weights*
    + the step-0/trajectory anchors — not on the in-process frozen code being un-monkeypatchable.
- **Hardening (if we ever need trustworthy in-run attestation, e.g. for a time-to-target
  metric):** *subprocess isolation.* The runner is the parent process and owns the val loop +
  timer; the agent's `train.py` runs as a child and ships weights to the parent at each
  `checkpoint_step` (pipe / watched file). The parent (unreachable from the child) does val +
  stamps time, so the attestation itself becomes trustworthy without relying on re-validation.

Start with the simple version; the anchor that makes it secure (host re-validation) is the same
either way.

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

Track B keeps the same "agent writes its own `train.py`" freedom as Track A, but adds the
constraint that the agent **must not touch the optimizer, weight init, or base LR** — only
architecture. Since there's no constrained contract to enforce this by construction, Track B
enforcement is `verify`-time auditing, layered:

1. **Frozen imports + static (AST) check.** The agent must build its optimizer/init/base-LR by
   importing the frozen `Muon` / `Adam` / `init_weights` / `BASE_LRS` (not redefining them).
   `verify` statically analyzes the submitted `train.py`: the frozen symbols are imported, not
   shadowed/redefined, and called with the frozen arguments (no overridden LR/betas/init scale).
   Reject the bundle on mismatch.
2. **Init anchor (re-validation).** The step-0 checkpoint must match the frozen init scheme
   (e.g. re-validates to the expected untrained loss band; optionally seed init via a frozen
   helper so the step-0 weights are reproducible). Catches an agent that imports the frozen init
   but bypasses it at runtime.
3. **LR multiplier is runner-injected.** During a sweep the multiplier is applied by the
   **frozen runner**, never set by the agent — the agent's script reads the base LR from the
   frozen module and the runner scales it per-run.

(Track B is the place this auditing must be tightened; Track A doesn't restrict optimizer/init,
so it skips 1–3 and relies only on the §2 anchors.)

---

## 5. Timing & validation cadence

The brief flagged a real tension: timing validation end-to-end could perversely penalize
validating between steps. Resolution:

**[DECISION] Time everything end-to-end (compile + train + val), measured host-side.** The
official wall-time is the `run` tool's measurement of the whole sandbox exec — not the agent's
`time.perf_counter`. Compile time counts (it's real wall-clock the researcher pays).

**[DECISION] Score total time of a run whose final model clears target — not time-to-target.**
"Time to reach target mid-run" would require trusting in-sandbox per-step timestamps, the one
thing host re-validation can't re-derive. "Total time, final model re-validates below target"
needs only the host-measured total + the host re-validation (§2), so it's fully un-fakeable.
This matches §6 (score = mean total wall-time, conditional on final loss < target) and is
exactly modded-nanoGPT's structure.

**Validation cadence:** the agent calls `frozen_runner.checkpoint_step` at a fixed cadence
(e.g. every X = 250 steps + at the end), which runs frozen val and saves a checkpoint. This is
required for the **anti-smuggle trajectory** (§2: dense, re-validatable checkpoints), and it
makes val overhead uniform across submissions (comparability). It is *not* a timing-security
mechanism — the agent could skip it, but then the artifact has no trajectory and fails
`verify`. The current baseline's variable schedule (`125`, then `25`) is replaced by this
frozen cadence.

---

## 6. Submission & statistical verification

A submission is **N run artifacts**, not one. Training is noisy; one lucky run below
target is not a real result.

- **Loss test:** verify with statistical confidence that the *true mean* final val loss
  is below the target. Use a **one-sided test** on the N per-run **host-re-validated** final
  losses (§2) (sample mean + std → one-sided t-test, reject if `p < 0.05` that mean ≥ target).
  modded-nanoGPT has the standard formula/snippets for exactly this — reuse that approach.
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
GPU `Runtime` per run**, runs the agent's `train.py` under the frozen runner (§2), reads the
artifact back to the host, signs it, and tears down. The backend (modal/prime) is one config knob.

**Unify on a single run path — every run always produces an artifact.** There is no "scratch
vs submit" duality: the agent always calls the same `run`. A "smoke test" is just a `run` whose
script skips the frozen hooks — its artifact simply won't pass `verify` (§2). Correctness is a
`verify`-time property, not a property of which tool you called.

- **`run(script, run_id)`** — the only execution tool. Runs the agent's `train.py` in a fresh
  GPU sandbox under the frozen runner, reads `runs/<run_id>/` (attestation + saved checkpoints)
  back to the host, and writes a **host-signed** artifact (code hash + env + attestation +
  host-measured wall-time) to an agent-readable, agent-unforgeable location.
- **`verify(artifact_ids)`** — host-side audit of a bundle (§2): HMAC, re-validate saved
  checkpoints, step-0/trajectory anchor, attestation consistency, one-sided loss test; returns
  pass/fail + the score (mean total wall-time). The agent calls it to confirm its bundle
  qualifies; scoring re-runs it authoritatively at finalize.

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
  (spins up a GPU runtime, runs the agent's `train.py` under the frozen runner, reads the
  artifact back + host-signs it, tears down) and **`verify`** (host-side audit of a bundle:
  re-validate checkpoints + signatures + stats). Replaces the bespoke `modal.Function.from_name`
  path. These are `@vf.tool` methods on a `Toolset` → served as an MCP server; the model calls
  them as `<prefix>_run` / `<prefix>_verify`.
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
- **Rules / protocol** — the agent writes its own `train.py` but must call the frozen
  `checkpoint_step` hooks for the artifact to verify (§2). **Track-dependent**: Track A is open;
  Track B adds "don't touch optimizer/init/base LR — architecture only" + the LR-sweep/AUC objective.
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

**Phase 0 — Route GPU through the Runtime (modal + prime) + baseline e2e.** Replace the
bespoke `modal.Function.from_name` dispatch with a per-run tool that runs `torchrun` via a
config-selected v1 `Runtime` (§7). **Gate: `baseline.py` runs end-to-end and reaches the
target on both `modal` and `prime` by flipping `runtime.type`** — data is present, torchrun
launches, val prints, wall-time is sane. This is the foundational smoke test; nothing else is
trustworthy until it passes. Capture the baseline's reference time/loss here.

**Phase 1 — Frozen runner + the wrapping mechanism + host-signed `run`.** Build the frozen
runner (val loop/data, `checkpoint_step`, attestation log, checkpoint saving) and the wrapping
mechanism (runner-as-entrypoint + injected handle, §2). Build the unified `run` tool (runs the
agent's `train.py` under the runner, reads artifacts back, host-signs), the artifact schema +
signer. **Gate: the baseline, run through the frozen runner on modal/prime, produces a valid
signed artifact end-to-end** (checkpoints saved, attestation consistent). Replace the
stdout-trust path — this kills the current reward hack.

**Phase 2 — `verify` + stats.** The `verify` tool: host-side re-validation of saved checkpoints
+ HMAC + step-0/trajectory anchor + attestation consistency + one-sided t-test vs target →
mean total wall-time (§2, §6). Reward = verified speedup. (Budget is *not* wired here — see
Phase 5.)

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
- **Wrapping mechanism — DECIDED, build in Phase 1:** agent writes its own `train.py`; the
  frozen runner wraps it (runner-as-entrypoint + injected handle), and correctness is a
  `verify`-time property anchored on host-side re-validation of saved checkpoints (§2). Open
  detail: whether the simple single-process version suffices or we need subprocess isolation
  (only if a future metric needs trustworthy in-run attestation).
- **Anti-smuggle robustness:** the step-0-untrained + dense-trajectory check makes faking cost
  ≈ real training, but isn't a hard proof. Revisit if it proves gameable (option: spot
  re-training audits). Choosing total-time-final-below-target (not time-to-target) keeps this
  the *only* residual attack.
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
├── baseline.py          # standalone training script — becomes reference train.py + frozen runner (Phase 1); e2e gate in Phase 0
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
