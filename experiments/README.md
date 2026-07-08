# experiments/

Hand-authored `train.py` variants, one folder each — how we play the agent (Test 2 onward)
before the Phase-4 harness exists.

A variant is **just `train.py`**: copy the reference, edit only what the Track B contract allows
(see `nanogpt_speedrun/train.py`'s docstring). The SSOT ships `frozen_runner.py` /
`frozen_optimizer.py` from the package — don't copy them here.

```
experiments/<name>/
  train.py     # the variant — `diff` against nanogpt_speedrun/train.py is the change
  result.json  # the sweep's curve + AUC (the experiment headline)
  NOTES.md     # prose only: hypothesis + one-line verdict + the run_ids behind the curve
```

Each sweep point emits a self-contained run record `runs/<run_id>/{log.txt, result.json}` (PLAN §6):
`log.txt` opens with the script's own source, then the runner's strict `step:… val_loss:… train_time:…ms`
lines; `result.json` is the machine record. (Where those records are tracked in git — the "logs in
git" layout — is still being wired.)

Sweep it (Modal H100, $):

```
SCRIPT=experiments/<name>/train.py TRAIN_STEPS=1000 \
LR_MULTS=0.1,0.5,1,2,5,10,20 TAG=<name> \
.venv/bin/python -u scripts/run_sweep_h100.py
```
