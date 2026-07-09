"""CPU smoke of the agent-surface `run()` → ledger → `submit_bundle` path — no GPU, real runtime.

The unit tests drive `run()` against a FakeRuntime; this exercises it against a REAL local
`SubprocessRuntime` (real `runtime.write`/`run_background`/`read`, a real `torchrun` launch, real
`frozen_runner` record emission) — the same objects the on-box driver uses, minus the GPU. It stands
in a tiny FAKE `train.py` for the real (torch/cuda) one: the fake just imports the shipped
`frozen_runner` and calls `emit_result(...)` (pure — no cuda/dist), producing a genuine §6
`result.json` that `run()` reads back, stamps, and ledgers. So it proves the plumbing end-to-end
(file layout under `runs/<run_id>/`, the detached launch + poll + recover, the ledger, the bundle
validation + AUC).

*** LINUX / on-box ONLY. *** `torchrun --standalone` sets up a c10d rendezvous that hangs on macOS
(the TCPStore can't resolve the local host — `gai error: 8`), so this script only completes on Linux
(a Linux dev box, or the Modal container). On macOS use the on-box equivalents instead:
`modal run scripts/run_test2_onbox.py::check` (the same plumbing check on a cheap CPU container) and
then the GPU smoke (`LR_MULTS=0.5,2.0 TRAIN_STEPS=20 modal run scripts/run_test2_onbox.py`).

Run:  .venv/bin/python scripts/smoke_run_local.py      # Linux/on-box only
Exit: 0 = the whole path worked (valid bundle, an AUC); 1 = something broke.
"""

from __future__ import annotations

import asyncio
import os
import sys

# The real (H100) training image has `torchrun` on PATH; running the interpreter directly on a laptop
# does not. Point the child's PATH at the venv's bin so the launched `torchrun` resolves — a
# smoke-only concern (`_run_job_on_box` hardcodes `torchrun`, as it should for the box).
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

from verifiers.v1.runtimes import make_runtime
from verifiers.v1.runtimes.subprocess import SubprocessConfig

from nanogpt_speedrun.submit import submit_bundle
from nanogpt_speedrun.training import run

# A stand-in train.py: emit a real §6 result.json via the shipped frozen_runner (pure path — no GPU).
# The loss varies with the injected $LR_MULT so the two points differ and the AUC is non-degenerate;
# frozen_runner pulls run_id / lr_mult / n_steps / code_sha256 from the env `run()` injected.
FAKE_TRAIN = """
import os
import frozen_runner
lr = float(os.environ.get("LR_MULT", "1.0"))
frozen_runner.emit_result(final_val_loss=2.5 + 0.2 * lr, wall_time=1.5, training_time=1.0)
"""

SMOKE_GRID = [0.5, 2.0]
N_STEPS = 20


async def main() -> int:
    rt = make_runtime(SubprocessConfig(), name="smoke-run-local")
    await rt.start()
    ledger: dict = {}
    try:
        for i, mult in enumerate(SMOKE_GRID):
            print(f"[smoke] point {i} lr_mult={mult} — launching torchrun (CPU) ...", flush=True)
            record, logs = await run(
                rt, FAKE_TRAIN,
                lr_mult=mult, ledger=ledger, n_steps=N_STEPS,
                run_id=f"pt{i}", nproc_per_node=1, poll_interval=1, timeout=120,
            )
            print(f"[smoke]   -> ledgered {record['run_id']}: loss={record['final_val_loss']} "
                  f"lr_mult={record['lr_mult']} n_steps={record['n_steps']}", flush=True)
            if record["final_val_loss"] is None:
                print(f"[smoke] FAIL: point {i} produced no result.json. Tail:\n{logs[-1500:]}",
                      flush=True)
                return 1
    finally:
        await rt.stop()

    scored = submit_bundle(list(ledger.values()), grid=tuple(SMOKE_GRID), n_steps=N_STEPS)
    print(f"\n[smoke] submit_bundle -> valid={scored['valid']} reason={scored['reason']}", flush=True)
    if not scored["valid"]:
        print("[smoke] FAIL: bundle malformed.", flush=True)
        return 1
    print(f"[smoke] AUC={scored['auc']:.4f}  code_sha256={scored['code_sha256'][:12]}  "
          f"points={scored['n_points']}", flush=True)
    for pt in scored["curve"]:
        print(f"    {pt['lr_mult']}x  loss={pt['final_val_loss']}  clipped={pt['clipped_loss']:.4f}",
              flush=True)
    ok = scored["auc"] is not None and scored["n_points"] == len(SMOKE_GRID)
    print("\n[smoke] " + ("PASS ✓" if ok else "FAIL ✗"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
