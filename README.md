# nanogpt-speedrun

Verifiers v1 environment for ML autoresearch. An LLM agent iteratively modifies and submits GPT training scripts to GPU hardware (Modal), aiming to reach a target validation loss in minimal wall-clock time.

## Setup

```bash
uv pip install -e /Users/varun/Projects/verifiers/ --force-reinstall --no-deps
uv run modal deploy modal_app.py
```

## Eval

```bash
uv run vf-eval nanogpt-speedrun
```

## Challenge

- ~162M param GPT, FineWeb 10B, SentencePiece tokenizer (vocab_size=4096)
- H100 GPU(s) via torchrun
- Target: 3.28 val loss
- Metric: seconds to reach target
- 30 minute hard limit per run
- Agent gets bash, file editing, and `modal_run_training` (submit to GPU)
