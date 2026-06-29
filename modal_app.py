"""Modal app for running nanogpt-speedrun training jobs.

Deploy with:
    uv run modal deploy modal_app.py
"""

import modal

app = modal.App("nanogpt-speedrun")

training_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12", "numpy", "huggingface_hub")
    .run_commands(
        "python -c \""
        "from huggingface_hub import snapshot_download; "
        "snapshot_download("
        "  repo_id='varunneal/fineweb-tokenized', "
        "  repo_type='dataset', "
        "  allow_patterns='sp4096/*', "
        "  local_dir='/data'"
        ")\"",
    )
)


@app.function(
    image=training_image,
    gpu="H100",
    timeout=7200,
    memory=65536,
)
def run_training(code: str, env: dict | None = None) -> str | None:
    """Execute a training script on H100 via torchrun and return stdout."""
    import subprocess
    import tempfile
    import os

    num_gpus = len(os.environ.get("NVIDIA_VISIBLE_DEVICES", "0").split(","))
    try:
        import torch
        num_gpus = torch.cuda.device_count() or 1
    except Exception:
        pass

    error_file = "/tmp/torchelastic_error.json"
    run_env = {**os.environ, **(env or {}), "TORCHELASTIC_ERROR_FILE": error_file}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        script_path = f.name

    try:
        result = subprocess.run(
            [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={num_gpus}",
                script_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=7200,
            env=run_env,
        )
        output = result.stdout
        if result.returncode != 0 and os.path.exists(error_file):
            with open(error_file) as ef:
                output += f"\n[ERROR_FILE]: {ef.read()[-4000:]}"
        return output
    except subprocess.TimeoutExpired:
        return "[ERROR]: Training script timed out (2 hour limit)"
    except Exception as e:
        return f"[ERROR]: {e}"
    finally:
        os.unlink(script_path)
