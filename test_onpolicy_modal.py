"""Run on-policy CPU tests on Modal using the Halo image."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[0]
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"

app = modal.App("halo-onpolicy-tests")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(REPO, "/workspace", ignore=[".git", "info", "**/__pycache__", ".env"])
)


@app.function(image=image, timeout=1800)
def run_cpu_tests() -> str:
    """Run the on-policy rounds CPU tests."""
    result = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-v",
            "-m",
            "cpu",
            "tests/cpu/data/test_arithmetic_chains_generator.py",
            "tests/cpu/inference/test_local_sampling.py",
            "tests/cpu/inference/test_local_sampling_load.py",
            "tests/cpu/inference/test_onpolicy_rounds.py",
        ],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )
    return f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}\n\nReturn code: {result.returncode}"


@app.local_entrypoint()
def main():
    output = run_cpu_tests.remote()
    print(output)
