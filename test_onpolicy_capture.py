"""Run on-policy CPU tests on Modal with output capture."""

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[0]
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper"

app = modal.App("halo-onpolicy-tests-v2")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(REPO, "/workspace", ignore=[".git", "info", "**/__pycache__", ".env"])
)


@app.function(image=image, timeout=1800)
def run_cpu_tests() -> str:
    """Run the on-policy rounds CPU tests with verbose output."""
    result = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-v",
            "-s",
            "-m",
            "cpu",
            "tests/cpu/data/test_arithmetic_chains_generator.py",
            "tests/cpu/inference/test_local_sampling.py",
            "tests/cpu/inference/test_local_sampling_load.py",
            "tests/cpu/inference/test_onpolicy_rounds.py",
        ],
        cwd="/workspace",
        capture_output=False,
        text=True,
    )
    return f"\n\n=== TESTS COMPLETE ===\nReturn code: {result.returncode}"


@app.local_entrypoint()
def main():
    print("Starting on-policy rounds tests...")
    output = run_cpu_tests.remote()
    print(output)
