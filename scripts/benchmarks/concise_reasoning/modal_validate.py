"""Run CPU checks and one paired validation with a 50-minute H200 ceiling and no retries."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
WORKSPACE = "/Users/nrieger/Documents/Projects/halo-private"
CONVERSATION = "codex 01a23fdc-45c2-7560-ad03-dc0d53342608"
RUN_ID = "concise-validation-20261204"
REMOTE = Path("/mnt/halo") / RUN_ID
FROZEN = Path("/workspace/competition/artifacts/concise-reasoning/frozen")
BASE = "thinkingmachines/Inkling-2-Mini"
CANDIDATE = "/mnt/halo/final/rounds2/round_1/merged"

app = modal.App("halo-concise-validation")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        REPO,
        "/workspace",
        ignore=[
            ".git",
            ".env",
            ".env.*",
            "keys",
            ".aws",
            ".claude",
            ".codex",
            ".agents",
            "info",
            "data",
            "checkpoints",
            "modal_out",
            "**/__pycache__",
        ],
    )
    .add_local_file("/tmp/rd/halo-base.tar.gz", "/tmp/rd/halo-base.tar.gz")
)
volume = modal.Volume.from_name("halo-runs", version=2)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def register_job(name, gpu, log):
    identifier = str(uuid.uuid4())
    path = Path.home() / ".local/state/researchdesk/jobs" / f"{identifier}.json"
    exit_file = REMOTE / f"{identifier}.exit.json"
    write_json(
        path,
        {
            "version": 1,
            "id": identifier,
            "name": name,
            "project": WORKSPACE,
            "kind": "process",
            "submitted": time.time(),
            "started": time.time(),
            "status": "unknown",
            "pid": os.getpid(),
            "usesGPU": gpu,
            "processStart": subprocess.check_output(
                ["ps", "-p", str(os.getpid()), "-o", "lstart="], text=True
            ).strip(),
            "log": str(log),
            "exitFile": str(exit_file),
            "conversation": CONVERSATION,
        },
    )
    shutil.copy2(path, REMOTE / f"{identifier}.job.json")
    return exit_file


def run_checks(log):
    checks = [
        [
            "ruff",
            "check",
            "scripts/benchmarks/concise_reasoning",
            "halo",
            "competition",
        ],
        [
            "pytest",
            "-q",
            "-x",
            "--tb=short",
            "-m",
            "cpu",
            "tests/cpu/inference/test_local_sampling.py",
            "tests/cpu/inference/test_onpolicy_rounds.py",
            "tests/cpu/inference/test_local_sampling_load.py",
            "tests/cpu/data/test_arithmetic_chains_generator.py",
            "tests/cpu/inference/test_concise_validation.py",
        ],
    ]
    for command in checks:
        print("CHECK", command, flush=True)
        result = subprocess.run(
            command, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, timeout=900, check=False
        )
        if result.returncode:
            return result.returncode
    baseline = Path("/mnt/halo/tmp/concise-base-37fee13f")
    baseline.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/tmp/rd/halo-base.tar.gz") as archive:
        archive.extractall(baseline, filter="data")
    outcomes = {}
    for label, checkout in (("base", baseline), ("head", Path("/workspace"))):
        junit = REMOTE / f"{label}-conventions.xml"
        command = ["pytest", "-q", "--tb=short", "-m", "cpu", "tests/cpu/conventions", f"--junitxml={junit}"]
        print("CONVENTIONS", label, flush=True)
        with (REMOTE / f"{label}-conventions.log").open("w") as output:
            result = subprocess.run(
                command,
                cwd=checkout,
                env={**os.environ, "PYTHONPATH": str(checkout)},
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=False,
            )
        failures = []
        if junit.exists():
            tree = ET.parse(junit)
            failures = sorted(
                (case.get("classname"), case.get("name"))
                for case in tree.iter("testcase")
                if case.find("failure") is not None or case.find("error") is not None
            )
        outcomes[label] = {"exitCode": result.returncode, "failures": failures}
        write_json(REMOTE / "conventions-comparison.json", outcomes)
        volume.commit()
        if result.returncode not in (0, 1) or (result.returncode and not failures):
            return result.returncode or 1
    base_failures = {tuple(failure) for failure in outcomes["base"]["failures"]}
    head_failures = {tuple(failure) for failure in outcomes["head"]["failures"]}
    outcomes["new_failures"] = sorted(head_failures - base_failures)
    write_json(REMOTE / "conventions-comparison.json", outcomes)
    print(json.dumps(outcomes), flush=True)
    if outcomes["new_failures"]:
        return 1
    return 0


@app.function(
    image=image,
    cpu=(2, 2),
    memory=(8192, 8192),
    volumes={"/mnt/halo": volume},
    timeout=2100,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def preflight():
    REMOTE.mkdir(parents=True, exist_ok=True)
    log_path = REMOTE / "checks.log"
    exit_file = register_job("Concise reasoning CPU validation checks", False, log_path)
    rc = 1
    try:
        with log_path.open("w") as log:
            rc = run_checks(log)
        print(log_path.read_text()[-12000:], flush=True)
        return rc
    except subprocess.TimeoutExpired:
        rc = 124
        print(log_path.read_text()[-12000:], flush=True)
        return rc
    finally:
        write_json(exit_file, {"exitCode": rc, "ended": time.time()})
        volume.commit()


@app.function(
    image=image,
    gpu="H200",
    cpu=(2, 2),
    memory=(65536, 65536),
    volumes={"/mnt/halo": volume},
    timeout=3000,
    retries=0,
    max_containers=2,
    scaledown_window=2,
)
def validate(seed=0):
    """Evaluate the base and the candidate on the frozen items at one sampling seed; seed 0 keeps the original names."""
    REMOTE.mkdir(parents=True, exist_ok=True)
    tag = "" if seed == 0 else f"-seed{seed}"
    log_path = REMOTE / f"validation{tag}.log"
    exit_file = register_job(f"Paired concise reasoning large-cap validation, seed {seed}", True, log_path)
    rc = 1
    start = time.monotonic()
    try:
        if not (Path(CANDIDATE) / "config.json").is_file():
            raise FileNotFoundError(CANDIDATE)
        disk = shutil.disk_usage("/mnt/halo")
        if disk.free < 5 * 1024**3:
            raise OSError("Validation needs at least 5 GiB of free volume space")
        subprocess.run(["nvidia-smi"], check=True)
        subprocess.run(["free", "-h"], check=True)
        for filename in ("items.jsonl", "metadata.json", "plan.json"):
            shutil.copy2(FROZEN / filename, REMOTE / filename)
        write_json(
            REMOTE / "hardware.json",
            {
                "gpu": subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True
                ).strip(),
                "image": "public.ecr.aws/whitecircle/halo:hopper",
                "gpu_timeout_seconds": 3000,
                "started": time.time(),
                "pricing_upper_estimate_usd": 4.67,
                "pricing_note": "GPU + requested CPU/RAM at published standard rates; excludes startup/storage.",
            },
        )
        with log_path.open("w", buffering=1) as log:
            for label, model in (("base", BASE), ("round2", CANDIDATE)):
                remaining = 2880 - (time.monotonic() - start)
                if remaining < 60:
                    raise TimeoutError("Validation wall-time budget exhausted")
                command = [
                    sys.executable,
                    "scripts/benchmarks/concise_reasoning/validate.py",
                    "--model",
                    model,
                    "--items",
                    str(REMOTE / "items.jsonl"),
                    "--metadata",
                    str(REMOTE / "metadata.json"),
                    "--output",
                    str(REMOTE / f"{label}{tag}.jsonl"),
                    "--seed",
                    str(seed),
                ]
                print("EVALUATING", label, "remaining seconds", remaining, flush=True)
                with subprocess.Popen(
                    command, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                ) as process:
                    try:
                        result_code = process.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        raise
                write_json(REMOTE / f"{label}{tag}.exit.json", {"exitCode": result_code, "ended": time.time()})
                volume.commit()
                if result_code:
                    rc = result_code
                    return rc
        rc = 0
        return rc
    except subprocess.TimeoutExpired:
        rc = 124
        return rc
    finally:
        write_json(exit_file, {"exitCode": rc, "ended": time.time()})
        write_json(REMOTE / f"exit{tag}.json", {"exitCode": rc, "ended": time.time()})
        volume.commit()


@app.function(
    image=image,
    cpu=(0.125, 0.125),
    memory=(512, 512),
    volumes={"/mnt/halo": volume},
    timeout=5400,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def continue_in_cloud():
    REMOTE.mkdir(parents=True, exist_ok=True)
    log_path = REMOTE / "orchestration.log"
    exit_file = register_job("Cloud handoff for capped concise validation", False, log_path)
    rc = 1
    try:
        deadline = time.monotonic() + 2100
        while time.monotonic() < deadline:
            volume.reload()
            comparison = REMOTE / "conventions-comparison.json"
            if comparison.exists():
                result = json.loads(comparison.read_text())
                if "new_failures" in result:
                    if result["new_failures"]:
                        write_json(REMOTE / "handoff.json", {"status": "stopped", "reason": "new CPU test failures"})
                        return 1
                    write_json(REMOTE / "handoff.json", {"status": "GPU evaluation starting", "time": time.time()})
                    volume.commit()
                    rc = validate.remote()
                    return rc
            time.sleep(15)
        rc = 124
        return rc
    finally:
        write_json(exit_file, {"exitCode": rc, "ended": time.time()})
        volume.commit()


@app.local_entrypoint()
def main(seeds: str = ""):
    if seeds:
        codes = [call.get() for call in [validate.spawn(int(seed)) for seed in seeds.split(",")]]
        raise SystemExit(max(codes))
    raise SystemExit(continue_in_cloud.remote())
