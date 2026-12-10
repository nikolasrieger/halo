"""Check that a request in flight on one Mini adapter version survives the load of the next and the unload of the first."""

import argparse
import json
import shutil
import threading
import time
from pathlib import Path
from urllib.error import HTTPError

from check_adapter import BASE, request
from safetensors.torch import load_file, save_file

PROMPT = "List the first twenty prime numbers, one per line, with a short comment on each."
TOKENS = 160


def complete(port, model):
    reply = request(
        port,
        "/v1/completions",
        {"model": model, "prompt": PROMPT, "temperature": 0, "max_tokens": TOKENS, "seed": 0},
    )
    return reply["choices"][0]["text"]


def scaled_copy(source, target, factor):
    shutil.copytree(source, target, dirs_exist_ok=True)
    weights = load_file(str(target / "adapter_model.safetensors"))
    save_file(
        {name: tensor * factor if "lora_B" in name else tensor for name, tensor in weights.items()},
        str(target / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("--port", type=int, default=8123)
    args = parser.parse_args()
    second = Path("/tmp/mini-adapter-v2")
    scaled_copy(Path(args.adapter), second, 0.0)
    request(args.port, "/v1/load_lora_adapter", {"lora_name": "mini-v1", "lora_path": args.adapter})
    reference = complete(args.port, "mini-v1")
    outcome = {}

    def in_flight():
        try:
            outcome["text"] = complete(args.port, "mini-v1")
        except (HTTPError, OSError) as error:
            outcome["error"] = repr(error)

    thread = threading.Thread(target=in_flight)
    thread.start()
    time.sleep(0.4)
    request(args.port, "/v1/load_lora_adapter", {"lora_name": "mini-v2", "lora_path": str(second)})
    request(args.port, "/v1/unload_lora_adapter", {"lora_name": "mini-v1"})
    thread.join(timeout=300)
    second_text = complete(args.port, "mini-v2")
    try:
        complete(args.port, "mini-v1")
    except HTTPError as error:
        retired = error.code in (400, 404)
    else:
        retired = False
    base_text = complete(args.port, BASE)
    verdict = {
        "in_flight_finished": "text" in outcome,
        "in_flight_kept_v1_output": outcome.get("text") == reference,
        "v2_matches_base_and_differs_from_v1": second_text == base_text and second_text != reference,
        "v1_retired": retired,
        "v1_differs_from_base": reference != base_text,
        "in_flight_error": outcome.get("error"),
    }
    print(json.dumps(verdict))
    if not all(value for key, value in verdict.items() if key != "in_flight_error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
