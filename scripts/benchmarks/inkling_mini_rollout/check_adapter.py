"""Check one Mini adapter against the same server's base before load and after unload."""

import argparse
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "thinkingmachines/Inkling-2-Mini"
NAME = "mini-smoke-adapter"
PROMPTS = (
    "Extract the invoice ID as JSON: Invoice ID: INV-123. Customer: A.",
    "Extract the total as JSON. Total due (cents): 1299.",
    "What is 17 plus 28? Answer briefly.",
)


def request(port, path, data=None):
    url = f"http://127.0.0.1:{port}{path}"
    payload = None if data is None else json.dumps(data).encode()
    with urlopen(Request(url, data=payload, headers={"Content-Type": "application/json"}), timeout=30) as response:
        raw = response.read()
        return json.loads(raw) if raw.startswith((b"{", b"[")) else raw.decode()


def scores(port, model):
    return [
        request(port, "/v1/completions", {
            "model": model, "prompt": prompt, "temperature": 0, "max_tokens": 1,
            "logprobs": 5, "seed": 0,
        })["choices"][0]["logprobs"]["top_logprobs"][0]
        for prompt in PROMPTS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("--port", type=int, default=8123)
    args = parser.parse_args()
    deadline = time.monotonic() + 480
    while True:
        try:
            request(args.port, "/health")
            break
        except (URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise TimeoutError("Mini server did not become ready") from None
            time.sleep(3)
    before = scores(args.port, BASE)
    request(args.port, "/v1/load_lora_adapter", {"lora_name": NAME, "lora_path": args.adapter})
    adapted = scores(args.port, NAME)
    request(args.port, "/v1/unload_lora_adapter", {"lora_name": NAME})
    after = scores(args.port, BASE)
    changed = any(a.keys() != b.keys() or any(abs(a[k] - b[k]) > 1e-3 for k in a) for a, b in zip(before, adapted, strict=True))
    stable = all(a.keys() == b.keys() and all(math.isclose(a[k], b[k], abs_tol=1e-5) for k in a) for a, b in zip(before, after, strict=True))
    try:
        scores(args.port, NAME)
    except HTTPError as error:
        retired = error.code in (400, 404)
    else:
        retired = False
    print(json.dumps({"adapter_changed_logprobs": changed, "base_stable_after_unload": stable, "retired": retired}))
    if not (changed and stable and retired):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
