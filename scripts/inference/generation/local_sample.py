#!/usr/bin/env python
"""Sample from a model or PEFT adapter loaded in this process, and grade against the prompts' answers.

    python scripts/inference/generation/local_sample.py --model thinkingmachines/Inkling-2-Mini \\
        --prompts data/chains/eval.jsonl --output out/eval.jsonl --temperature 0 --budgets 256 512 1024 2048 4096

For families no rollout server takes (Inkling-2-Mini). ``--loop_num_passes`` overrides a looped model's pass count.
With answers present, ``<output>.summary.json`` holds accuracy per token budget and the token counts."""

import argparse

from halo.entrypoints.local_generation import add_local_sampling_args, run_local_sampling
from halo.log import configure_cli_logging


def main() -> None:
    configure_cli_logging()
    parser = add_local_sampling_args(argparse.ArgumentParser(description=__doc__))
    run_local_sampling(parser.parse_args())


if __name__ == "__main__":
    main()
