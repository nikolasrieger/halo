#!/usr/bin/env python
"""On-policy self-distillation in rounds for a family no rollout server can update (Inkling-2-Mini): sample from the
current policy in-process, keep verified completions, run self_distill.py on them, merge, repeat.

    python scripts/inference/generation/onpolicy_rounds.py --base_model thinkingmachines/Inkling-2-Mini \\
        --train_config examples/distillation/inkling2/self-distill-inkling2-mini-concise.yaml \\
        --prompts train.jsonl --traces train-traces.jsonl --output_dir <scratch>/rounds

It starts the sampling, training and merge processes itself, so launch it with plain python."""

import argparse

from halo.entrypoints.onpolicy_rounds import add_onpolicy_rounds_args, run_rounds
from halo.log import configure_cli_logging


def main() -> None:
    configure_cli_logging()
    run_rounds(add_onpolicy_rounds_args(argparse.ArgumentParser(description=__doc__)).parse_args())


if __name__ == "__main__":
    main()
