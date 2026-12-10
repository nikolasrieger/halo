"""Map Halo attention adapter names on the pinned CUDA Inkling Mini model."""

import argparse
import hashlib
from pathlib import Path

# The loop implementation at vLLM 8d4732c9a189645536ebb22b08f17b3937a4e0da.
LOOP_SOURCE_SHA256 = "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6"
LOOP_FILE = Path("models/inkling2/nvidia/loop.py")
MAPPER = '''    # Halo PEFT attention adapter names.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.llm.": "model.",
        },
        orig_to_new_substr={
            ".self_attn.q_proj.linear.": ".attn.wq_du.",
            ".self_attn.k_proj.linear.": ".attn.wk_dv.",
            ".self_attn.v_proj.linear.": ".attn.wv_dv.",
            ".self_attn.relative_position_bias.linear.": ".attn.wr_du.",
            ".self_attn.o_proj.linear.": ".attn.wo_ud.",
        },
    )
'''


def patch_mini_attention(package: Path) -> None:
    """Add the Mini mapper, raising on any source revision outside the pin."""
    path = package / LOOP_FILE
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != LOOP_SOURCE_SHA256:
        raise ValueError("Expected the pinned, unmodified vLLM Inkling Mini loop source")
    text = source.decode()
    import_marker = "from vllm.logger import init_logger"
    if text.count(import_marker) != 1:
        raise ValueError("Mini LoRA patch anchors do not match the pinned vLLM source")
    text = text.replace(
        import_marker,
        "from vllm.model_executor.models.utils import WeightsMapper\n" + import_marker,
    )
    path.write_text(text.rstrip() + "\n\n" + MAPPER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_package", type=Path)
    patch_mini_attention(parser.parse_args().vllm_package)


if __name__ == "__main__":
    main()
