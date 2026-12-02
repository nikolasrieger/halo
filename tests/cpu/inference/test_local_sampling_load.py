#!/usr/bin/env python
"""``load_sampling_model`` and the sampler on a real tiny Inkling-2-Mini: the pass-count override reaches the loaded
model and changes its logits, a tokenizer without a pad token is given one, and the sampler generates through the
looped forward with left-padded batches."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.entrypoints.local_generation import load_sampling_model
from halo.inference.local_sampling import sample_chat_completions
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages, tiny_inkling2_loop_config

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .?"
STOP = "<|stop|>"
PASSES = tiny_inkling2_loop_config().text_config.loop_num_passes


@pytest.fixture(scope="module")
def tiny_mini(tmp_path_factory):
    apply_inkling2_patches()
    path = tmp_path_factory.mktemp("tiny-mini")
    torch.manual_seed(0)
    model = Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)
    excite_messages(model)
    model.save_pretrained(path)
    vocab = {"<unk>": 0, STOP: 1, **{c: i + 2 for i, c in enumerate(CHARS)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token=STOP)
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    tokenizer.save_pretrained(path)
    return str(path)


def _logits(model, tokenizer, text):
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


def test_pass_override_reaches_the_loaded_model_and_changes_its_output(tiny_mini):
    full, tokenizer = load_sampling_model(tiny_mini, None, "<unk>")
    fewer, _ = load_sampling_model(tiny_mini, 1, "<unk>")
    assert full.config.text_config.loop_num_passes == PASSES
    assert fewer.config.text_config.loop_num_passes == 1
    assert not torch.allclose(_logits(full, tokenizer, "ab12"), _logits(fewer, tokenizer, "ab12"), atol=1e-3)


def test_a_missing_pad_token_is_set_or_refused(tiny_mini):
    _, tokenizer = load_sampling_model(tiny_mini, None, "<unk>")
    assert tokenizer.pad_token == "<unk>"
    with pytest.raises(ValueError, match="--pad_token"):
        load_sampling_model(tiny_mini, None, None)


def test_an_adapter_directory_loads_onto_its_base_at_the_overridden_pass_count(tiny_mini, tmp_path):
    base, tokenizer = load_sampling_model(tiny_mini, None, "<unk>")
    peft_model = get_peft_model(base, LoraConfig(r=4, target_modules=r".*self_attn\.(q_proj|o_proj)\.linear"))
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.5)
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(adapter_dir)
    adapted, adapted_tokenizer = load_sampling_model(str(adapter_dir), 1, "<unk>")
    assert adapted.config.text_config.loop_num_passes == 1
    assert adapted_tokenizer.pad_token == "<unk>"
    plain, _ = load_sampling_model(tiny_mini, 1, "<unk>")
    assert not torch.allclose(_logits(adapted, tokenizer, "ab12"), _logits(plain, tokenizer, "ab12"), atol=1e-3)


def test_sampling_through_the_looped_forward_with_padded_batches(tiny_mini):
    model, tokenizer = load_sampling_model(tiny_mini, 2, "<unk>")
    conversations = [[{"role": "user", "content": text}] for text in ("ab", "cdef.?", "z")]
    out = sample_chat_completions(
        model,
        tokenizer,
        conversations,
        num_samples=2,
        max_new_tokens=6,
        temperature=1.0,
        top_p=1.0,
        batch_size=4,
        stop_token_ids=[tokenizer.convert_tokens_to_ids(STOP)],
        pad_token_id=tokenizer.pad_token_id,
        seed=0,
    )
    assert [len(group) for group in out] == [2, 2, 2]
    assert all(0 < c.num_tokens <= 6 for group in out for c in group)
    assert all(c.finished or c.num_tokens == 6 for group in out for c in group)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
