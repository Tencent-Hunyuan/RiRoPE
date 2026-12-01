"""OLMES must not retain an unused full KV cache across generate() calls."""

import weakref
from types import SimpleNamespace

import pytest
import torch
import transformers


@pytest.mark.parametrize("batch_size", [1, 2])
def test_unused_generation_cache_is_released_before_next_batch(batch_size):
    from oe_eval.components.requests import GenerateUntilRequest
    from oe_eval.models.eleuther_huggingface import HFLM_Verbose
    from transformers.generation.utils import GenerateDecoderOnlyOutput

    class CacheProbe:
        pass

    refs = []
    calls = []
    hook = []

    def generate(context, **kwargs):
        assert not any(ref() is not None for ref in refs), "previous KV cache is still alive"
        cache = CacheProbe()
        refs.append(weakref.ref(cache))
        calls.append(kwargs)
        scores = torch.arange(8, dtype=torch.float32).repeat(context.shape[0], 1)
        sequence = torch.tensor([[2, 3]]).repeat(context.shape[0], 1)
        return GenerateDecoderOnlyOutput(
            sequences=torch.cat([context, sequence], dim=1),
            scores=(scores, scores + 1), past_key_values=cache,
        )

    h = SimpleNamespace(
        batch_size=batch_size, rank=0, device="cpu", max_length=64, max_gen_toks=2,
        truncation=False, AUTO_MODEL_CLASS=transformers.AutoModelForCausalLM,
        eot_token_id=7, tokenizer=SimpleNamespace(pad_token_id=0),
        cache_hook=SimpleNamespace(add_partial=lambda *args: hook.append(args)),
        tok_encode=lambda text: [1] * len(text),
        tok_decode=lambda toks, **kw: "<eos>" if toks == 7 else "answer\n\ncontinuation",
        tok_batch_encode=lambda texts, **kw: (
            torch.ones((len(texts), 3), dtype=torch.long),
            torch.ones((len(texts), 3), dtype=torch.long),
        ),
        _model_generate=generate,
    )
    requests = [GenerateUntilRequest(
        context="prompt" + str(i), stop_sequences=["\n\n"],
        generation_kwargs={"max_gen_toks": 2, "do_sample": False},
    ) for i in range(5)]
    results = HFLM_Verbose.generate_until_verbose(h, requests, disable_tqdm=True)

    expected_sum = torch.log_softmax(torch.arange(8, dtype=torch.float32), dim=-1)[[2, 3]].sum().item()
    assert len(results) == 5
    assert len(refs) == (5 + batch_size - 1) // batch_size
    assert all(ref() is None for ref in refs)
    assert results == [{"continuation": "answer", "continuation_raw": "answer\n\ncontinuation",
                        "sum_logits": expected_sum, "num_tokens": 2}] * 5
    assert all(call["output_scores"] and call["return_dict_in_generate"] for call in calls)
    assert all(call["max_length"] == 5 and call["do_sample"] is False for call in calls)
    assert len(hook) == 5
    assert all(request.stop_sequences == ["\n\n"] for request in requests)
