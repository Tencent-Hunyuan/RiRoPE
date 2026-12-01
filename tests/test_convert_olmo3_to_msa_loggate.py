"""CPU unit tests for the MSA LogGate checkpoint conversion formulas."""

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).parents[1] / "scripts" / "convert_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("convert_olmo3_to_msa_loggate", SCRIPT)
CONVERTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CONVERTER)


def test_grouped_q_mean_uses_contiguous_groups_and_fp32_accumulation():
    # Four Q heads, two rows per head.  Each output head must average two adjacent
    # source heads, mirroring g8's contiguous head assignment at a smaller scale.
    source = torch.arange(8 * 3, dtype=torch.bfloat16).reshape(8, 3)
    actual = CONVERTER.grouped_q_mean(
        source,
        num_attention_heads=4,
        num_index_heads=2,
        head_dim=2,
        target_dtype=torch.bfloat16,
    )
    expected = source.float().reshape(2, 2, 2, 3).mean(dim=1).reshape(4, 3)
    assert torch.equal(actual, expected.to(torch.bfloat16))


def test_shared_k_mean_averages_all_kv_heads():
    source = torch.arange(8 * 3, dtype=torch.bfloat16).reshape(8, 3)
    actual = CONVERTER.shared_k_mean(
        source,
        num_key_value_heads=4,
        head_dim=2,
        target_dtype=torch.bfloat16,
    )
    expected = source.float().reshape(4, 2, 3).mean(dim=0)
    assert torch.equal(actual, expected.to(torch.bfloat16))


def test_derive_norm_is_identity_ones():
    key = "model.layers.3.self_attn.indexer.q_norm.weight"
    actual, metadata, src_key = CONVERTER.derive_indexer_tensor(
        key,
        torch.empty(128, dtype=torch.bfloat16),
        {},
        {},
    )
    assert torch.equal(actual, torch.ones_like(actual))
    assert metadata["method"] == "rmsnorm_identity_ones"
    assert src_key == ""


def test_g8_config_geometry():
    geometry = CONVERTER.validate_target_config(
        {
            "model_type": "olmo3_msa_loggate",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "head_dim": 128,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "replace_full_attention_with_msa": True,
        }
    )
    assert geometry["index_group_size"] == 8


def test_rejects_index_dim_that_cannot_be_inherited_headwise():
    with pytest.raises(ValueError, match="index_head_dim"):
        CONVERTER.validate_target_config(
            {
                "model_type": "olmo3_msa_loggate",
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "head_dim": 128,
                "index_n_heads": 4,
                "index_head_dim": 64,
            }
        )
