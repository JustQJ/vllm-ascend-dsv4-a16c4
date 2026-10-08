# SPDX-License-Identifier: Apache-2.0
"""Configuration, cache allocation and independent numerical simulation checks."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import dsa_v1
from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import (
    kv_quant_sparse_attn_sharedkv_pytorch,
)
from vllm_ascend.models.deepseek_v4 import AscendDeepseekV4SWACache
from vllm_ascend.models.layer.attention.layer import DSAAttention

SWITCHES = (
    "enable_dsa_triton_decode",
    "enable_dsa_triton_prefill",
    "enable_dsa_triton_decode_c128",
    "enable_dsa_triton_prefill_c128",
)


def make_impl(config):
    layers = {
        k: None
        for k in ("wq_a", "wq_b", "wkv", "q_norm", "q_norm_without_weight", "kv_norm", "wo_a", "wo_b", "attn_sink")
    }
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))
    with (
        patch.object(dsa_v1, "CVLinearWrapper", side_effect=lambda x: x),
        patch.object(dsa_v1, "get_ascend_config", return_value=config),
        patch.object(dsa_v1, "get_current_vllm_config", return_value=cfg),
    ):
        return dsa_v1.AscendDSAImpl(
            n_heads=2,
            scale=512**-0.5,
            n_local_heads=2,
            q_lora_rank=4,
            o_lora_rank=4,
            head_dim=512,
            rope_head_dim=64,
            nope_head_dim=448,
            n_groups=1,
            n_local_groups=1,
            window_size=128,
            compress_ratio=1,
            eps=1e-6,
            **layers,
        )


@pytest.mark.parametrize("missing", SWITCHES)
def test_bf16_requires_all_triton_paths(monkeypatch, missing):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", "1")
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE", "0")
    config = SimpleNamespace(multistream_dsv4_dsa_overlap=False, **{key: key != missing for key in SWITCHES})
    with pytest.raises(ValueError, match="requires all-Triton"):
        make_impl(config)


def test_bf16_rejects_legacy_packed_kernel(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", "1")
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE", "1")
    config = SimpleNamespace(multistream_dsv4_dsa_overlap=False, **dict.fromkeys(SWITCHES, True))
    with pytest.raises(ValueError, match="incompatible"):
        make_impl(config)


@pytest.mark.parametrize("bf16", [False, True])
def test_q_swa_switch_is_orthogonal(monkeypatch, bf16):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", str(int(bf16)))
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE", "0")
    config = SimpleNamespace(
        multistream_dsv4_dsa_overlap=False, enable_q_pseudo_quant_swa=True, **dict.fromkeys(SWITCHES, bf16)
    )
    impl = make_impl(config)
    assert impl.enable_q_pseudo_quant_swa
    assert impl.kv_cache_bf16_sim == bf16


def test_bf16_specs_override_a5_fp8_dtype(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", "1")
    # The indexer can mutate the shared config to FP8 before either KV spec.
    cache_config = SimpleNamespace(cache_dtype="float8_e4m3fn", block_size=128)
    cfg = SimpleNamespace(cache_config=cache_config, model_config=SimpleNamespace(dtype=torch.bfloat16))
    swa = SimpleNamespace(
        dtype=torch.float8_e4m3fn, head_dim=512, block_size=128, window_size=128, cache_config=cache_config
    )
    cmp = SimpleNamespace(compress_ratio=4, kv_cache_dtype="auto", head_size=512)
    for spec in (AscendDeepseekV4SWACache.get_kv_cache_spec(swa, cfg), DSAAttention.get_kv_cache_spec(cmp, cfg)):
        assert spec.dtype == torch.bfloat16
        assert spec.head_size == 512
        assert spec.page_size_bytes == 128 * 512 * 2
        assert spec.cache_dtype_str == "bfloat16"


def test_bf16_reference_sink_and_causal_window():
    q = torch.zeros(1, 1, 512, dtype=torch.bfloat16)
    kv = torch.zeros(1, 128, 1, 512, dtype=torch.bfloat16)
    kv[0, 0] = 1
    kv[0, 1] = 3
    kv[0, 2] = 99  # excluded by seqused_kv
    out, _ = kv_quant_sparse_attn_sharedkv_pytorch(
        q,
        ori_kv=kv,
        ori_block_table=torch.tensor([[0]]),
        seqused_kv=torch.tensor([2]),
        cu_seqlens_q=torch.tensor([0, 1]),
        sinks=torch.zeros(1),
        softmax_scale=1,
        cmp_ratio=1,
        layout_q="TND",
        bf16_cache=True,
    )
    # Two equally weighted values + a zero-valued learnable sink.
    assert torch.equal(out, torch.full_like(out, 4 / 3))


def test_bf16_reference_rejects_packed_cache():
    with pytest.raises(ValueError, match="bfloat16 caches"):
        kv_quant_sparse_attn_sharedkv_pytorch(
            torch.zeros(1, 1, 512), ori_kv=torch.zeros(1, 128, 1, 640, dtype=torch.uint8), cmp_ratio=1, bf16_cache=True
        )


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("channel", [0, 448])
@pytest.mark.parametrize("query_value", [0.0, 1.0])
def test_compressed_compute_hif8_even_when_p_quant_disabled(ratio, channel, query_value):
    q = torch.zeros(1, 1, 512, dtype=torch.bfloat16)
    q[0, 0, channel] = query_value
    ori = torch.zeros(1, 128, 1, 512, dtype=torch.bfloat16)
    cmp = torch.zeros_like(ori)
    # FP4 value 1.5 * E4M3 scale 1.125 = 1.6875; HiF8(1) rounds it to 1.75.
    cmp[0, 0, 0, channel] = 1.6875
    out, _ = kv_quant_sparse_attn_sharedkv_pytorch(
        q,
        ori_kv=ori,
        ori_block_table=torch.tensor([[0]]),
        seqused_kv=torch.tensor([ratio]),
        cu_seqlens_q=torch.tensor([0, 1]),
        sinks=torch.zeros(1),
        softmax_scale=1,
        cmp_ratio=ratio,
        cmp_kv=cmp,
        cmp_block_table=torch.tensor([[0]]),
        cmp_sparse_indices=torch.tensor([[[0]]]) if ratio == 4 else None,
        layout_q="TND",
        bf16_cache=True,
        enable_hif8=False,
    )
    # All SWA scores and sink are zero. Nonzero Q checks K rounding as well as V.
    weight = torch.exp(torch.tensor(query_value * 1.75))
    expected = (1.75 * weight / (ratio + 1 + weight)).bfloat16()
    assert out[0, 0, channel] == expected
    assert cmp[0, 0, 0, channel] == 1.6875  # conversion must not mutate cache
