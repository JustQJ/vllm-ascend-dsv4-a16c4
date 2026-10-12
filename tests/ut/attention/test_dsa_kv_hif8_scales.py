# SPDX-License-Identifier: Apache-2.0
"""KV scale validation and forwarding independently of P and cache layout."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention import kv_quant_sparse_attn_triton as kernel


@pytest.mark.parametrize("kind,default", [("SWA", 8.0), ("CMP", 1.0)])
def test_kv_scale_default(monkeypatch, kind, default):
    name = f"VLLM_ASCEND_DSA_TRITON_{kind}_KV_HIF8_SCALE"
    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) == default


@pytest.mark.parametrize("kind", ["SWA", "CMP"])
@pytest.mark.parametrize("value", ["0.5", "1", "8.0"])
def test_kv_scale_override(monkeypatch, kind, value):
    name = f"VLLM_ASCEND_DSA_TRITON_{kind}_KV_HIF8_SCALE"
    monkeypatch.setenv(name, value)
    assert getattr(envs, name) == float(value)


@pytest.mark.parametrize("kind", ["SWA", "CMP"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "invalid"])
def test_invalid_kv_scale(monkeypatch, kind, value):
    name = f"VLLM_ASCEND_DSA_TRITON_{kind}_KV_HIF8_SCALE"
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        getattr(envs, name)


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_dispatch_forwards_separate_scales(monkeypatch, prefill, bf16):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", str(int(bf16)))
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE", "0.5")
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE", "2.0")
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_HIF8_SCALE", "4.0")
    args = dict(
        q=torch.zeros(1, 1, 512, dtype=torch.bfloat16),
        ori_kv=torch.zeros(1, 128, 1, 512 if bf16 else 640, dtype=torch.bfloat16 if bf16 else torch.uint8),
        ori_block_table=torch.tensor([[0]], dtype=torch.int32),
        seqused_kv=torch.tensor([1], dtype=torch.int32),
        sinks=torch.zeros(1),
        softmax_scale=1.0,
        cmp_ratio=1,
        kv_hif8=True,
    )
    if prefill:
        args["cu_seqlens_q"] = torch.tensor([0, 1], dtype=torch.int32)
    backend = MagicMock()
    with patch.object(kernel, "_dsa_decode_kernel", backend):
        entry = kernel.kv_quant_sparse_attn_triton_prefill if prefill else kernel.kv_quant_sparse_attn_triton_decode
        entry(**args)
    passed = backend.__getitem__.return_value.call_args.kwargs
    assert passed["SWA_KV_HIF8_SCALE"] == 0.5
    assert passed["CMP_KV_HIF8_SCALE"] == 2.0
    assert passed["HIF8_SCALE"] == 4.0
    assert passed["BF16_CACHE"] == bf16
