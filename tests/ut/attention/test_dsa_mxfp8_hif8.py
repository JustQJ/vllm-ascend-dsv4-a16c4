# SPDX-License-Identifier: Apache-2.0
"""Independent configuration switches and packed HiF8 numerical cases."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tests.ut.attention.test_dsa_bf16_sim import SWITCHES, make_impl
from vllm_ascend.attention import dsa_v1
from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import kv_quant_sparse_attn_sharedkv_pytorch

QUANT_SWITCHES = (
    "enable_qkv_pseudo_quant",
    "enable_qkv_pseudo_quant_c128",
    "enable_q_pseudo_quant",
    "enable_q_pseudo_quant_c128",
    "enable_q_pseudo_quant_swa",
)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("missing", [None, *SWITCHES, *QUANT_SWITCHES])
def test_independent_flags(monkeypatch, bf16, missing):
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", str(int(bf16)))
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE", "0")
    flags = dict.fromkeys((*SWITCHES, *QUANT_SWITCHES), True)
    if missing:
        flags[missing] = False
    config = SimpleNamespace(multistream_dsv4_dsa_overlap=False, **flags)
    if bf16 and missing in SWITCHES:
        with pytest.raises(ValueError, match="requires all-Triton"):
            make_impl(config)
    else:
        impl = make_impl(config)
        assert not hasattr(impl, "mxfp8_hif8")
        assert not hasattr(impl, "kv_hif8")
        for name, enabled in flags.items():
            assert getattr(impl, name) == enabled
        assert impl.kv_cache_bf16_sim == bf16


@pytest.mark.parametrize("channel", [0, 448])
@pytest.mark.parametrize("quantize_p", [False, True])
@pytest.mark.parametrize("quantize_kv", [False, True])
def test_swa_kv_hif8_is_independent_of_p(channel, quantize_p, quantize_kv):
    cache = torch.zeros(1, 128, 1, 640, dtype=torch.uint8)
    cache[..., 576:583] = 127  # E8M0 scale=1
    if channel == 0:
        cache[0, 0, 0, 128] = torch.tensor(0.9375).to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        cache[0, 0, 0, :128].view(torch.bfloat16)[0] = 0.9375
    # HiF8(8): 0.9375/8 rounds from 0.1171875 to 0.125; the sink
    # halves the resulting value 1.0. Check both segments and P independence.
    cache_before = cache.clone()
    q = torch.zeros(1, 1, 512, dtype=torch.bfloat16)
    actual, _ = kv_quant_sparse_attn_sharedkv_pytorch(
        q,
        ori_kv=cache.view(torch.float8_e4m3fn),
        ori_block_table=torch.tensor([[0]]),
        seqused_kv=torch.tensor([1]),
        cu_seqlens_q=torch.tensor([0, 1]),
        sinks=torch.zeros(1),
        softmax_scale=1,
        cmp_ratio=1,
        layout_q="TND",
        enable_hif8=quantize_p,
        kv_hif8=quantize_kv,
    )
    assert actual[0, 0, channel] == (1.0 if quantize_kv else 0.9375) / 2
    assert torch.equal(cache, cache_before)


def test_swa_rope_rounding_without_p():
    cache = torch.zeros(1, 128, 1, 640, dtype=torch.uint8)
    cache[..., 576:583] = 127
    cache[0, 0, 0, :128].view(torch.bfloat16)[0] = 1.6875
    q = torch.zeros(1, 1, 512, dtype=torch.bfloat16)
    actual, _ = kv_quant_sparse_attn_sharedkv_pytorch(
        q,
        ori_kv=cache,
        ori_block_table=torch.tensor([[0]]),
        seqused_kv=torch.tensor([1]),
        cu_seqlens_q=torch.tensor([0, 1]),
        sinks=torch.zeros(1),
        softmax_scale=1,
        cmp_ratio=1,
        layout_q="TND",
        enable_hif8=False,
        kv_hif8=True,
    )
    assert actual[0, 0, 448] == 1.75 / 2


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("quantize_kv", [False, True])
@pytest.mark.parametrize("quantize_p", [False, True])
def test_dispatch_forwards_kv_flag_and_flattens_indices(monkeypatch, prefill, quantize_kv, quantize_p):
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_P_HIF8", str(int(quantize_p)))
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_HIF8_SCALE", "0.5")
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE", "4.0")
    monkeypatch.setenv("VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE", "2.0")
    entry = dsa_v1._dsa_triton_prefill if prefill else dsa_v1._dsa_triton_decode
    target = "kv_quant_sparse_attn_triton_prefill" if prefill else "kv_quant_sparse_attn_triton_decode"
    kwargs = dict(
        q=torch.zeros(2, 1, 512, dtype=torch.bfloat16),
        ori_kv=None,
        ori_block_table=None,
        seqused_kv=torch.tensor([256]),
        sinks=torch.zeros(1),
        softmax_scale=1.0,
        compress_ratio=4,
        cmp_sparse_indices=torch.zeros(2, 1, 3, dtype=torch.int32),
        kv_hif8=quantize_kv,
    )
    if prefill:
        kwargs["cu_seqlens_q"] = torch.tensor([0, 2])
    with patch(f"vllm_ascend.attention.kv_quant_sparse_attn_triton_optimize.{target}") as kernel:
        entry(**kwargs)
        passed = kernel.call_args.kwargs
    assert passed["kv_hif8"] == quantize_kv
    assert passed["enable_hif8"] == quantize_p
    assert passed["hif8_scale"] == 0.5
    assert passed["swa_kv_hif8_scale"] == 4.0
    assert passed["cmp_kv_hif8_scale"] == 2.0
    assert passed["split_kv"] == 1
    assert passed["cmp_sparse_indices"].shape == (2, 3)
    if not prefill:
        assert passed["tokens_per_seq"] == 2
        assert passed["cmp_sparse_indices"].shape == (2, 3)


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("quantize_q", [False, True])
@pytest.mark.parametrize("quantize_kv", [False, True])
@pytest.mark.parametrize("triton_route", [False, True])
def test_swa_forward_flags_are_independent(monkeypatch, prefill, quantize_q, quantize_kv, triton_route):
    """Run model dispatch, including real Q rounding, for the user's Q ablation."""
    monkeypatch.setenv("VLLM_ASCEND_KV_CACHE_BF16_SIM", "0")
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE", "0")
    flags = dict.fromkeys((*SWITCHES, *QUANT_SWITCHES), True)
    path = "prefill" if prefill else "decode"
    flags[f"enable_dsa_triton_{path}"] = triton_route
    flags["enable_q_pseudo_quant_swa"] = quantize_q
    flags["enable_qkv_pseudo_quant"] = quantize_kv
    impl = make_impl(SimpleNamespace(multistream_dsv4_dsa_overlap=False, **flags))
    impl.multistream_dsv4_dsa_overlap = True
    impl.vllm_config.model_config.max_model_len = 128
    q = torch.full((1, 2, 512), 0.9375, dtype=torch.bfloat16)
    impl._mla_prolog_multistream = Mock(return_value=(q, None, None))
    cache = torch.zeros(1, 128, 1, 640, dtype=torch.uint8)
    meta = SimpleNamespace(
        cos={"layer": None},
        sin={"layer": None},
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([1]),
        slot_mapping=torch.tensor([0]),
        block_table=torch.tensor([[0]]),
        block_size=128,
        sas_metadata=None,
    )
    attn_meta = SimpleNamespace(prefill=meta, decode=meta)
    ascend_op = Mock(return_value=(q,))
    with (
        patch.object(
            dsa_v1.DeviceOperator, "unpack_dsa_forward_kv_cache", return_value=(None, cache, None, None, None, None)
        ),
        patch.object(dsa_v1.DeviceOperator, "get_dsa_sparse_attn_op", return_value=ascend_op),
        patch.object(dsa_v1.DeviceOperator, "get_dsa_sparse_attn_base_kwargs", return_value={}),
        patch.object(dsa_v1.DeviceOperator, "add_dsa_sparse_attn_extra_kwargs"),
        patch.object(dsa_v1, f"_dsa_triton_{path}", return_value=q) as triton_op,
    ):
        getattr(impl, f"_forward_{path}")("layer", q.flatten(1), (), [attn_meta])
    assert triton_op.call_count == int(triton_route)
    assert ascend_op.call_count == int(not triton_route)
    call = triton_op.call_args if triton_route else ascend_op.call_args
    passed_q = call.kwargs["q"] if "q" in call.kwargs else call.args[0]
    torch.testing.assert_close(passed_q, torch.full_like(q, 1.0 if quantize_q else 0.9375), atol=0, rtol=0)
    assert call.kwargs["ori_kv"] is cache
    if triton_route:
        assert call.kwargs["kv_hif8"] == quantize_kv


@pytest.mark.parametrize("prefill", [False, True])
def test_bf16_cache_keeps_original_backend(prefill):
    """Removing BF16 from the optimized operator must not break the original mode."""
    target = "kv_quant_sparse_attn_triton_prefill" if prefill else "kv_quant_sparse_attn_triton_decode"
    entry = dsa_v1._dsa_triton_prefill if prefill else dsa_v1._dsa_triton_decode
    kwargs = dict(
        q=torch.zeros(2, 1, 512, dtype=torch.bfloat16),
        ori_kv=torch.zeros(1, 128, 1, 512, dtype=torch.bfloat16),
        ori_block_table=torch.zeros(1, 1, dtype=torch.int32),
        seqused_kv=torch.tensor([128]),
        sinks=torch.zeros(1),
        softmax_scale=1.0,
        compress_ratio=4,
        cmp_sparse_indices=torch.zeros(2, 1, 3, dtype=torch.int32),
    )
    if prefill:
        kwargs["cu_seqlens_q"] = torch.tensor([0, 2])
    with (
        patch(f"vllm_ascend.attention.kv_quant_sparse_attn_triton.{target}") as legacy,
        patch(f"vllm_ascend.attention.kv_quant_sparse_attn_triton_optimize.{target}") as packed,
    ):
        entry(**kwargs)
    legacy.assert_called_once()
    packed.assert_not_called()
    assert legacy.call_args.kwargs["cmp_sparse_indices"].shape == (2, 3)
    assert "enable_hif8" not in legacy.call_args.kwargs


@pytest.mark.parametrize("tokens,accepted", [(65536, True), (65537, False)])
def test_int32_q_address_limit_without_large_allocation(tokens, accepted):
    from vllm_ascend.attention import kv_quant_sparse_attn_triton_optimize as opt

    # Meta Q has the real shape without allocating a 4 GiB input on a test device.
    q = torch.empty(tokens, 64, 512, dtype=torch.bfloat16, device="meta")
    driver = SimpleNamespace(
        active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=Mock(return_value={"num_aicore": 28})))
    )
    kernel = MagicMock()
    with patch.object(opt, "driver", driver), patch.object(opt, "_dsa_decode_kernel", kernel):
        kwargs = dict(
            q=q,
            out=q,
            ori_kv=torch.zeros(1, 128, 1, 640, dtype=torch.uint8),
            ori_block_table=torch.zeros(16, 32, dtype=torch.int32),
            seqused_kv=torch.full((16,), 4096, dtype=torch.int32),
            cu_seqlens_q=torch.arange(17, dtype=torch.int32) * 4096,
            sinks=torch.zeros(64),
            softmax_scale=512**-0.5,
        )
        if accepted:
            assert opt.kv_quant_sparse_attn_triton_decode(**kwargs) is q
            kernel.__getitem__.return_value.assert_called_once()
        else:
            with pytest.raises(ValueError, match="int32 addressing"):
                opt.kv_quant_sparse_attn_triton_decode(**kwargs)
            kernel.__getitem__.assert_not_called()
