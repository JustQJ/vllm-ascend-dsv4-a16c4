"""C4A8 BF16 oracle, packed bit-regression, flat scatter and ACL graph checks.

Run directly on A5: ASCEND_RT_VISIBLE_DEVICES=0 python <this file>
  --baseline /path/to/baseline_kv_quant_sparse_attn_triton.py --output result.json
Reference tensors remain on CPU to avoid NPU advanced-indexing side effects.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention import kv_quant_sparse_attn_triton as candidate
from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import (
    kv_quant_sparse_attn_sharedkv_pytorch,
    pack_random_kv,
)
from vllm_ascend.attention.pseudo_quant import (
    pseudo_quantize_fp4_per_block,
    pseudo_quantize_hif8_per_tensor_fixed_scale,
)


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("c4a8_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(ratio, mode, bf16, kv_block_size=32, kv_scale_dtype=torch.bfloat16):
    torch.manual_seed(20260930)
    lengths = torch.tensor([129, 263], dtype=torch.int32)
    query_lengths = [3, 5] if mode == "prefill" else [2, 2] if mode == "mtp" else [1, 1]
    cu = torch.tensor([0, query_lengths[0], sum(query_lengths)], dtype=torch.int32)
    q = (torch.randn(sum(query_lengths), 2, 512) * 0.3).bfloat16()
    table = torch.tensor([[5, 1, 3], [4, 0, 2]], dtype=torch.int32)
    if bf16:
        ori = pseudo_quantize_hif8_per_tensor_fixed_scale(torch.randn(6, 128, 1, 512).bfloat16(), scale=8.0)
        cmp = pseudo_quantize_fp4_per_block(
            torch.randn(2, 128, 1, 512).bfloat16(), block_size=kv_block_size, scale_dtype=kv_scale_dtype
        )
    else:
        ori = pack_random_kv(6 * 128, seed=17).view(6, 128, 1, 640)
        cmp = pack_random_kv(2 * 128, seed=23).view(2, 128, 1, 640)
    cmp_table = torch.tensor([[1], [0]], dtype=torch.int32)
    # Include sentinels, non-monotonic selections and a future causal index.
    indices = torch.tensor([0, 3, -1, 2, 65, 1, -1, 5], dtype=torch.int32).repeat(q.shape[0], 1)
    args = dict(
        q=q,
        ori_kv=ori,
        ori_block_table=table,
        seqused_kv=lengths,
        sinks=torch.tensor([0.2, 1.1]),
        softmax_scale=512**-0.5,
        cmp_ratio=ratio,
    )
    if ratio > 1:
        args.update(cmp_kv=cmp, cmp_block_table=cmp_table)
    if ratio == 4:
        args["cmp_sparse_indices"] = indices
    if mode == "prefill":
        args["cu_seqlens_q"] = cu
    else:
        args["tokens_per_seq"] = query_lengths[0]
    args["max_cmp_tokens"] = 3
    return args, cu


def run_kernel(module, args, mode):
    fn = module.kv_quant_sparse_attn_triton_prefill if mode == "prefill" else module.kv_quant_sparse_attn_triton_decode
    return fn(**args)


def to_device(args):
    return {key: value.npu() if isinstance(value, torch.Tensor) else value for key, value in args.items()}


def scatter_test():
    from vllm_ascend.utils import adapt_patch, register_ascend_customop

    adapt_patch(True)
    register_ascend_customop()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    from vllm_ascend.device.device_op import A5DeviceAdaptor

    cache = torch.zeros(3, 128, 1, 512, dtype=torch.bfloat16, device="npu")
    x = torch.arange(4 * 512).reshape(4, 512).bfloat16().npu()
    slots = torch.tensor([0, 129, -1, 382], dtype=torch.int64, device="npu")
    A5DeviceAdaptor.dsa_kv_compress_scatter(cache, x, slots)
    expected = torch.zeros(384, 512, dtype=torch.bfloat16)
    expected[0], expected[129], expected[382] = x.cpu()[0], x.cpu()[1], x.cpu()[3]
    assert torch.equal(cache.cpu().reshape(384, 512), expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--kv-block-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--kv-scale-dtype", choices=("bfloat16", "float8_e4m3fn"), default="bfloat16")
    parser.add_argument("--p-scales", type=float, nargs="+", default=[8.0, 1.0, 0.5])
    parser.add_argument("--skip-scatter", action="store_true")
    args = parser.parse_args()
    results = []
    baseline = load_baseline(args.baseline) if args.baseline else None
    torch.npu.set_device(0)
    # Required first gate: packed mode still executes the same arithmetic.
    if baseline:
        os.environ["VLLM_ASCEND_KV_CACHE_BF16_SIM"] = "0"
        for enabled in ("0", "1"):
            os.environ["VLLM_ASCEND_DSA_TRITON_P_HIF8"] = enabled
            for ratio in (1, 4, 128):
                for mode in ("decode", "mtp", "prefill"):
                    cpu, _ = make_inputs(ratio, mode, False)
                    gpu = to_device(cpu)
                    expected = run_kernel(baseline, gpu, mode).cpu()
                    actual = run_kernel(candidate, gpu, mode).cpu()
                    assert torch.equal(expected, actual), (enabled, ratio, mode, "packed regression")
                    row = dict(mode="packed", ratio=ratio, path=mode, hif8=enabled, bit_equal=True)
                    results.append(row)
                    args.output.write_text(json.dumps(results, indent=2))
                    print(json.dumps(row), flush=True)
    os.environ["VLLM_ASCEND_KV_CACHE_BF16_SIM"] = "1"
    if not args.skip_scatter:
        scatter_test()
        results.append(dict(scatter="passed", padded_slot_minus_one="passed"))
    for scale in args.p_scales:
        os.environ["VLLM_ASCEND_DSA_TRITON_HIF8_SCALE"] = str(scale)
        for enabled in (False, True):
            os.environ["VLLM_ASCEND_DSA_TRITON_P_HIF8"] = str(int(enabled))
            for ratio in (1, 4, 128):
                for mode in ("decode", "mtp", "prefill"):
                    cpu, cu = make_inputs(ratio, mode, True, args.kv_block_size, getattr(torch, args.kv_scale_dtype))
                    ref_args = {k: v for k, v in cpu.items() if k not in ("tokens_per_seq", "max_cmp_tokens")}
                    if ratio == 4:
                        ref_args["cmp_sparse_indices"] = cpu["cmp_sparse_indices"][:, None, :]
                    ref_args.update(
                        cu_seqlens_q=cu, layout_q="TND", bf16_cache=True, enable_hif8=enabled, hif8_scale=scale
                    )
                    expected = kv_quant_sparse_attn_sharedkv_pytorch(**ref_args)[0]
                    gpu = to_device(cpu)
                    actual = run_kernel(candidate, gpu, mode).cpu()
                    err = (actual.float() - expected.float()).abs()
                    assert torch.isfinite(actual).all()
                    assert err.mean() < 1e-3, (ratio, mode, enabled, scale, err.mean().item())
                    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
                    row = dict(
                        mode="bf16",
                        kv_block_size=args.kv_block_size,
                        kv_scale_dtype=args.kv_scale_dtype,
                        ratio=ratio,
                        path=mode,
                        hif8=enabled,
                        scale=scale,
                        mean_error=err.mean().item(),
                        max_error=err.max().item(),
                    )
                    results.append(row)
                    args.output.write_text(json.dumps(results, indent=2))
                    print(json.dumps(row), flush=True)
                    if not args.skip_graph and mode == "mtp" and enabled and scale == 8.0:
                        stream = torch.npu.Stream()
                        stream.wait_stream(torch.npu.current_stream())
                        with torch.npu.stream(stream):
                            for _ in range(3):
                                run_kernel(candidate, gpu, mode)
                        torch.npu.current_stream().wait_stream(stream)
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            captured = run_kernel(candidate, gpu, mode)
                        graph.replay()
                        torch.testing.assert_close(captured.cpu(), actual, atol=0, rtol=0)
                        gpu["seqused_kv"].sub_(1)
                        changed = run_kernel(candidate, gpu, mode)
                        graph.replay()
                        torch.testing.assert_close(captured, changed, atol=0, rtol=0)
                        results.append(dict(graph="passed", ratio=ratio, dynamic_lengths=True))
    args.output.write_text(json.dumps(results, indent=2))
    print(f"PASS: {len(results)} checks", flush=True)


if __name__ == "__main__":
    main()
