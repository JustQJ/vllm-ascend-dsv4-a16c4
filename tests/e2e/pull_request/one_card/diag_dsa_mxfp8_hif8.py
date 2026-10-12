# SPDX-License-Identifier: Apache-2.0
"""Actual MXFP8 writer -> BF16 -> HiF8 attention oracle and graph checks.

Run after sourcing CANN and setting the custom vendor op_api/lib in
LD_LIBRARY_PATH; select an idle card with ASCEND_RT_VISIBLE_DEVICES.
"""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401
from diag_triton_vs_ref import make_inputs, run_kernel, to_device
from vllm.triton_utils import tl, triton

from vllm_ascend.attention import kv_quant_sparse_attn_triton as candidate
from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import kv_quant_sparse_attn_sharedkv_pytorch
from vllm_ascend.attention.pseudo_quant import (
    pseudo_quantize_fp4_per_block,
    pseudo_quantize_hif8_per_tensor_fixed_scale,
)


@triton.jit
def hif8_probe(X, Y, SIZE: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + index, index < SIZE, 0)
    rounded = candidate._hif8_quant(value, SCALE, True)
    tl.store(Y + index, rounded, index < SIZE)


def write_cache(shape, compressed, seed):
    torch.manual_seed(seed)
    rows = shape[0] * shape[1]
    x = torch.randn(rows + 1, 512).bfloat16().npu()
    if compressed:
        x = pseudo_quantize_fp4_per_block(x, block_size=16, scale_dtype=torch.float8_e4m3fn, fp4_max=7.0)
    # Reversed physical slots; one padded row must not write anything.
    slots = torch.cat((torch.arange(rows - 1, -1, -1), torch.tensor([-1]))).long().npu()
    cache = torch.zeros(shape, dtype=torch.uint8).npu().view(torch.float8_e4m3fn)
    torch.ops._C_ascend.kv_compress_epilog(cache.view(-1, 1, 640), x, slots, 64, 2, True, 1)
    cpu = cache.view(torch.uint8).cpu()
    torch.testing.assert_close(
        cpu.reshape(rows, 640)[:, :128].contiguous().view(torch.bfloat16),
        x.cpu()[:rows, 448:].flip(0),
        atol=0,
        rtol=0,
    )
    assert torch.count_nonzero(cpu[..., 583:]) == 0
    return cpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-graph", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    os.environ["VLLM_ASCEND_KV_CACHE_BF16_SIM"] = "0"
    results = []

    def record(row):
        results.append(row)
        args.output.write_text(json.dumps(results, indent=2))
        print(json.dumps(row), flush=True)

    values = torch.tensor([0.0, 2**-24, 2**-23, 2**-22, 2**-16, 1.0625, 1.6875, 32768, 65536])
    values = torch.cat((values, -values, torch.linspace(-8, 8, 4097)))
    for scale in (1.0, 8.0):
        device_values = values.npu()
        output = torch.empty_like(device_values)
        hif8_probe[(triton.cdiv(values.numel(), 256),)](device_values, output, values.numel(), scale, 256)
        expected = pseudo_quantize_hif8_per_tensor_fixed_scale(values, scale=scale)
        torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
        record(dict(hif8_boundary="passed", scale=scale, elements=values.numel()))

    ori = write_cache((6, 128, 1, 640), False, 713)
    cmp = write_cache((2, 128, 1, 640), True, 719)
    record(dict(writer="passed", reversed_slots=True, padded_slot=True))
    for scale in (1.0, 8.0):
        os.environ["VLLM_ASCEND_DSA_TRITON_HIF8_SCALE"] = str(scale)
        for enabled, quantize_kv, quantize_q in product((False, True), repeat=3):
            os.environ["VLLM_ASCEND_DSA_TRITON_P_HIF8"] = str(int(enabled))
            for ratio in (1, 4, 128):
                for mode in ("decode", "mtp", "prefill", "empty_cmp"):
                    cpu, cu = make_inputs(ratio, mode, False)
                    if mode == "empty_cmp":
                        cpu["seqused_kv"].fill_(3)
                    cpu["ori_kv"] = ori
                    if quantize_q:
                        cpu["q"] = pseudo_quantize_hif8_per_tensor_fixed_scale(cpu["q"], scale=8.0)
                    if ratio > 1:
                        cpu["cmp_kv"] = cmp
                    cpu["kv_hif8"] = quantize_kv
                    ref_args = {k: v for k, v in cpu.items() if k not in ("tokens_per_seq", "max_cmp_tokens")}
                    ref_args.update(cu_seqlens_q=cu, layout_q="TND", enable_hif8=enabled, hif8_scale=scale)
                    expected = kv_quant_sparse_attn_sharedkv_pytorch(**ref_args)[0]
                    gpu = to_device(cpu)
                    actual = run_kernel(candidate, gpu, mode).cpu()
                    error = (actual.float() - expected.float()).abs()
                    assert torch.isfinite(actual).all()
                    assert error.mean() < 1e-3
                    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
                    record(
                        dict(
                            ratio=ratio,
                            mode=mode,
                            p=enabled,
                            kv=quantize_kv,
                            q=quantize_q,
                            scale=scale,
                            mean_error=error.mean().item(),
                            max_error=error.max().item(),
                        )
                    )
                    if not args.skip_graph and mode == "mtp" and enabled and quantize_q and scale == 1:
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
                        # Modify values with the real writer between replays.
                        x = torch.ones(1, 512, dtype=torch.bfloat16, device="npu")
                        slots = torch.tensor([127], dtype=torch.int64, device="npu")
                        torch.ops._C_ascend.kv_compress_epilog(
                            gpu["ori_kv"].view(torch.float8_e4m3fn).view(-1, 1, 640), x, slots, 64, 2, True, 1
                        )
                        changed = run_kernel(candidate, gpu, mode)
                        graph.replay()
                        torch.testing.assert_close(captured, changed, atol=0, rtol=0)
                        record(
                            dict(graph="passed", ratio=ratio, kv=quantize_kv, dynamic_lengths=True, cache_update=True)
                        )
    print(f"PASS: {len(results)} checks", flush=True)


if __name__ == "__main__":
    main()
