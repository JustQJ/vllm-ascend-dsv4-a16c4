# SPDX-License-Identifier: Apache-2.0
"""Independent KV scale oracle, default bitwise regression and ACL graph checks."""

import argparse
import json
import os
from pathlib import Path

import torch
from diag_dsa_mxfp8_hif8 import write_cache
from diag_triton_vs_ref import candidate, load_baseline, make_inputs, run_kernel, to_device

from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import kv_quant_sparse_attn_sharedkv_pytorch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_baseline(args.baseline)
    torch.npu.set_device(0)
    rows = []

    def record(row):
        rows.append(row)
        args.output.write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)

    # Defaults must remain bit-equal for both cache modes and P on/off.
    os.environ.pop("VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE", None)
    os.environ.pop("VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE", None)
    os.environ["VLLM_ASCEND_DSA_TRITON_HIF8_SCALE"] = "1.0"
    for bf16 in (False, True):
        os.environ["VLLM_ASCEND_KV_CACHE_BF16_SIM"] = str(int(bf16))
        for p in (False, True):
            os.environ["VLLM_ASCEND_DSA_TRITON_P_HIF8"] = str(int(p))
            for ratio in (1, 4, 128):
                for mode in ("decode", "mtp", "prefill") if p else ("decode",):
                    cpu, _ = make_inputs(ratio, mode, bf16, 16, torch.float8_e4m3fn)
                    gpu = to_device(dict(cpu, kv_hif8=True))
                    expected = run_kernel(baseline, gpu, mode)
                    actual = run_kernel(candidate, gpu, mode)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    record(dict(default_bitwise=True, bf16=bf16, p=p, ratio=ratio, mode=mode))

    os.environ["VLLM_ASCEND_KV_CACHE_BF16_SIM"] = "0"
    ori = write_cache((6, 128, 1, 640), False, 713)
    cmp = write_cache((2, 128, 1, 640), True, 719)
    record(dict(writer=True))
    # Change only SWA, only compressed, then both. P remains independently 1.
    for swa_scale, cmp_scale in ((1.0, 1.0), (8.0, 8.0), (0.5, 2.0)):
        os.environ["VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE"] = str(swa_scale)
        os.environ["VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE"] = str(cmp_scale)
        for p in (False, True):
            os.environ["VLLM_ASCEND_DSA_TRITON_P_HIF8"] = str(int(p))
            for ratio in (1, 4, 128):
                for mode in ("decode", "mtp", "prefill") if p else ("decode",):
                    cpu, cu = make_inputs(ratio, mode, False)
                    cpu.update(ori_kv=ori, kv_hif8=True)
                    if ratio > 1:
                        cpu["cmp_kv"] = cmp
                    ref = {k: v for k, v in cpu.items() if k not in ("tokens_per_seq", "max_cmp_tokens")}
                    ref.update(
                        cu_seqlens_q=cu,
                        layout_q="TND",
                        enable_hif8=p,
                        hif8_scale=1.0,
                        swa_kv_hif8_scale=swa_scale,
                        cmp_kv_hif8_scale=cmp_scale,
                    )
                    expected = kv_quant_sparse_attn_sharedkv_pytorch(**ref)[0]
                    gpu = to_device(cpu)
                    actual = run_kernel(candidate, gpu, mode).cpu()
                    error = (actual.float() - expected.float()).abs()
                    assert torch.isfinite(actual).all()
                    assert error.mean() < 1e-3
                    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
                    record(
                        dict(
                            swa=swa_scale,
                            cmp=cmp_scale,
                            p=p,
                            ratio=ratio,
                            mode=mode,
                            mean_error=error.mean().item(),
                            max_error=error.max().item(),
                        )
                    )
                    if (swa_scale, cmp_scale) == (0.5, 2.0) and p and mode == "mtp":
                        stream = torch.npu.Stream()
                        stream.wait_stream(torch.npu.current_stream())
                        with torch.npu.stream(stream):
                            for _ in range(3):
                                run_kernel(candidate, gpu, mode)
                        torch.npu.current_stream().wait_stream(stream)
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            captured = run_kernel(candidate, gpu, mode)
                        gpu["seqused_kv"].sub_(1)
                        changed = run_kernel(candidate, gpu, mode)
                        graph.replay()
                        torch.testing.assert_close(captured, changed, atol=0, rtol=0)
                        record(dict(graph=True, ratio=ratio, swa=swa_scale, cmp=cmp_scale))
    print(f"PASS: {len(rows)} checks", flush=True)


if __name__ == "__main__":
    main()
