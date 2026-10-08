# SPDX-License-Identifier: Apache-2.0
"""Compare H1(F(x)) with H1(M(F(x))) using the real A5 cache writer.

F: current FP4 E2M1/C7, block16, E4M3 scale, BF16 round-trip.
M: kv_compress_epilog(group64, quant_mode=2, round_scale_flag=True, layout=1),
   followed by packed-cache decode matching the Triton reader (FP32).
H1: current HiF8 pseudo-quantizer with fixed scale=1, evaluated on CPU.

Initialize CANN and the vendor library paths BEFORE launching Python:
  export ASCEND_CUSTOM_OPP_PATH="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
  export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
Select an idle card before running, e.g. ASCEND_RT_VISIBLE_DEVICES=1 python
tests/e2e/pull_request/one_card/diag_fp4_mxfp8_hif8.py --output result.json
Optional --input accepts a tensor-only .pt dump of pre-FP4 KV [...,512].
Exit 0 means the diagnostic completed, NOT that the paths are equivalent.
Use --require-equal to exit 2 when any final values differ.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.attention import pseudo_quant
from vllm_ascend.utils import bootstrap_custom_op_env

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = HEAD_DIM - NOPE_DIM
PACKED_BYTES = 640
ROPE_BYTES = ROPE_DIM * 2
SCALE_OFFSET = ROPE_BYTES + NOPE_DIM
MX_GROUP = 64
FP4_GROUP = 16
SCALE_COUNT = NOPE_DIM // MX_GROUP


def generated_cases(rows, seed):
    rng = torch.Generator().manual_seed(seed)
    yield "zeros", torch.zeros(4, HEAD_DIM, dtype=torch.bfloat16)
    for std in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        yield f"normal_std_{std}", (torch.randn(rows, HEAD_DIM, generator=rng) * std).bfloat16()
    # Four independent FP4 groups sharing each MXFP8 scale, with unequal magnitudes.
    group_scales = torch.tensor([2**-8, 2**-2, 2**2, 2**7]).repeat(HEAD_DIM // MX_GROUP)
    yield (
        "heterogeneous_groups",
        (torch.randn(rows, HEAD_DIM, generator=rng) * group_scales.repeat_interleave(FP4_GROUP)).bfloat16(),
    )
    # Cover every positive finite E4M3 scale, FP4 levels and a C7 clipping anchor.
    scales = torch.arange(1, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor([-7, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 6, 7])
    yield "scale_grid_uniform", (scales[:, None] * levels.repeat(HEAD_DIM // FP4_GROUP)).bfloat16()
    offsets = torch.arange(HEAD_DIM // FP4_GROUP) * 17
    heterogeneous = scales[(torch.arange(scales.numel())[:, None] + offsets) % scales.numel()]
    yield "scale_grid_mixed", (heterogeneous[:, :, None] * levels).reshape(-1, HEAD_DIM).bfloat16()
    # 3 * 0.4375 = 1.3125 is a HiF8 midpoint; 7 * 0.4375 fixes the C7 scale.
    midpoint = torch.tensor([1.3125, 3.0625] + [0.0] * (FP4_GROUP - 2)).repeat(HEAD_DIM // FP4_GROUP)
    probes = torch.stack((midpoint * (1 - 2**-7), midpoint, midpoint * (1 + 2**-7)))
    yield "rounding_midpoints", torch.cat((probes, -probes)).bfloat16()


def real_cache_roundtrip(x):
    count = x.shape[0]
    # Reverse/nonzero slots ensure comparisons really read back by slot mapping.
    slots = torch.arange(count, 0, -1, dtype=torch.int64)
    cache = torch.zeros(count + 2, 1, PACKED_BYTES, dtype=torch.uint8, device=x.device)
    torch.ops._C_ascend.kv_compress_epilog(
        kv_compress_cache=cache.view(torch.float8_e4m3fn),
        x=x.contiguous(),
        slot_mapping=slots.to(x.device),
        quant_group_size=MX_GROUP,
        quant_mode=2,
        round_scale_flag=True,
        layout=1,
    )
    torch.npu.synchronize()
    packed = cache.cpu().reshape(-1, PACKED_BYTES).index_select(0, slots)
    # Decode on CPU: avoid NPU advanced indexing and unsupported E8M0 casts.
    rope = packed[:, :ROPE_BYTES].contiguous().view(torch.bfloat16).float()
    nope = packed[:, ROPE_BYTES:SCALE_OFFSET].contiguous().view(torch.float8_e4m3fn).float()
    scale_bytes = packed[:, SCALE_OFFSET : SCALE_OFFSET + SCALE_COUNT].contiguous()
    scales = (scale_bytes.to(torch.int32) << 23).view(torch.float32)
    nope = (nope.reshape(count, SCALE_COUNT, MX_GROUP) * scales[:, :, None]).reshape(count, NOPE_DIM)
    return torch.cat((nope, rope), dim=-1), scales, packed


def metrics(left, right):
    difference = (left - right).abs()
    unequal = left != right
    return dict(
        elements=left.numel(),
        mismatches=int(unequal.sum()),
        mismatch_fraction=float(unequal.float().mean()),
        max_abs_error=float(difference.max()),
        mean_abs_error=float(difference.mean()),
    )


def evaluate(name, x, example_limit, save_dir):
    x = x.reshape(-1, HEAD_DIM).contiguous().bfloat16()
    if not torch.isfinite(x).all():
        raise ValueError(f"{name}: input must be finite after BF16 conversion")
    fp4 = pseudo_quant.pseudo_quantize_fp4_per_block(
        x.npu(), block_size=FP4_GROUP, scale_dtype=torch.float8_e4m3fn, fp4_max=7.0
    )
    mixed, mx_scales, packed = real_cache_roundtrip(fp4)
    fp4 = fp4.cpu().float()
    direct = pseudo_quant.pseudo_quantize_hif8_per_tensor_fixed_scale(fp4, scale=1.0)
    via_cache = pseudo_quant.pseudo_quantize_hif8_per_tensor_fixed_scale(mixed, scale=1.0)
    for value in (fp4, mixed, direct, via_cache):
        if not torch.isfinite(value).all():
            raise AssertionError(f"{name}: nonfinite result")
    # Rope is byte-copied by M; failure here indicates a layout/scatter problem.
    torch.testing.assert_close(mixed[:, NOPE_DIM:], fp4[:, NOPE_DIM:], atol=0, rtol=0)
    report = dict(name=name, rows=x.shape[0], stages={})
    for region, part in (("all", slice(None)), ("nope", slice(0, NOPE_DIM)), ("rope", slice(NOPE_DIM, HEAD_DIM))):
        report["stages"][region] = {
            "F_vs_MF": metrics(fp4[:, part], mixed[:, part]),
            "H1F_vs_H1MF": metrics(direct[:, part], via_cache[:, part]),
        }
    examples = []
    for row, col in (direct != via_cache).nonzero()[:example_limit].tolist():
        group = x[row, (col // FP4_GROUP) * FP4_GROUP : (col // FP4_GROUP + 1) * FP4_GROUP]
        fp4_scale = (group.abs().amax() / 7.0).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
        examples.append(
            dict(
                row=row,
                channel=col,
                region="nope" if col < NOPE_DIM else "rope",
                input=float(x[row, col]),
                fp4_scale=float(fp4_scale),
                mxfp8_scale=float(mx_scales[row, col // MX_GROUP]) if col < NOPE_DIM else None,
                F=float(fp4[row, col]),
                MF=float(mixed[row, col]),
                H1F=float(direct[row, col]),
                H1MF=float(via_cache[row, col]),
            )
        )
    report["examples"] = examples
    if save_dir is not None and examples:
        save_dir.mkdir(parents=True, exist_ok=True)
        selected = torch.tensor(sorted({example["row"] for example in examples}))
        artifact = save_dir / f"{name}.pt"
        torch.save(
            dict(
                rows=selected,
                x=x[selected],
                F=fp4[selected],
                MF=mixed[selected],
                H1F=direct[selected],
                H1MF=via_cache[selected],
                packed=packed[selected],
            ),
            artifact,
        )
        report["counterexample_dump"] = str(artifact)
    print(json.dumps({"case": name, **report["stages"]["all"]["H1F_vs_H1MF"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=1024, help="Rows per random case")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--save-counterexamples", type=Path)
    parser.add_argument("--input", type=Path, help="Optional tensor-only pre-FP4 KV dump")
    parser.add_argument("--require-equal", action="store_true")
    args = parser.parse_args()
    if args.rows < 1 or args.examples < 1:
        parser.error("--rows and --examples must be positive")
    bootstrap_custom_op_env()
    torch.npu.set_device(0)
    # An independent layout/scale control before comparing quantization stages.
    control = torch.tensor([2**-8, -1.0, 8.0, -256.0]).view(-1, 1).expand(-1, HEAD_DIM).bfloat16()
    decoded, _, _ = real_cache_roundtrip(control.contiguous().npu())
    torch.testing.assert_close(decoded, control.float(), atol=0, rtol=0)
    source = Path(pseudo_quant.__file__)
    report = dict(
        config={
            "fp4_block": 16,
            "fp4_scale_dtype": "float8_e4m3fn",
            "fp4_format": "c7",
            "hif8_scale": 1.0,
            "mxfp8_group": 64,
            "seed": args.seed,
        },
        environment={
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "visible_devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
            "pseudo_quant_source": str(source),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "custom_opp_path": os.getenv("ASCEND_CUSTOM_OPP_PATH"),
            "pseudo_quant_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        layout_control="passed",
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = generated_cases(args.rows, args.seed)
    if args.input:
        x = torch.load(args.input, map_location="cpu", weights_only=True)
        if not isinstance(x, torch.Tensor) or x.ndim < 2 or x.shape[-1] != HEAD_DIM or x.numel() == 0:
            raise ValueError("--input must contain a nonempty tensor with shape [...,512]")
        cases = [("user_input", x)]
    for name, x in cases:
        report["cases"].append(evaluate(name, x, args.examples, args.save_counterexamples))
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    stats = [case["stages"]["all"]["H1F_vs_H1MF"] for case in report["cases"]]
    total = sum(item["elements"] for item in stats)
    unequal = sum(item["mismatches"] for item in stats)
    report["summary"] = dict(
        cases=len(stats),
        elements=total,
        mismatches=unequal,
        mismatch_fraction=unequal / total,
        max_abs_error=max(item["max_abs_error"] for item in stats),
        equal_on_tested_inputs=unequal == 0,
        interpretation="A mismatch disproves equivalence; no mismatch only covers the tested inputs.",
    )
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    if args.require_equal and unequal:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
