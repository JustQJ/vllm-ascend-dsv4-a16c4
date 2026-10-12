# SPDX-License-Identifier: Apache-2.0
"""Full-output MXFP8 attention checks; run on one otherwise idle Ascend 950 NPU.

HiF8 off: identical unrounded Q/cache inputs compared directly with Ascend C.
HiF8 on: independent CPU online reference, including actual split/tile order.
Every case also replays a graph with changed device inputs, without recapture.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

import pytest
import torch

from tests.e2e.pull_request.one_card.bench_dsa_hif8_optimize import make_ragged_case, native_fn, opt, oracle_chunks
from tests.e2e.pull_request.one_card.dsa_mxfp8_cases import cases

# Fixed before running the matrix. Do not loosen these to hide individual failures.
ORACLE_REL_RMS = 0.001
NATIVE_REL_RMS = 0.008
ELEMENT_ATOL = 0.0025
ELEMENT_RTOL = 0.02


def compare_chunks(actual, chunks, *, hif8):
    """Check every element and every query/head, not just a global average."""
    square_error = square_ref = absolute_error = dot = square_actual = 0.0
    maximum = worst_row = 0.0
    offset = elements = 0
    for expected in chunks:
        rows = len(expected)
        value = actual[offset : offset + rows].cpu().float()
        expected = expected.float()
        if value.shape != expected.shape or not torch.isfinite(value).all() or not torch.isfinite(expected).all():
            raise AssertionError(f"Shape/nonfinite output at query {offset}")
        torch.testing.assert_close(value, expected, rtol=ELEMENT_RTOL, atol=ELEMENT_ATOL)
        delta = (value - expected).double()
        ref64, actual64 = expected.double(), value.double()
        square_error += delta.square().sum().item()
        square_ref += ref64.square().sum().item()
        absolute_error += delta.abs().sum().item()
        square_actual += actual64.square().sum().item()
        dot += (actual64 * ref64).sum().item()
        maximum = max(maximum, delta.abs().max().item())
        row_rms = delta.square().mean(-1).sqrt() / ref64.square().mean(-1).sqrt().clamp_min(1e-6)
        worst_row = max(worst_row, row_rms.max().item())
        offset += rows
        elements += value.numel()
    assert offset == actual.shape[0] and elements == actual.numel(), "Reference must cover every output element"
    rel_rms = math.sqrt(square_error / max(square_ref, 1e-20))
    result = dict(
        queries=offset,
        elements=elements,
        max_abs=maximum,
        mae=absolute_error / elements,
        rel_rms=rel_rms,
        worst_query_head_rel_rms=worst_row,
        cosine=dot / max(math.sqrt(square_actual * square_ref), 1e-20),
    )
    assert rel_rms <= (ORACLE_REL_RMS if hif8 else NATIVE_REL_RMS), result
    assert worst_row <= (0.01 if hif8 else 0.02), result
    return result


def selected_tiling(data):
    t, heads, _ = data["q"].shape
    ratio = data["cmp_ratio"]
    bn = 64 if ratio == 1 else opt.select_block_n(t)
    compressed = data["cmp_sparse_indices"].shape[1] if ratio == 4 else data["max_cmp_tokens"] if ratio == 128 else 0
    tiles = (128 + compressed + bn - 1) // bn
    cores = opt.driver.active.utils.get_device_properties(data["q"].device.index)["num_aicore"]
    bm = opt.select_heads_per_program(t, heads, cores, tiles, 64 if bn <= 64 else 32)
    splits = 1 if ratio == 1 else opt.select_kv_splits(t, heads, bm, cores, tiles)
    return bn, bm, splits


def reference_chunks(data, cu, enabled, bn, splits):
    if enabled:
        yield from oracle_chunks(data, list(range(len(data["q"]))), bn, True, True, splits)
    else:
        # Native metadata is rebuilt after device lengths/offsets change on replay.
        expected = native_fn(data, cu)()
        torch.npu.synchronize()
        for start in range(0, len(expected), 16):
            yield expected[start : start + 16].cpu()


def mutate_replay_inputs(data, cu, prefill):
    """Change Q, sinks, page mappings and causal metadata, preserving capacities."""
    data["q"].mul_(0.5)
    data["sinks"].add_(0.25)
    # Keeping lengths within allocations, cross both compression and SWA page boundaries.
    lengths = data["seqused_kv"].cpu()
    queries = torch.diff(cu.cpu())
    lengths = torch.maximum(queries, lengths - 1)
    if prefill and len(queries) > 1 and int(queries[1]) > 1:
        # Move one query across a sequence boundary without changing total T.
        queries[0] += 1
        queries[1] -= 1
        capacities = data["ori_block_table"].shape[1] * 128
        if int(queries[0]) <= capacities:
            lengths = torch.maximum(lengths, queries)
            cu.copy_(torch.cat((torch.zeros(1, dtype=torch.int32), queries.cumsum(0).int())).npu())
    data["seqused_kv"].copy_(lengths.npu())
    for name in ("ori_block_table", "cmp_block_table"):
        table = data[name]
        if table is not None:
            table.copy_(torch.roll(table, 1, dims=1))
    if data["cmp_sparse_indices"] is not None:
        offsets = cu.cpu().long()
        indices = data["cmp_sparse_indices"].cpu()
        for b, length in enumerate(lengths.tolist()):
            for qi in range(int(offsets[b]), int(offsets[b + 1])):
                limit = (length - int(offsets[b + 1]) + qi + 1) // 4
                row = indices[qi]
                row.fill_(-1)
                # Match the indexer's min(topk, causal compressed length)
                # valid entries; test arbitrary holes separately against CPU.
                count = min(row.numel(), limit)
                row[:count] = torch.randperm(limit)[:count].sort().values.int()
        data["cmp_sparse_indices"].copy_(indices.npu())


def run_case(case):
    torch.npu.set_device(0)
    torch.set_num_threads(8)
    begin = time.monotonic()
    data, cu = make_ragged_case(
        case.ratio,
        case.lengths,
        case.query_lengths,
        case.seed,
        pseudo_quant=case.hif8,
        prefill=case.mode == "prefill",
    )
    bn, bm, splits = selected_tiling(data)
    entry = (
        opt.kv_quant_sparse_attn_triton_prefill if case.mode == "prefill" else opt.kv_quant_sparse_attn_triton_decode
    )
    result = dict(
        case=case.to_dict(),
        physical_npu=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        source_sha256=hashlib.sha256(Path(opt.__file__).read_bytes()).hexdigest(),
        tiling=dict(block_n=bn, heads_per_program=bm, split_kv=splits),
        reference="CPU online HiF8" if case.hif8 else "Ascend C npu_kv_quant_sparse_attn_sharedkv",
        input_quantization=dict(
            q_hif8=case.hif8,
            compressed_fp4=case.hif8 and case.ratio > 1,
            kv_hif8=case.hif8,
            p_hif8=case.hif8,
        ),
        runtime=dict(
            torch=torch.__version__, torch_npu=importlib.metadata.version("torch-npu"), triton=opt.triton.__version__
        ),
        variants={},
    )
    # Production dispatch explicitly disables splitting. Cover both that path
    # and the operator's adaptive default whenever it selects multiple splits.
    variants = [("auto", splits, None)]
    if splits > 1:
        variants.append(("unsplit", 1, 1))
    captures = []
    for name, count, forced in variants:
        output = torch.empty_like(data["q"])
        fn = lambda output=output, forced=forced: entry(**data, enable_hif8=case.hif8, out=output, split_kv=forced)
        actual = fn()
        assert actual.data_ptr() == output.data_ptr()
        torch.npu.synchronize()
        report = dict(split_kv=count)
        report["eager"] = compare_chunks(actual, reference_chunks(data, cu, case.hif8, bn, count), hif8=case.hif8)
        print(case.name, name, "eager", report["eager"], flush=True)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = fn()
        captures.append((name, count, graph, captured))
        result["variants"][name] = report
    mutate_replay_inputs(data, cu, case.mode == "prefill")
    for name, count, graph, captured in captures:
        graph.replay()
        torch.npu.synchronize()
        result["variants"][name]["replay"] = compare_chunks(
            captured, reference_chunks(data, cu, case.hif8, bn, count), hif8=case.hif8
        )
        print(case.name, name, "replay", result["variants"][name]["replay"], flush=True)
    result["seconds"] = time.monotonic() - begin
    result["passed"] = True
    return result


@pytest.mark.parametrize("case", cases(), ids=lambda case: case.name)
def test_mxfp8_matrix(case, tmp_path):
    result = run_case(case)
    (tmp_path / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.npu.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = next(case for case in cases() if case.name == args.case)
    report = run_case(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
