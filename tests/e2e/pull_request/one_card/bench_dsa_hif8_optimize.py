# SPDX-License-Identifier: Apache-2.0
"""Paired standalone DSV4 benchmark. Includes gather and online attention.

CPU oracle reproduces tile order/online rescaling independently of Triton.
Native output is a separate diagnostic (native does not simulate HiF8 QK/P).
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.attention import kv_quant_sparse_attn_triton_optimize as opt
from vllm_ascend.attention.kv_quant_sparse_attn_sharedkv_reference import dequant_packed_kv
from vllm_ascend.attention.pseudo_quant import pseudo_quantize_fp4_per_block
from vllm_ascend.attention.pseudo_quant import pseudo_quantize_hif8_per_tensor_fixed_scale as hif8


def make_ragged_case(ratio, lengths, query_lengths, seed, *, pseudo_quant=True, prefill=True):
    """Build independent, shuffled page pools and true TND offsets.

    With pseudo_quant=False no Q HiF8 or compressed FP4 is applied. Both
    candidates then receive identical raw Q and MXFP8 cache bytes.
    """
    if ratio not in (1, 4, 128) or len(lengths) != len(query_lengths) or not lengths:
        raise ValueError("Expected matching nonempty sequence/query lengths and ratio 1/4/128")
    if any(q <= 0 or length < q for length, q in zip(lengths, query_lengths)):
        raise ValueError("Every sequence must contain its positive query suffix")
    if not prefill and len(set(query_lengths)) != 1:
        raise ValueError("Decode needs the same query count per sequence")
    torch.manual_seed(seed)
    block = 128
    batch = len(lengths)
    opages = (max(lengths) + block - 1) // block
    cpages = max(1, (max(lengths) // ratio + block - 1) // block)
    obt = torch.randperm(opages * batch).reshape(batch, opages).int()
    cbt = torch.randperm(cpages * batch).reshape(batch, cpages).int() if ratio > 1 else None

    def write(pages, compressed):
        kv = torch.zeros((pages, block, 1, 640), dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
        # Bound construction memory for B16 x 131072 contexts. No full FP32 KV temporary.
        for start in range(0, pages * block, 4096):
            end = min(start + 4096, pages * block)
            x = torch.randn(end - start, 512, dtype=torch.bfloat16).npu()
            if compressed and pseudo_quant:
                x = pseudo_quantize_fp4_per_block(x, block_size=16, scale_dtype=torch.float8_e4m3fn, fp4_max=7.0)
            slots = torch.arange(start, end, dtype=torch.int64, device="npu")
            torch.ops._C_ascend.kv_compress_epilog(kv.view(-1, 1, 640), x, slots, 64, 2, True, 1)
        return kv

    ori = write(opages * batch, False)
    cmp = write(cpages * batch, True) if ratio > 1 else None
    total = sum(query_lengths)
    q = torch.randn(total, 64, 512, dtype=torch.bfloat16)
    if pseudo_quant:
        # Chunk Q rounding as well: large multi-batch prefill can have 65536 rows.
        for start in range(0, total, 128):
            q[start : start + 128] = hif8(q[start : start + 128], scale=8.0)
    idx = torch.full((total, 512), -1, dtype=torch.int32) if ratio == 4 else None
    cu = torch.tensor([0, *torch.tensor(query_lengths).cumsum(0).tolist()], dtype=torch.int32)
    if ratio == 4:
        for b, (length, count) in enumerate(zip(lengths, query_lengths)):
            for j in range(count):
                limit = (length - count + j + 1) // ratio
                size = min(512, limit)
                idx[int(cu[b]) + j, :size] = torch.randperm(limit)[:size].sort().values.int()
    data = dict(
        q=q.npu(),
        ori_kv=ori,
        cmp_kv=cmp,
        ori_block_table=obt.npu(),
        cmp_block_table=cbt.npu() if cbt is not None else None,
        cmp_sparse_indices=idx.npu() if idx is not None else None,
        seqused_kv=torch.tensor(lengths, dtype=torch.int32, device="npu"),
        sinks=torch.linspace(-1, 2, 64, device="npu"),
        softmax_scale=512**-0.5,
        cmp_ratio=ratio,
        max_cmp_tokens=max(1, max(lengths) // ratio) if ratio > 1 else 0,
        kv_hif8=pseudo_quant,
    )
    cu = cu.npu()
    if prefill:
        data["cu_seqlens_q"] = cu
    else:
        data["tokens_per_seq"] = query_lengths[0]
    return data, cu


def make_case(ratio, length, queries, batch, seed, *, pseudo_quant=True):
    return make_ragged_case(
        ratio, [length] * batch, [queries] * batch, seed, pseudo_quant=pseudo_quant, prefill=queries > 2
    )


def native_fn(data, cu):
    names = (
        "q",
        "ori_kv",
        "cmp_kv",
        "ori_block_table",
        "cmp_block_table",
        "cmp_sparse_indices",
        "seqused_kv",
        "sinks",
        "softmax_scale",
        "cmp_ratio",
    )
    kw = {k: data[k] for k in names}
    if kw["cmp_sparse_indices"] is not None:
        kw["cmp_sparse_indices"] = kw["cmp_sparse_indices"][:, None, :]
    ratio = data["cmp_ratio"]
    meta = torch.ops._C_ascend.npu_kv_quant_sparse_attn_sharedkv_metadata(
        64,
        1,
        512,
        1,
        cu_seqlens_q=cu,
        seqused_kv=data["seqused_kv"],
        batch_size=data["seqused_kv"].numel(),
        max_seqlen_q=int(torch.diff(cu.cpu()).max()),
        max_seqlen_kv=int(data["seqused_kv"].cpu().max()),
        cmp_topk=512 if ratio == 4 else 0,
        tile_size=64,
        rope_head_dim=64,
        cmp_ratio=ratio,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_ND",
        has_ori_kv=True,
        has_cmp_kv=ratio > 1,
    )

    # Metadata is prepared outside timing; surface AICPU setup failures here.
    torch.npu.synchronize()

    def run():
        return torch.ops._C_ascend.npu_kv_quant_sparse_attn_sharedkv(
            **kw,
            kv_quant_mode=1,
            tile_size=64,
            rope_head_dim=64,
            cu_seqlens_q=cu,
            metadata=meta,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_ND",
        )[0]

    return run


def oracle(data, queries, bn, p_enabled=True, kv_enabled=True, splits=1):
    return torch.cat(list(oracle_chunks(data, queries, bn, p_enabled, kv_enabled, splits)))


def reference_exp(x):
    """Evaluate CPU exp accurately, then round to the kernel's FP32 precision.

    FP32 vector exp may miss by one ULP at a HiF8 midpoint, turning a tiny
    reference error into a whole quantization step. Keep score arithmetic
    in FP32; use FP64 only to evaluate the transcendental reference.
    """
    if x.device.type != "cpu" or x.dtype != torch.float32:
        raise ValueError("Reference exp requires CPU FP32 input")
    return x.double().exp().float()


def oracle_chunks(data, queries, bn, p_enabled=True, kv_enabled=True, splits=1):
    """All requested rows, streamed to bound CPU reference working memory."""
    q = data["q"].cpu()
    length = data["seqused_kv"].cpu()
    if "cu_seqlens_q" in data:
        cu = data["cu_seqlens_q"].cpu().long()
    else:
        cu = torch.arange(len(length) + 1) * data["tokens_per_seq"]
    obt = data["ori_block_table"].cpu().long()
    cbt = data["cmp_block_table"].cpu().long() if data["cmp_block_table"] is not None else None
    ori = data["ori_kv"].cpu().view(torch.uint8).reshape(-1, 640)
    cmp = data["cmp_kv"].cpu().view(torch.uint8).reshape(-1, 640) if cbt is not None else None
    idx = data["cmp_sparse_indices"].cpu().long() if data["cmp_sparse_indices"] is not None else None
    sink = data["sinks"].cpu().float()
    heads = q.shape[1]
    for start in range(0, len(queries), 16):
        qi = torch.tensor(queries[start : start + 16], dtype=torch.long)
        b = torch.bucketize(qi, cu[1:], right=True)
        pos = length[b].long() - cu[b + 1] + qi
        oi = (pos - 127).clamp_min(0)[:, None] + torch.arange(128)[None, :]
        ov = oi <= pos[:, None]
        oi_safe = torch.where(ov, oi, 0)
        ko = ori[obt[b[:, None], oi_safe // 128] * 128 + oi_safe % 128]
        if cmp is not None:
            ci = idx[qi] if idx is not None else torch.arange(data["max_cmp_tokens"]).expand(len(qi), -1)
            cv = (ci >= 0) & (ci < (pos[:, None] + 1) // data["cmp_ratio"])
            ci_safe = torch.where(cv, ci, 0)
            kc = dequant_packed_kv(cmp[cbt[b[:, None], ci_safe // 128] * 128 + ci_safe % 128])
        else:
            kc = torch.empty(len(qi), 0, 512, dtype=torch.bfloat16)
            cv = torch.empty(len(qi), 0, dtype=torch.bool)
        ko = dequant_packed_kv(ko)
        if kv_enabled:
            ko = hif8(ko, scale=data.get("swa_kv_hif8_scale", 8.0))
            kc = hif8(kc, scale=data.get("cmp_kv_hif8_scale", 1.0)) if kc.numel() else kc
        # Poisoned padding must not propagate NaNs through either QK or PV.
        ko.masked_fill_(~ov[:, :, None], 0)
        kc.masked_fill_(~cv[:, :, None], 0)
        ko, kc = ko.float(), kc.float()
        kv = torch.cat((ko, kc), dim=1)
        valid = torch.cat((ov, cv), dim=1)
        tiles = (kv.shape[1] + bn - 1) // bn
        count = min(splits, tiles)
        states = []
        for part in range(count):
            m = sink.expand(len(qi), -1).clone() if part == 0 else torch.full((len(qi), heads), -1e30)
            denom = torch.ones_like(m) if part == 0 else torch.zeros_like(m)
            acc = torch.zeros(len(qi), heads, 512)
            for j in range(part * tiles // count * bn, (part + 1) * tiles // count * bn, bn):
                v = kv[:, j : j + bn]
                ok = valid[:, j : j + bn]
                scores = torch.bmm(q[qi].float(), v.transpose(1, 2)) * data["softmax_scale"]
                scores.masked_fill_(~ok[:, None, :], -1e30)
                mn = torch.maximum(m, scores.max(2).values)
                p = reference_exp(scores - mn[:, :, None])
                if p_enabled:
                    p = hif8(p, scale=data.get("hif8_scale", 1.0))
                p.masked_fill_(~ok[:, None, :], 0)
                alpha = reference_exp(m - mn)
                denom = denom * alpha + p.sum(2)
                acc = acc * alpha[:, :, None] + torch.bmm(p.bfloat16().float(), v)
                m = mn
            states.append((m, denom, acc))
        maximum = torch.stack([x[0] for x in states]).amax(0)
        weights = [reference_exp(x[0] - maximum) for x in states]
        denom = sum(x[1] * weight for x, weight in zip(states, weights))
        acc = sum(x[2] * weight[:, :, None] for x, weight in zip(states, weights))
        yield (acc / denom[:, :, None]).bfloat16()


def metrics(a, b):
    a, b = a.double(), b.double()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError("Output/reference shape mismatch or non-finite values")
    diff = a - b
    return dict(
        max_abs=diff.abs().max().item(),
        mae=diff.abs().mean().item(),
        rel_rms=(diff.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-10)).item(),
        cosine=torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item(),
    )


def benchmark(fn, repeat):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(10):
            fn()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    values = []
    for _ in range(repeat):
        begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1000 / 10)
    return statistics.median(values), values


def paired_benchmark(native, candidate, repeat):
    graphs = []
    for fn in (native, candidate):
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(10):
                fn()
        for _ in range(3):
            graph.replay()
        torch.npu.synchronize()
        graphs.append(graph)
    samples = [[], []]
    for iteration in range(repeat):
        for which in (0, 1) if iteration % 2 == 0 else (1, 0):
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record()
            graphs[which].replay()
            end.record()
            end.synchronize()
            samples[which].append(begin.elapsed_time(end) * 1000 / 10)
    return [(statistics.median(values), values) for values in samples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ratio", type=int, default=4)
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--queries", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--bn", type=int, default=0)
    ap.add_argument("--bm", type=int, default=0)
    ap.add_argument("--splits", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--p-off", action="store_true")
    ap.add_argument("--kv-off", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    data, cu = make_case(
        args.ratio, args.length, args.queries, args.batch, 912, pseudo_quant=not (args.p_off and args.kv_off)
    )
    data["kv_hif8"] = not args.kv_off
    selected_bn = args.bn or (64 if args.ratio == 1 else opt.select_block_n(args.batch * args.queries))
    cores = opt.driver.active.utils.get_device_properties(0)["num_aicore"]
    compressed = 512 if args.ratio == 4 else args.length // 128 if args.ratio == 128 else 0
    tiles = (128 + compressed + selected_bn - 1) // selected_bn
    selected_bm = args.bm or opt.select_heads_per_program(
        args.batch * args.queries, 64, cores, tiles, 64 if selected_bn <= 64 else 32
    )
    selected_splits = args.splits or (
        1 if args.ratio == 1 else opt.select_kv_splits(args.batch * args.queries, 64, selected_bm, cores, tiles)
    )
    fn = lambda: opt.kv_quant_sparse_attn_triton_decode(
        **data,
        block_n=args.bn or None,
        heads_per_program=args.bm or None,
        enable_hif8=not args.p_off,
        split_kv=args.splits or None,
    )
    begin = time.time()
    actual = fn()
    torch.npu.synchronize()
    print("candidate compiled", time.time() - begin, flush=True)
    actual_cpu = actual.cpu()
    assert torch.isfinite(actual_cpu).all()
    torch.testing.assert_close(fn().cpu(), actual_cpu, rtol=0, atol=0)
    indices = list(range(actual.shape[0]))
    row = vars(args).copy()
    row["output"] = str(args.output)
    row["selected_bn"] = selected_bn
    row["selected_bm"] = selected_bm
    row["selected_splits"] = selected_splits
    row["partial_bytes"] = args.batch * args.queries * selected_splits * 64 * 514 * 4 if selected_splits > 1 else 0
    row["physical_npu"] = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unspecified")
    row["source_sha256"] = hashlib.sha256(Path(opt.__file__).read_bytes()).hexdigest()
    row["precision_queries"] = 0 if args.skip_oracle else len(indices)
    row["timing_method"] = "NPUGraph 10 calls/replay; 3 warm replays; alternating native/candidate; median"
    row["target_passed"] = False
    if not args.skip_oracle:
        ref = oracle(data, indices, selected_bn, not args.p_off, not args.kv_off, selected_splits)
        row["oracle"] = metrics(actual_cpu[indices], ref)
        print("oracle", row["oracle"], flush=True)
        assert row["oracle"]["rel_rms"] < 0.001 and row["oracle"]["mae"] < 0.001
    native = native_fn(data, cu)
    baseline = native().cpu()
    assert torch.isfinite(baseline).all()
    row["native_difference"] = metrics(actual_cpu, baseline)
    print("native_difference", row["native_difference"], flush=True)
    if args.p_off and args.kv_off:
        assert row["native_difference"]["rel_rms"] < 0.008
    (row["native_us"], row["native_samples_us"]), (row["triton_us"], row["triton_samples_us"]) = paired_benchmark(
        native, fn, args.repeat
    )
    row["speedup"] = row["native_us"] / row["triton_us"]
    row["target_passed"] = row["speedup"] >= 0.5
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
