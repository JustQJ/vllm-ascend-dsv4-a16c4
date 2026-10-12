# SPDX-License-Identifier: Apache-2.0
"""NPU regressions for the independent, single-pass HiF8 operator."""

import math

import torch
import triton
import triton.language as tl

from tests.e2e.pull_request.one_card.bench_dsa_hif8_optimize import hif8, make_case, metrics, opt, oracle, reference_exp


@triton.jit
def quant_kernel(X, Y, N: tl.constexpr, S: tl.constexpr, PROB: tl.constexpr = False):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i, i < N, 0)
    if PROB:
        rounded = opt._hif8_probability(x, S)
    else:
        rounded = opt._hif8_quant(x, S)
    tl.store(Y + i, rounded, i < N)


@triton.jit
def bf16_quant_kernel(X, Y, N: tl.constexpr, S: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(N, 1024), tl.num_programs(0)):
        i = tile * 1024 + tl.arange(0, 1024)
        x = tl.load(X + i, i < N, 0).to(tl.float32)
        tl.store(Y + i, opt._hif8_bf16(x, S), i < N)


def reference_exp_boundaries():
    # Replayed prefill query1356/head31 exposed a CPU FP32 vector-exp error:
    # exp(-0.33024173974990845) rounds to 0.7187499403953552, not 0.71875.
    center = torch.tensor([-0.33024173974990845], dtype=torch.float32)
    values = torch.cat(
        (
            torch.nextafter(center, torch.full_like(center, -float("inf"))),
            center,
            torch.nextafter(center, torch.zeros_like(center)),
        )
    )
    for size in (1, 2, 4, 2048):
        x = values.repeat(size)
        golden = torch.tensor([math.exp(float(v)) for v in x], dtype=torch.float32)
        torch.testing.assert_close(reference_exp(x), golden, rtol=0, atol=0)
    expected = reference_exp(center)
    assert expected.item() == 0.7187499403953552
    assert hif8(expected, scale=1.0).item() == 0.6875
    print("CPU exp rounding at HiF8 midpoint PASS", flush=True)


@triton.jit
def exp_quant_kernel(X, Y, N: tl.constexpr, S: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i, i < N, 0)
    tl.store(Y + i, opt._hif8_probability(opt._exp_for_hif8(x), S), i < N)


def probability_exp_boundaries():
    generator = torch.Generator().manual_seed(81)
    for scale in (0.5, 1.0, 8.0, 16.0):
        points = [math.log(2**-23 * scale)]
        for exponent in range(-22, 2):
            magnitude = abs(exponent)
            bits = 3 if magnitude <= 3 else 2 if magnitude <= 7 else 1 if magnitude <= 15 else 0
            for mantissa in range(2**bits, 2 ** (bits + 1)):
                midpoint = (mantissa + 0.5) * 2 ** (exponent - bits) * scale
                if midpoint < 1:
                    points.append(math.log(midpoint))
        # Concrete counterexamples found in the 4096-token prefill matrix.
        points.extend((-0.33024173974990845, 0.7080373764038086 - 1.9224815368652344))
        base = torch.tensor(points, dtype=torch.float32)
        values = [base]
        low = high = base
        for _ in range(8):
            low = torch.nextafter(low, torch.full_like(low, -float("inf")))
            high = torch.nextafter(high, torch.zeros_like(high))
            values.extend((low, high))
        x = torch.cat(
            (*values, -torch.rand(1048576, generator=generator) * 24, torch.tensor([0.0, -80.0, -81.0, -100.0, -1e30]))
        )
        actual = torch.empty_like(x, device="npu")
        exp_quant_kernel[(triton.cdiv(x.numel(), 1024),)](x.npu(), actual, x.numel(), scale)
        torch.testing.assert_close(actual.cpu(), hif8(reference_exp(x), scale=scale), rtol=0, atol=0)
        print("exp -> HiF8 midpoint neighborhoods", scale, "PASS", flush=True)


def bf16_quant_boundaries():
    values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    values = values[torch.isfinite(values)].contiguous()
    source = values.npu()
    out = torch.empty_like(source)
    for scale in (1.0, 8.0):
        bf16_quant_kernel[(28,)](source, out, values.numel(), scale)
        torch.testing.assert_close(out.cpu(), hif8(values, scale=scale), rtol=0, atol=0)
        print("all finite BF16 quant", scale, "PASS", flush=True)


def adaptive_splits():
    for ratio in (4, 128):
        for batch in (1, 2, 4, 8, 16, 32):
            data, _ = make_case(ratio, 32768, 1, batch, 309 + batch)
            bn = opt.select_block_n(batch)
            tiles = (128 + (512 if ratio == 4 else 256)) // bn
            cores = opt.driver.active.utils.get_device_properties(0)["num_aicore"]
            bm = opt.select_heads_per_program(batch, 64, cores, tiles, 64 if bn <= 64 else 32)
            splits = opt.select_kv_splits(batch, 64, bm, cores, tiles)
            fn = lambda data=data: opt.kv_quant_sparse_attn_triton_decode(**data)
            actual = fn()
            expected = oracle(data, list(range(batch)), bn, splits=splits)
            result = metrics(actual.cpu(), expected)
            assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = fn()
            data["seqused_kv"].sub_(1)
            data["q"].mul_(0.5)
            if ratio == 4:
                data["cmp_sparse_indices"][:, ::3] = -1
            graph.replay()
            torch.npu.synchronize()
            expected = oracle(data, list(range(batch)), bn, splits=splits)
            result = metrics(captured.cpu(), expected)
            assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
            print("adaptive + replay", ratio, batch, bm, splits, result, flush=True)


def quant_boundaries():
    points = []
    for exponent in range(-25, 18):
        mb = (
            3
            if abs(max(-22, min(15, exponent))) <= 3
            else 2
            if abs(max(-22, min(15, exponent))) <= 7
            else 1
            if abs(max(-22, min(15, exponent))) <= 15
            else 0
        )
        step = 2.0 ** (max(-22, min(15, exponent)) - mb)
        for j in range(1, 17):
            points.extend([j * step, (j + 0.5) * step])
    x = torch.tensor(points + [0, 1e-40, 1e-30, 32768, 65536], dtype=torch.float32)
    x = torch.cat([x, torch.nextafter(x, torch.full_like(x, float("inf"))), torch.nextafter(x, torch.zeros_like(x))])
    x = torch.cat([x, -x, torch.randn(65536) * 4])
    for scale in (0.5, 1.0, 8.0):
        source = x.npu()
        out = torch.empty_like(source)
        quant_kernel[(triton.cdiv(x.numel(), 1024),)](source, out, x.numel(), scale)
        torch.testing.assert_close(out.cpu(), hif8(x, scale=scale), rtol=0, atol=0)
        print("quant boundaries", scale, "PASS", flush=True)
    probability = torch.cat((x[(x >= 0) & (x <= 1)], torch.rand(65536)))
    source = probability.npu()
    out = torch.empty_like(source)
    for scale in (0.5, 1.0, 8.0, 16.0):
        quant_kernel[(triton.cdiv(source.numel(), 1024),)](source, out, source.numel(), scale, True)
        torch.testing.assert_close(out.cpu(), hif8(probability, scale=scale), rtol=0, atol=0)
        print("probability quant boundaries", scale, "PASS", flush=True)


def validate(data, bn=64, bm=8, p=True, kv=True):
    data["kv_hif8"] = kv
    fn = lambda: opt.kv_quant_sparse_attn_triton_decode(
        **data, block_n=bn, heads_per_program=bm, enable_hif8=p, split_kv=1
    )
    actual = fn()
    reference = oracle(data, list(range(data["q"].shape[0])), bn, p, kv)
    result = metrics(actual.cpu(), reference)
    assert torch.isfinite(actual).all()
    assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
    return fn, result


def poison_unused_rows(data):
    lengths = data["seqused_kv"].cpu().tolist()
    for key, btkey, ratio in (("ori_kv", "ori_block_table", 1), ("cmp_kv", "cmp_block_table", data["cmp_ratio"])):
        table = data[btkey].cpu().long()
        rows = []
        for batch, length in enumerate(lengths):
            logical = torch.arange(length // ratio, table.shape[1] * 128)
            rows.append(table[batch, logical // 128] * 128 + logical % 128)
        rows = torch.cat(rows).npu()
        data[key].view(torch.uint8).view(-1, 640)[rows] = 255


def empty_padded_replay():
    for ratio in (1, 4, 128):
        for p, kv in ((False, False), (True, True), (True, False), (False, True)):
            data, _ = make_case(ratio, 32768, 1, 2, 122, pseudo_quant=p or kv)
            data["kv_hif8"] = kv
            fn = lambda data=data, p=p: opt.kv_quant_sparse_attn_triton_decode(**data, enable_hif8=p)
            fn()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = fn()
            data["seqused_kv"].zero_()
            data["ori_kv"].view(torch.uint8).fill_(255)
            if data["cmp_kv"] is not None:
                data["cmp_kv"].view(torch.uint8).fill_(255)
            if ratio == 4:
                data["cmp_sparse_indices"].fill_(-1)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(captured.cpu(), torch.zeros_like(captured.cpu()), rtol=0, atol=0)
            print("zero-length padded replay", ratio, p, kv, "PASS", flush=True)


def boundary_and_prefill_regressions():
    for ratio in (4, 128):
        for length in (3, 127, 128, 129, 65535, 65536):
            data, cu = make_case(ratio, length, 2, 2, 281 + length)
            if ratio == 128:
                data["max_cmp_tokens"] = max(1, length // 128)
            if ratio == 4:
                # Unsorted, holes, future positions: all must obey the same causal mask.
                data["cmp_sparse_indices"] = data["cmp_sparse_indices"].flip(-1).contiguous()
                data["cmp_sparse_indices"][:, ::7] = -1
                data["cmp_sparse_indices"][:, 1] = length // 4 + 3
            for p, kv in ((True, True), (False, True), (True, False), (False, False)):
                fn, result = validate(data, p=p, kv=kv)
                print("decode", ratio, length, p, kv, result, flush=True)
            # Replay after changing dynamic lengths and indices, no recapture.
            data["kv_hif8"] = True
            fn, _ = validate(data)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = fn()
            data["seqused_kv"].sub_(1)
            data["q"].mul_(0.5)
            data["cmp_kv"].view(torch.uint8)[..., :576].zero_()
            if ratio == 4:
                data["cmp_sparse_indices"][:, ::3] = -1
            graph.replay()
            torch.npu.synchronize()
            reference = oracle(data, list(range(data["q"].shape[0])), 64)
            result = metrics(captured.cpu(), reference)
            assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
            print("dynamic replay", ratio, length, "PASS", flush=True)
    for ratio in (4, 128):
        data, cu = make_case(ratio, 257, 129, 2, 18)
        poison_unused_rows(data)
        fn, result = validate(data, bn=128, bm=32)
        print("prefill append", ratio, result, flush=True)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = fn()
        data["seqused_kv"].sub_(1)
        if ratio == 4:
            data["cmp_sparse_indices"][:, ::5] = -1
        graph.replay()
        torch.npu.synchronize()
        reference = oracle(data, list(range(data["q"].shape[0])), 128)
        result = metrics(captured.cpu(), reference)
        assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
        print("prefill dynamic replay", ratio, "PASS", flush=True)


def swa_service_shapes():
    """SWA-only small graph captures must compile without UB overflow."""
    for batch, queries in ((1, 1), (1, 2), (2, 1), (4, 1), (8, 1)):
        data, _ = make_case(1, 257, queries, batch, 881)
        data["max_cmp_tokens"] = 0
        fn = lambda data=data: opt.kv_quant_sparse_attn_triton_decode(**data)
        actual = fn()
        expected = oracle(data, list(range(batch * queries)), 64)
        result = metrics(actual.cpu(), expected)
        assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = fn()
        data["seqused_kv"].sub_(1)
        data["q"].mul_(0.5)
        graph.replay()
        torch.npu.synchronize()
        expected = oracle(data, list(range(batch * queries)), 64)
        result = metrics(captured.cpu(), expected)
        assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
        print("SWA service capture", batch, queries, result, flush=True)


def packed_cache_contracts():
    data, _ = make_case(4, 257, 2, 2, 613)
    invalid = (
        {"ori_kv": torch.zeros(1, 128, 1, 512, dtype=torch.bfloat16, device="npu")},
        {"cmp_kv": torch.zeros(1, 128, 1, 512, dtype=torch.bfloat16, device="npu")},
        {"ori_kv": torch.zeros(1, 128, 1, 640, dtype=torch.bfloat16, device="npu")},
        {"ori_kv": torch.zeros(1, 128, 1, 640, dtype=torch.float32, device="npu")},
        {"ori_kv": torch.zeros(1, 128, 1, 512, dtype=torch.uint8, device="npu")},
        {"ori_kv": data["ori_kv"][..., ::2]},
        {"cmp_kv": None},
        {"cmp_sparse_indices": None},
        {"cmp_sparse_indices": data["cmp_sparse_indices"][:, None, :]},
        {"tokens_per_seq": 1},
        {"cmp_ratio": 2},
        {"ori_block_size": 64},
        {"ori_window_size": 64},
        {"heads_per_program": 3},
        {"split_kv": 0},
        {"hif8_scale": 0},
        {"swa_kv_hif8_scale": float("nan")},
        {"cmp_kv_hif8_scale": float("inf")},
        {"out": torch.empty_like(data["q"], dtype=torch.float32)},
    )
    for changes in invalid:
        try:
            opt.kv_quant_sparse_attn_triton_decode(**(data | changes))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid contract accepted: {tuple(changes)}")
    expected = opt.kv_quant_sparse_attn_triton_decode(**data).cpu()
    for dtype in (torch.uint8, torch.int8, torch.float8_e4m3fn):
        candidate = data | {key: data[key].view(dtype) for key in ("ori_kv", "cmp_kv")}
        actual = opt.kv_quant_sparse_attn_triton_decode(**candidate).cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("packed contracts", len(invalid), "rejections and 3 byte-storage views PASS", flush=True)


def tile_split_and_head_tails():
    for ratio in (4, 128):
        for bn, bm, heads, splits in ((32, 8, 7, 1), (64, 16, 17, 2), (128, 32, 63, 3), (64, 64, 65, 1)):
            data, _ = make_case(ratio, 4097, 1, 1, 561)
            data["q"] = torch.randn(1, heads, 512, dtype=torch.bfloat16, device="npu")
            data["sinks"] = torch.linspace(-2, 2, heads, device="npu")
            for p, kv in ((False, False), (True, True), (True, False), (False, True)):
                data["kv_hif8"] = kv
                actual = opt.kv_quant_sparse_attn_triton_decode(
                    **data,
                    block_n=bn,
                    heads_per_program=bm,
                    split_kv=splits,
                    enable_hif8=p,
                )
                expected = oracle(data, [0], bn, p, kv, splits)
                result = metrics(actual.cpu(), expected)
                assert result["rel_rms"] < 0.001 and result["mae"] < 0.001, result
                print("tile/split/head tail", ratio, bn, bm, heads, splits, p, kv, result, flush=True)


def independent_scale_regressions():
    for ratio in (1, 4, 128):
        data, _ = make_case(ratio, 1025, 2, 2, 736)
        for p_scale, swa_scale, cmp_scale in ((0.5, 4.0, 2.0), (8.0, 1.0, 8.0)):
            data.update(hif8_scale=p_scale, swa_kv_hif8_scale=swa_scale, cmp_kv_hif8_scale=cmp_scale)
            for p, kv in ((True, True), (False, True), (True, False), (False, False)):
                _, result = validate(data, p=p, kv=kv)
                print("independent scales", ratio, p_scale, swa_scale, cmp_scale, p, kv, result, flush=True)


def main():
    torch.npu.set_device(0)
    torch.set_num_threads(8)
    reference_exp_boundaries()
    probability_exp_boundaries()
    packed_cache_contracts()
    independent_scale_regressions()
    tile_split_and_head_tails()
    quant_boundaries()
    bf16_quant_boundaries()
    swa_service_shapes()
    adaptive_splits()
    empty_padded_replay()
    boundary_and_prefill_regressions()
    print("ALL REGRESSIONS PASSED", flush=True)


def test_single_pass_hif8_regressions():
    main()


if __name__ == "__main__":
    test_single_pass_hif8_regressions()
