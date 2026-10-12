# SPDX-License-Identifier: Apache-2.0
"""Single-pass online HiF8 DSV4 attention (standalone experimental backend).

Order is SWA, then compressed entries in indexer order, in fixed KV tiles.
Small batches split this ordered list into contiguous partitions and merge
FP32 partial outputs/maxima/denominators. The sink belongs to partition zero.
Each partition uses its own online maximum: partitioning and BN both affect
P rounding. Set split_kv=1 for the unsplit online reference.
P is rounded BEFORE both sum(P) and PV. Earlier contributions are rescaled,
not requantized, when the running maximum changes. This intentionally differs
from the global-max/two-pass reference. DSA dispatch uses this backend when
the corresponding additional-config Triton switch is enabled.

KV page lookup, MXFP8 dequantization and HiF8 rounding execute inside the
attention kernel. No KV or metadata workspace is allocated. Each head group
shares its on-chip KV tile; groups are chosen from the current query count.
Only attention partial results (not KV) use global scratch when splitting.
Q is pre-rounded by caller. Only packed MXFP8 caches are accepted.
"""

import math

import torch
import triton
import triton.extension.buffer.language as bl
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.runtime import driver


@triton.jit
def _exp_for_hif8(x):
    # A one-ULP exp error can cross a HiF8 midpoint and change P by a
    # full quantization step. Reduce to [-ln(2)/2, ln(2)/2], evaluate
    # exp with a degree-10 polynomial, and compensate the final 1+r sum.
    # The split ln(2) preserves the low residual of range reduction.
    # Below -80 retain the native underflow path; ordinary HiF8 scales
    # already quantize those probabilities to zero.
    z = tl.maximum(x, -80.0)
    n = tl.floor(z * 1.4426950408889634 + 0.5)
    r0 = z - n * 0.693145751953125
    r = tl.fma(-n, 1.4286068203094172e-6, r0)
    low = tl.fma(-n, 1.4286068203094172e-6, r0 - r)
    p = tl.full(x.shape, 1.0 / 3628800.0, tl.float32)
    p = tl.fma(p, r, 1.0 / 362880.0)
    p = tl.fma(p, r, 1.0 / 40320.0)
    p = tl.fma(p, r, 1.0 / 5040.0)
    p = tl.fma(p, r, 1.0 / 720.0)
    p = tl.fma(p, r, 1.0 / 120.0)
    p = tl.fma(p, r, 1.0 / 24.0)
    p = tl.fma(p, r, 1.0 / 6.0)
    p = tl.fma(p, r, 0.5)
    corr = (r * r) * p
    s = 1.0 + r
    residual = (1.0 - s) + r
    tail = residual + tl.fma(low, 1.0 + r + corr, corr)
    y = (s + tail) * ((n.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)
    return tl.where(x >= -80.0, y, tl.exp(x))


@triton.jit
def _hif8_quant(x, scale):
    value = x / scale
    ax = tl.abs(value)
    # IEEE FP32 exponent gives floor(log2(abs(x))) exactly for normals.
    # Subnormals/zero all lie below the clamped HiF8 exponent range.
    exponent = ((ax.to(tl.int32, bitcast=True) >> 23) & 255) - 127
    ae = tl.abs(exponent)
    half = tl.where(ae <= 3, 524288, tl.where(ae <= 7, 1048576, tl.where(ae <= 15, 2097152, 4194304)))
    bits = ax.to(tl.int32, bitcast=True)
    rounded = ((bits + half) & (-2 * half)).to(tl.float32, bitcast=True)
    tiny = tl.floor(ax * 4194304.0 + 0.5) * 0.0000002384185791015625
    rounded = tl.minimum(tl.where(exponent < -22, tiny, rounded), 32768.0)
    return tl.where(value < 0, -rounded, rounded) * scale


@triton.jit
def _hif8_probability(p, scale):
    # exp(score - running_max) is nonnegative and <=1. For scale>=1,
    # omit sign/abs/saturation temporaries to keep large P tiles within UB.
    if scale >= 1.0:
        value = p / scale # value依旧在 (0, 1] 内
        bits = value.to(tl.int32, bitcast=True) # 按bit位解释成 32 int的值
        exponent = (bits >> 23) - 127 # 计算原本的exp部分，因为fp32 e8m23 ，exp部分是8位，所以去掉尾部的23位，只保留指数
        ## hif8 根据exp大小选择对应的尾数位数 https://hifloat.gccorg.com/docs/en/hifloat8/white_paper/ascend_hifloat8_format_for_deep_learning.html
        ## 指数为0，dot标注位为4bit，指数位数0，尾数位数 = 8-1-4-0 = 3，还有一个符号位
        ## 指数在 ±1，dot标注位为3bit，指数1bit，尾数位数 = 8−1−3−1 = 3
        ## 指数在 ±[2,3]，dot标注位为2bit，指数2bit，尾数位数 = 8−1−2−2 = 3
        ## 指数在 ±[4,7]，dot标注位为2bit，指数3bit，尾数位数 = 8−1−2−3 = 2
        ## 指数在 ±[8,15]，dot标注位为2bit，指数4bit，尾数位数 = 8−1−2−4 = 1
        ## 1,3,7,15为边界，因为是2^1, 2^2, 2^3, 2^4 的边界
        ## 对于指数小于 -15 且大于 -22 的情况，{-16, -17, -18, -19, -20, -21, -22}，DML 编码，这部分尾数位数为0
        ## 这里的指数都是指指数位数的整数表示数值
        ## 524288  = 2^19
        ## 1048576  = 2^20
        ## 2097152  = 2^21
        ## 4194304  = 2^22
        ## half用于清除多余的尾数，例如对于exp 大于 -3，有3bit尾数，所以float32有23位尾数，要清除掉末尾20位，这里half用于进位，所以是2^19
        ## 下面只考虑exp <= 0，因为value<=1
        half = tl.where(
            exponent >= -3, 524288, tl.where(exponent >= -7, 1048576, tl.where(exponent >= -15, 2097152, 4194304))
        )
        # (bits + half) 就是加半个量化间隔，实现舍入
        # (-2 * half) 就是形成 1111.. 0000.. 的数据，通过 & 把末尾的尾数舍弃掉
        rounded = ((bits + half) & (-2 * half)).to(tl.float32, bitcast=True)
        ## 0.0000002384185791015625 就是 2^-22 ，对于[2^-23, 2^-22) 的数，也舍入到2^-22，而小于2^-23的数，舍入到0
        tiny = tl.floor(value * 4194304.0 + 0.5) * 0.0000002384185791015625
        return tl.where(exponent < -22, tiny, rounded) * scale
    else:
        return _hif8_quant(p, scale)


@triton.jit
def _hif8_bf16(x, scale):
    # Fast rounding of dequantized MXFP8 values, not a BF16-cache code path.
    ## bf16到hif8的伪量化，不需要fp32
    value = (x / scale).to(tl.bfloat16)
    bits = value.to(tl.uint16, bitcast=True).to(tl.int32)
    ax = bits & 32767 ## 去掉符号位，取绝对值
    exponent = (ax >> 7) - 127
    ae = tl.abs(exponent)
    half = tl.where(ae <= 3, 8, tl.where(ae <= 7, 16, tl.where(ae <= 15, 32, 64)))
    normal = (ax + half) & (-2 * half)
    tiny = tl.where(ax >= 13312, 13440, 0)
    rounded = tl.minimum(tl.where(exponent < -22, tiny, normal), 18176) ## 18176 = 0x4700，对应bf16的2^15，hif8的最大值
    # (bits & 32768) 取回原本的符号位，然后 | rounded 拼回符号位
    return ((bits & 32768) | rounded).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * scale


@triton.jit
def _rows(
    OBT,
    CBT,
    IDX,
    seq,
    qi,
    pos,
    j,
    IS_SWA,
    OBT_S: tl.constexpr,
    CBT_S: tl.constexpr,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
):
    if IS_SWA:
        logical = tl.maximum(0, pos - 127) + j
        valid = logical <= pos
        page = logical // 128
        block = tl.load(OBT + seq * OBT_S + page, valid, 0).to(tl.int32)
    else:
        ci = j - 128
        if RATIO == 4:
            logical = tl.load(IDX + qi * TOPK + ci, (ci >= 0) & (ci < TOPK), -1).to(tl.int32)
        else:
            logical = ci
        valid = (logical >= 0) & (logical < (pos + 1) // RATIO)
        logical = tl.maximum(logical, 0)
        page = logical // 128
        block = tl.load(CBT + seq * CBT_S + page, valid, 0).to(tl.int32)
    return tl.where(valid, block * 128 + logical - page * 128, 0), valid


@triton.jit(do_not_specialize=["T", "B"])
def _dsa_decode_kernel(
    Q, # [T, H, 512] query
    ON, # swa cache nope，按 FP8 E4M3 解释， 每个token包含448维的 nope 数据，kernel 还从该数据指针之后的偏移 448 处读取 MXFP8 scale。
    OR, # swa cache rope，SWA cache 的 RoPE 数据视图，每个 token 为 64 维 BF16，使用 RS 跨越到下一个 token。
    CN, # compressed cache 的 NoPE 数据及 MXFP8 scale，和 ON 布局相同
    CR, # compressed cache 的 64 维 BF16 RoPE 数据。布局和 OR 相同。
    OBT, # SWA block table，形状 [B, swa_page_capacity]。OBT[seq, logical_page] 给出对应的物理 block 编号。每个 block 包含 128 个 token 槽位。
    CBT, # compressed block table，形状 [B, cmp_page_capacity]。将 compressed token 的逻辑页映射到物理 block。
    IDX, # C4 稀疏索引，形状 [T, TOPK]。 IDX[qi, k] 是第 qi 个 query 选中的第 k 个 compressed token 的逻辑编号，不是原始 token 编号，也不是物理 cache 地址。仅 RATIO == 4 时使用；负索引会被视为无效。
    LENS, #  每个请求当前的原始 KV 序列长度，形状 [B]。用于确定 query 的绝对位置、SWA 可见范围及有效压缩 token 数。不是压缩后的长度。
    CU, # prefill query 的累积长度，形状 [B + 1]。例如各请求本次 query 长度为 [3, 2]，则 CU = [0, 3, 5]。用于从全局 query 编号 qi 找到所属请求及位置。PREFILL == False 时不读取。
    SINK, # 每个 query head 的 sink logit，形状 [H]。贡献 softmax 分母，不贡献 PV 分子，也不与 Q 相乘。split-KV 时仅第 0 个分区计入。
    OUT, #  BF16 输出，形状 [T, H, 512]。 SPLITS == 1 时由本 kernel 直接写入。 SPLITS > 1 时由后续 _merge kernel 写入。
    PARTIAL, # split-KV 的 FP32 中间结果，形状 [T, SPLITS, H, 514]。 [0:512]：未归一化的加权 KV 累积结果 acc。[512]  ：该分区的 running max，m。  [513]  ：该分区的分母，denom。仅 SPLITS > 1 时使用；不是 KV 反量化 workspace
    T, # 本次所有请求的 query token 总数，即 Q.shape[0]。 decode：T = B * TPS。prefill：T = 各请求本次 query 长度之和。 运行时参数，不按数值特化。
    H: tl.constexpr, #  query head 数，即 Q.shape[1]。KV 在这些 query head 之间共享，不是 H 份独立 KV。
    B, # 本次 batch 的请求数，即 LENS.numel()。 prefill 用它遍历 CU，确定 query 所属请求。 运行时参数，不按数值特化。
    TPS: tl.constexpr,  # decode 模式中，每个请求本次参与计算的 query token 数。普通 decode 通常为 1，MTP/验证阶段可能大于 1。 PREFILL == True 时不用于位置计算。
    PREFILL: tl.constexpr, # 是否使用 prefill 的变长 query 布局。True ：通过 CU 定位请求和 query 位置。 False：通过 qi // TPS 和 qi % TPS 定位。
    N: tl.constexpr,  # 每个 query 遍历的 KV 候选槽位总上界，包含补齐槽位。N = 128 + ceil_div(compressed_slots, BN) * BN。前 128 个槽位对应 SWA，之后对应 compressed。RATIO == 1  ：0，RATIO == 4  ：TOPK，RATIO == 128：调用方传入的 max_cmp_tokens 上界，N 不是原始上下文长度，也不是每个 query 的实际有效 KV 数。
    RATIO: tl.constexpr, # KV 压缩率，支持 1、4、128。1  ：仅 SWA。 4  ：SWA + IDX 选出的稀疏 compressed KV。128：SWA + 顺序遍历的 compressed KV。有效压缩 token 数按 (pos + 1) // RATIO 判断。
    TOPK: tl.constexpr, # C4 每个 query 的稀疏索引槽位数，即 IDX.shape[-1]。包含可能无效的槽位，不一定全部参与注意力。非 C4 模式不使用。
    OBT_S: tl.constexpr, #  OBT 相邻请求行之间的跨度，单位为 OBT 元素。即 ori_block_table.stride(0)。
    CBT_S: tl.constexpr,   # CBT 相邻请求行之间的跨度，单位为 CBT 元素。即 cmp_block_table.stride(0)。
    NS: tl.constexpr, # NoPE 视图中相邻物理 token 行的跨度，单位为 FP8 元素。 ON、CN 都使用它。 当前 packed cache 每个 token 占 640 字节，因此 NS = 640。
    RS: tl.constexpr,  # RoPE 视图中相邻物理 token 行的跨度，单位为 BF16 元素。OR、CR 都使用它。当前每个 token 占 640 字节，因此 RS = 320。注意：不是 64；64 只是 RoPE 数据的维度。
    KV_HIF8: tl.constexpr, # 是否对读取、反量化后的 KV 再做 HiF8 伪量化。同时作用于 SWA/compressed，以及 NoPE/RoPE 两部分。False 时仍然进行必要的 MXFP8 反量化。
    SW_SCALE: tl.constexpr, # SWA KV 的 HiF8 伪量化 scale。计算形式：HiF8_round(value / SW_SCALE) * SW_SCALE。不是 cache 中存储的 MXFP8 scale。
    CMP_SCALE: tl.constexpr, # compressed KV 的 HiF8 伪量化 scale。计算形式：HiF8_round(value / CMP_SCALE) * CMP_SCALE。
    SM: tl.constexpr,  # QK 的 softmax 缩放系数，即调用方传入的 softmax_scale。 score = dot(Q, KV.T) * SM。 kernel 不自行推导其取值。
    P_HIF8: tl.constexpr,  # 是否对 softmax 的中间指数权重 P 做 HiF8 伪量化。这里的 P = exp(score - 当前 running max)，尚未归一化。与 KV_HIF8 独立。
    P_SCALE: tl.constexpr,  # P 的 HiF8 伪量化 scale。计算形式：HiF8_round(P / P_SCALE) * P_SCALE。 P_HIF8 == False 时不使用。
    SPLITS: tl.constexpr,  # 每个 query/head 组的 KV tile 范围分成多少个分区。 1 ：直接写 OUT，不需要分区合并。>1：各分区写 PARTIAL，再调用 _merge 合并。
    BM: tl.constexpr,  # 一个逻辑任务处理的 query head 数，即 heads_per_program。 head 组数 = ceil_div(H, BM)。Cube 实际 head 行数 TM = max(16, BM)，不足部分补零。这里 M 轴对应 head，不是多个 query token。
    BN: tl.constexpr, # 一次 tile 循环处理的 KV token 槽位数，即 block_n。当前支持 32、64、128。 QK tile 形状为 [max(16, BM), BN]。它是计算分块大小，与 cache 页大小 128 是不同概念。
):
    TM: tl.constexpr = 16 if BM < 16 else BM
    HM: tl.constexpr = TM // 2
    HN: tl.constexpr = BN // 2
    groups: tl.constexpr = triton.cdiv(H, BM)
    # T varies between batches; keep task bounds dynamic in both CV scopes.
    tasks = T * groups * SPLITS
    start = tl.program_id(0) * tasks // tl.num_programs(0)
    end = (tl.program_id(0) + 1) * tasks // tl.num_programs(0)
    vl1 = bl.alloc(tl.bfloat16, [32, BN // 16, 16, 16], al.ascend_address_space.L1) ## value 在 cube单元l1缓存上的存储位置
    pl1 = bl.alloc(tl.bfloat16, [BN // 16, TM // 16, 16, 16], al.ascend_address_space.L1) ## prob 在 cube单元l1缓存上的存储位置
    score_ub = bl.alloc(tl.float32, [HM, BN], al.ascend_address_space.UB) ## score = QK，在vector单元的ub上的存储
    pv_ub = bl.alloc(tl.float32, [HM, 512], al.ascend_address_space.UB) ## PV，在vector单元的ub上的存储
    with al.scope(core_mode="vector"):
        vid = al.sub_vec_id().to(tl.int32)
        for task in range(start, end):
            split = task - task // SPLITS * SPLITS
            head_task = task // SPLITS
            qi = head_task // groups
            group = head_task - qi * groups
            if PREFILL:
                seq = tl.full((), 0, tl.int32)
                for b in range(B):
                    seq += (qi >= tl.load(CU + b + 1).to(tl.int32)).to(tl.int32)
                qend = tl.load(CU + seq + 1).to(tl.int32) ## 序列在当前batch的结束位置
                pos = tl.load(LENS + seq).to(tl.int32) - qend + qi ## 计算实际当前q所在context中的位置
            else:
                seq = qi // TPS
                pos = tl.load(LENS + seq).to(tl.int32) - TPS + qi - seq * TPS
            hi = vid * HM + tl.arange(0, HM)
            h = group * BM + hi
            d = tl.arange(0, 512)
            m = tl.load(SINK + h, (hi < BM) & (h < H), 0).to(tl.float32)
            m = tl.where(split == 0, m, -1.0e30)
            denom = tl.full((HM,), 1.0, tl.float32) * (split == 0)
            acc = tl.full((HM, 512), 0.0, tl.float32)
            for tile in range(split * triton.cdiv(N, BN) // SPLITS, (split + 1) * triton.cdiv(N, BN) // SPLITS):
                is_swa = tile < 128 // BN # swa是128个
                j = tile * BN + vid * HN + tl.arange(0, HN)
                row, valid = _rows(OBT, CBT, IDX, seq, qi, pos, j, is_swa, OBT_S, CBT_S, RATIO, TOPK)
                # Load one 64-dimension segment at a time so raw packed KV
                # does not occupy UB throughout the more accurate P exp path.
                if is_swa:
                    raw_scale = tl.load(ON + row[:, None] * NS + 448 + tl.arange(0, 8)[None, :])
                else:
                    raw_scale = tl.load(CN + row[:, None] * NS + 448 + tl.arange(0, 8)[None, :])
                for g in tl.static_range(8): ## 8次循环，因为512个元素，每次加载64，最后一次是rope
                    if g == 7:
                        if is_swa:
                            segment_f32 = tl.load(OR + row[:, None] * RS + tl.arange(0, 64)[None, :]).to(tl.float32)
                        else:
                            segment_f32 = tl.load(CR + row[:, None] * RS + tl.arange(0, 64)[None, :]).to(tl.float32)
                        value = segment_f32
                    else:
                        if is_swa:
                            segment_f32 = tl.load(ON + row[:, None] * NS + g * 64 + tl.arange(0, 64)[None, :]).to(
                                tl.float32
                            )
                        else:
                            segment_f32 = tl.load(CN + row[:, None] * NS + g * 64 + tl.arange(0, 64)[None, :]).to(
                                tl.float32
                            )
                        value = segment_f32
                        sf = al.extract_slice(raw_scale, [0, g], [HN, 1], [1, 1])
                        scale = (sf.to(tl.uint8, bitcast=True).to(tl.int32) << 23).to(tl.float32, bitcast=True)
                        value = (value * scale).to(tl.bfloat16).to(tl.float32) ## mxfp8的反量化
                    if is_swa:
                        if KV_HIF8:
                            if SW_SCALE == 1.0 or SW_SCALE == 8.0:
                                value = _hif8_bf16(value, SW_SCALE) ## 快速hif8伪量化
                            else:
                                value = _hif8_quant(value, SW_SCALE)
                    else:
                        if KV_HIF8:
                            if CMP_SCALE == 1.0 or CMP_SCALE == 8.0:
                                value = _hif8_bf16(value, CMP_SCALE)
                            else:
                                value = _hif8_quant(value, CMP_SCALE)
                    value = tl.where(valid[:, None], value, 0.0).to(tl.bfloat16)
                    nz = value.reshape(HN, 4, 16).permute(1, 0, 2).reshape(4, HN // 16, 16, 16)
                    sub = bl.subview(vl1, [g * 4, vid * (HN // 16), 0, 0], [4, HN // 16, 16, 16], [1, 1, 1, 1])
                    al.copy(bl.to_buffer(nz, al.ascend_address_space.UB), sub) ## 算好的value拷贝到value的l1缓存位置
                al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                unused, full_valid = _rows(
                    OBT, CBT, IDX, seq, qi, pos, tile * BN + tl.arange(0, BN), is_swa, OBT_S, CBT_S, RATIO, TOPK
                )
                score = bl.to_tensor(score_ub) * SM
                score = tl.where(full_valid[None, :], score, -1.0e30)
                next_m = tl.maximum(m, tl.max(score, 1))
                prob = tl.exp(score - next_m[:, None]) # 提升量化精度的exp _exp_for_hif8(score - next_m[:, None]) if P_HIF8 else tl.exp(score - next_m[:, None])
                if P_HIF8:
                    prob = _hif8_probability(prob, P_SCALE) # p 的hif8伪量化
                prob = tl.where(full_valid[None, :], prob, 0.0)
                alpha = tl.exp(m - next_m)
                denom = denom * alpha + tl.sum(prob, 1)
                p = prob.to(tl.bfloat16)
                if HM < 16:
                    nzp = p.reshape(HM, BN // 16, 16).permute(1, 0, 2).reshape(BN // 16, 1, HM, 16)
                    psub = bl.subview(pl1, [0, 0, vid * HM, 0], [BN // 16, 1, HM, 16], [1, 1, 1, 1])
                else:
                    nzp = p.reshape(HM, BN // 16, 16).permute(1, 0, 2).reshape(BN // 16, HM // 16, 16, 16)
                    psub = bl.subview(pl1, [0, vid * (HM // 16), 0, 0], [BN // 16, HM // 16, 16, 16], [1, 1, 1, 1])
                al.copy(bl.to_buffer(nzp, al.ascend_address_space.UB), psub)
                al.sync_block_set("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                al.sync_block_wait("cube", "vector", 3, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                acc = acc * alpha[:, None] + bl.to_tensor(pv_ub)
                m = next_m
            if SPLITS == 1:
                tl.store(
                    OUT + (qi * H + h[:, None]) * 512 + d[None, :],
                    (acc / denom[:, None]).to(tl.bfloat16),
                    ((hi < BM) & (h < H))[:, None],
                )
            else:
                base = ((qi * SPLITS + split) * H + h) * 514
                mask = (hi < BM) & (h < H)
                tl.store(PARTIAL + base[:, None] + d[None, :], acc, mask[:, None])
                tl.store(PARTIAL + base + 512, m, mask)
                tl.store(PARTIAL + base + 513, denom, mask)
    with al.scope(core_mode="cube"):
        for task in range(start, end):
            split = task - task // SPLITS * SPLITS
            head_task = task // SPLITS
            qi = head_task // groups
            group = head_task - qi * groups
            hi = tl.arange(0, TM)
            h = group * BM + hi
            d = tl.arange(0, 512)
            q = tl.load(Q + (qi * H + h[:, None]) * 512 + d[None, :], ((hi < BM) & (h < H))[:, None], 0)
            for tile in range(split * triton.cdiv(N, BN) // SPLITS, (split + 1) * triton.cdiv(N, BN) // SPLITS):
                al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                v = bl.to_tensor(vl1, target_shape=[BN, 512])
                score = tl.dot(q, tl.trans(v))
                al.fixpipe(score, score_ub, al.FixpipeDMAMode.NZ2ND, al.FixpipeDualDstMode.ROW_SPLIT)
                al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                al.sync_block_wait("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                p = bl.to_tensor(pl1, target_shape=[TM, BN])
                pv = tl.dot(p, v)
                al.fixpipe(pv, pv_ub, al.FixpipeDMAMode.NZ2ND, al.FixpipeDualDstMode.ROW_SPLIT)
                al.sync_block_set("cube", "vector", 3, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)


@triton.jit(do_not_specialize=["T"])
def _merge(PARTIAL, OUT, T, H: tl.constexpr, SPLITS: tl.constexpr, BS: tl.constexpr):
    start = tl.program_id(0) * (T * H) // tl.num_programs(0)
    end = (tl.program_id(0) + 1) * (T * H) // tl.num_programs(0)
    s = tl.arange(0, BS)
    d = tl.arange(0, 512)
    for task in range(start, end):
        qi = task // H
        h = task - qi * H
        base = ((qi * SPLITS + s) * H + h) * 514
        m = tl.load(PARTIAL + base + 512, s < SPLITS, -1.0e30)
        den = tl.load(PARTIAL + base + 513, s < SPLITS, 0)
        alpha = tl.exp(m - tl.max(m, 0))
        acc = tl.load(PARTIAL + base[:, None] + d[None, :], (s < SPLITS)[:, None], 0)
        value = tl.sum(acc * alpha[:, None], 0) / tl.sum(den * alpha, 0)
        tl.store(OUT + task * 512 + d, value.to(tl.bfloat16))


# Four or more query rows benefit from sharing KV across all 64 heads.
_SMALL_BATCH_QUERY_LIMIT = 4


def select_block_n(query_tokens):
    return 64 if query_tokens >= _SMALL_BATCH_QUERY_LIMIT else 128


def select_heads_per_program(query_tokens, num_heads, num_aicore, kv_tiles=1, max_heads=32):
    """Use more heads per program as the query batch fills the Cube cores."""
    if min(query_tokens, num_heads, num_aicore, kv_tiles) <= 0:
        raise ValueError("Dispatch dimensions must be positive")
    budget = max(1, num_aicore // (query_tokens * kv_tiles))
    groups = min(triton.next_power_of_2(num_heads), 1 << (budget.bit_length() - 1))
    return max(1, min(max_heads, triton.next_power_of_2(num_heads) // groups))


def select_kv_splits(query_tokens, num_heads, heads_per_program, num_aicore, kv_tiles):
    """Fill otherwise idle cores; large batches need no partial-output buffer."""
    tasks = query_tokens * triton.cdiv(num_heads, heads_per_program)
    return max(1, min(kv_tiles, num_aicore // tasks))


def _views(cache):
    fp8 = cache.view(torch.float8_e4m3fn)[:, :, 0]
    rope = cache.view(torch.bfloat16)[:, :, 0, :64]
    return fp8[..., 128:576], rope


def kv_quant_sparse_attn_triton_decode(
    q,
    ori_kv,
    ori_block_table,
    seqused_kv,
    sinks,
    softmax_scale,
    cmp_ratio=1,
    cmp_kv=None,
    cmp_block_table=None,
    cmp_sparse_indices=None,
    ori_block_size=128,
    cmp_block_size=128,
    ori_window_size=128,
    tokens_per_seq=1,
    max_cmp_tokens=0,
    block_n=None,
    kv_hif8=False,
    *,
    cu_seqlens_q=None,
    enable_hif8=True,
    hif8_scale=1.0,
    swa_kv_hif8_scale=8.0,
    cmp_kv_hif8_scale=1.0,
    heads_per_program=None,
    workspace=None,
    split_kv=None,
    out=None,
):
    """Fused cache reads; workspace is retained as an unused compatibility argument.

    Lengths/page tables/indices remain device inputs and are re-read on replay.
    Heads/splits are selected from Q shape and the KV upper bound, with no
    device-to-host synchronization. Replay retains the captured tiling.
    split_kv=1 disables partitioning and partial-output scratch. No KV tensor
    is materialized outside this kernel; workspace is ignored for compatibility.
    """
    if cmp_ratio not in (1, 4, 128) or q.ndim != 3 or q.dtype != torch.bfloat16 or q.shape[-1] != 512:
        raise ValueError("Expected BF16 [T,H,512] and ratio 1/4/128")
    if not q.is_contiguous() or ori_window_size != 128:
        raise ValueError("Expected contiguous Q and a 128-token SWA window")
    for scale in (hif8_scale, swa_kv_hif8_scale, cmp_kv_hif8_scale):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Quantization scales must be finite and positive")
    if cmp_ratio > 1 and (cmp_kv is None or cmp_block_table is None):
        raise ValueError("Compressed cache and page table required")
    if cmp_ratio == 4 and cmp_sparse_indices is None:
        raise ValueError("C4 requires sparse indices")
    if cmp_ratio == 128 and max_cmp_tokens <= 0:
        raise ValueError("C128 requires a positive max_cmp_tokens bound")
    if ori_block_size != 128 or cmp_block_size != 128:
        raise ValueError("This experimental backend requires 128-token cache pages")
    if block_n is None:
        # A single SWA-only BN128 tile is fully unrolled by BiSheng and
        # overflows UB for the smallest graph capture. Keep two BN64 tiles.
        block_n = 64 if cmp_ratio == 1 else select_block_n(q.shape[0])
    if block_n not in (32, 64, 128):
        raise ValueError("block_n must be 32, 64 or 128")
    for cache in (ori_kv, cmp_kv):
        if cache is not None and (
            cache.dtype not in (torch.uint8, torch.int8, torch.float8_e4m3fn)
            or cache.ndim != 4
            or cache.shape[1:] != (128, 1, 640)
            or not cache.is_contiguous()
        ):
            raise ValueError("Expected contiguous MXFP8 cache [pages,128,1,640] with a one-byte storage dtype")
    for table in (ori_block_table, cmp_block_table):
        if table is not None and (table.ndim != 2 or not table.is_contiguous()):
            raise ValueError("Expected contiguous [batch,pages] block tables")
    if cmp_sparse_indices is not None and not cmp_sparse_indices.is_contiguous():
        raise ValueError("Sparse indices must be contiguous")
    if seqused_kv.ndim != 1 or not seqused_kv.is_contiguous():
        raise ValueError("Expected contiguous per-sequence lengths")
    batch = seqused_kv.numel()
    if (
        batch <= 0
        or ori_block_table.shape[0] != batch
        or (cmp_block_table is not None and cmp_block_table.shape[0] != batch)
    ):
        raise ValueError("Page-table batch and sequence lengths must agree")
    if cu_seqlens_q is None:
        if tokens_per_seq <= 0 or q.shape[0] != batch * tokens_per_seq:
            raise ValueError("Decode Q rows must equal batch * tokens_per_seq")
    elif cu_seqlens_q.ndim != 1 or cu_seqlens_q.numel() != batch + 1 or not cu_seqlens_q.is_contiguous():
        raise ValueError("Expected contiguous prefill offsets [batch+1]")
    if sinks.numel() != q.shape[1] or not sinks.is_contiguous():
        raise ValueError("Expected one contiguous sink value per query head")
    if cmp_ratio == 4 and (cmp_sparse_indices.ndim != 2 or cmp_sparse_indices.shape[0] != q.shape[0]):
        raise ValueError("Expected sparse indices [query_tokens,topk]")
    for cache in (ori_kv, cmp_kv):
        if cache is not None and (cache.numel() >= 2**31 or cache.shape[0] == 0):
            raise ValueError("Cache must have pages and fit int32 element addressing")
    topk = cmp_sparse_indices.shape[-1] if cmp_ratio == 4 else 0
    compressed = topk if cmp_ratio == 4 else max_cmp_tokens if cmp_ratio == 128 else 0
    n = 128 + triton.cdiv(compressed, block_n) * block_n
    t, heads, _ = q.shape
    # Offsets range from zero to numel-1: B16 x Q4096 x H64 x D512
    # has exactly 2**31 elements and still fits signed int32 addressing.
    if t <= 0 or heads <= 0 or q.numel() > 2**31:
        raise ValueError("Empty Q or Q exceeding the int32 addressing limit")
    props = driver.active.utils.get_device_properties(q.device.index)
    tiles = triton.cdiv(n, block_n)
    if heads_per_program is None:
        heads_per_program = select_heads_per_program(t, heads, props["num_aicore"], tiles, 64 if block_n <= 64 else 32)
    if heads_per_program not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("heads_per_program must be a power of two from 1 to 64")
    if block_n == 128 and heads_per_program == 64:
        raise ValueError("64 heads require block_n<=64 to fit the on-chip UB")
    if split_kv is None:
        split_kv = 1 if cmp_ratio == 1 else select_kv_splits(t, heads, heads_per_program, props["num_aicore"], tiles)
    if not isinstance(split_kv, int) or split_kv <= 0:
        raise ValueError("split_kv must be a positive integer")
    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError("Output must match contiguous Q shape, dtype and device")
    split_kv = min(split_kv, tiles)
    if split_kv > 1 and t * split_kv * heads * 514 >= 2**31:
        raise ValueError("Partial attention results exceed int32 addressing")
    partial = torch.empty((t, split_kv, heads, 514), dtype=torch.float32, device=q.device) if split_kv > 1 else out
    on, ore = _views(ori_kv)
    cn, cr = _views(cmp_kv if cmp_kv is not None else ori_kv)
    cbt = cmp_block_table if cmp_block_table is not None else ori_block_table
    idx = cmp_sparse_indices if cmp_sparse_indices is not None else ori_block_table
    cu = cu_seqlens_q if cu_seqlens_q is not None else seqused_kv
    _dsa_decode_kernel[(min(t * triton.cdiv(heads, heads_per_program) * split_kv, props["num_aicore"]),)](
        q,
        on,
        ore,
        cn,
        cr,
        ori_block_table,
        cbt,
        idx,
        seqused_kv,
        cu,
        sinks,
        out,
        partial,
        t,
        heads,
        seqused_kv.numel(),
        tokens_per_seq,
        cu_seqlens_q is not None,
        n,
        cmp_ratio,
        topk,
        ori_block_table.stride(0),
        cbt.stride(0),
        on.stride(1),
        ore.stride(1),
        kv_hif8,
        swa_kv_hif8_scale,
        cmp_kv_hif8_scale,
        softmax_scale,
        enable_hif8,
        hif8_scale,
        split_kv,
        heads_per_program,
        block_n,
        multibuffer=False,
        compile_mode="simd",
        enable_dynamic_cv_pipeline=False,
        enable_mixed_cv=True,
        disable_auto_inject_block_sync=True,
    )
    if split_kv > 1:
        _merge[(min(t * heads, props["num_aicore"]),)](
            partial, out, t, heads, split_kv, triton.next_power_of_2(split_kv)
        )
    return out


def kv_quant_sparse_attn_triton_prefill(
    q, ori_kv, ori_block_table, cu_seqlens_q, seqused_kv, sinks, softmax_scale, **kwargs
):
    return kv_quant_sparse_attn_triton_decode(
        q,
        ori_kv,
        ori_block_table,
        seqused_kv,
        sinks,
        softmax_scale,
        cu_seqlens_q=cu_seqlens_q,
        **kwargs,
    )
