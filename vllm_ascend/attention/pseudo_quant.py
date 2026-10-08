"""Pseudo-quantization helpers for DSA attention inputs.

These helpers perform a simulated quantization round-trip in bf16/fp32. They
are intended for quick algorithmic experiments only: the returned tensors are
still high-precision tensors that downstream bf16 kernels can consume without
modification. They do NOT produce real quantized packed data.

All operations are written to be graph-mode friendly (no data-dependent Python
control flow) so they can be captured by ``torch.compile`` / torchair / ACL
graph.
"""

from typing import Tuple

import torch
import torch.nn.functional as F
from vllm.logger import logger

_MXFP4_EPSILON = 1e-12
_MXFP4_MIN_EXP = 0
_MXFP4_SCALE_FACTOR = 2.0
_MXFP4_INV_SCALE_FACTOR = 0.5
_MXFP4_MAX_NORM = 6.0

# Representable range of each supported scale storage dtype. The per-block
# scale is round-tripped through ``scale_dtype`` to simulate real quantized
# scale storage; clamping to the dtype's range before the cast keeps the
# stored scale from underflowing to zero (inf/nan on the later divide) or
# saturating unexpectedly. e4m3fn: min subnormal 2^-9, max finite 448.
_SCALE_DTYPE_LIMITS: dict[torch.dtype, tuple[float, float]] = {
    torch.float8_e4m3fn: (2.0**-9, 448.0),
}
_DEFAULT_SCALE_LIMITS = (1e-12, float("inf"))

# FP4 format variants, named by the max norm used for the per-block scale
# (amax / fp4_max). "c7": current experimental variant — scale = amax/7, so
# normalized values in (6, 7] clip to the ±6 clamp (top-of-block clipping).
# "c6": E2M1-consistent variant — scale = amax/6, normalized values never
# exceed the clamp, no clipping.
_FP4_FORMAT_MAX_NORM: dict[str, float] = {
    "c6": 6.0,
    "c7": 7,
    "c725": 7.25,
    "c75": 7.5
}


def parse_fp4_max(name: str) -> float:
    """Resolve an FP4 format name ("c6"/"c7") to its scale max norm.

    Raises ``ValueError`` on anything else so a typo in additional_config
    fails fast at worker startup.
    """
    fp4_max = _FP4_FORMAT_MAX_NORM.get(str(name).lower())
    if fp4_max is None:
        raise ValueError(
            f"Unsupported pseudo-quant FP4 format: {name!r}. Supported "
            f"formats: {sorted(_FP4_FORMAT_MAX_NORM)}"
        )
    return fp4_max


# Config-string aliases accepted by ``parse_scale_dtype``.
_SCALE_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
    "e4m3": torch.float8_e4m3fn,
}


def parse_scale_dtype(name: str) -> torch.dtype:
    """Resolve a scale-dtype config string to a torch dtype.

    Accepts "bfloat16"/"bf16", "float16"/"fp16", and
    "float8_e4m3fn"/"fp8_e4m3"/"e4m3". Raises ``ValueError`` on anything else
    so a typo in additional_config fails fast at worker startup.
    """
    dtype = _SCALE_DTYPE_ALIASES.get(str(name).lower())
    if dtype is None:
        raise ValueError(
            f"Unsupported pseudo-quant scale dtype: {name!r}. Supported "
            f"aliases: {sorted(set(_SCALE_DTYPE_ALIASES))}"
        )
    return dtype


def _pad_last_dim_to_multiple(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """Pad the last dimension to a multiple of ``multiple``."""
    pad_amount = (multiple - x.size(-1) % multiple) % multiple
    return F.pad(x, (0, pad_amount))

# c7 quant，原本最大值应该是6；通过 fp4_max 参数选择 c6/c7
def pseudo_quantize_fp4_per_block(
    x: torch.Tensor,
    block_size: int = 32,
    scale_dtype: torch.dtype = torch.bfloat16,
    fp4_max: float = 7.0,
) -> torch.Tensor:
    """Simulate symmetric FP4 E2M1 per-block quantization/dequantization.

    ``block_size`` selects the per-block granularity (e.g. 32 or 16) and
    ``scale_dtype`` the simulated storage dtype of the per-block scales
    (``torch.bfloat16`` or ``torch.float8_e4m3fn``): block=16 + e4m3 scale
    simulates an NVFP4-style scheme, block=32 + bf16 the current baseline.

    ``fp4_max`` selects the c6/c7 scale convention: 7.0 ("c7", default,
    scale = amax/7 with top-of-block clipping at the ±6 clamp) or 6.0
    ("c6", scale = amax/6, E2M1-consistent, no clipping). See
    ``parse_fp4_max``.
    """
    logger.info_once(f"==================================> block_size {block_size}, scale_dtype {scale_dtype}, fp4_max {fp4_max}")
    original_shape = x.shape
    original_last_dim = x.size(-1)

    # assert original_last_dim % block_size == 0
    x_padded = _pad_last_dim_to_multiple(x, block_size)
    padded_last_dim = x_padded.size(-1)
    num_blocks = padded_last_dim // block_size

    x_blocks = x_padded.reshape(-1, num_blocks, block_size)

    scale = x_blocks.abs().amax(dim=-1, keepdim=True) / fp4_max
    # Clamp to the storage dtype's representable range BEFORE the cast so the
    # stored scale never underflows to zero (inf/nan on the divide below) or
    # saturates unexpectedly. Only fp8 scales are meaningfully bounded.
    scale_min, scale_max = _SCALE_DTYPE_LIMITS.get(scale_dtype, _DEFAULT_SCALE_LIMITS)
    scale = scale.clamp(min=scale_min, max=scale_max)

    scale = scale.to(scale_dtype).to(torch.float32)

    # ----------------------------------------------------------
    # Normalize
    # ----------------------------------------------------------
    quantized = x_blocks.to(torch.float32) / scale

    # ----------------------------------------------------------
    # FP4 E2M1 quantization
    # ----------------------------------------------------------
    private_exp = torch.floor(
        torch.log2(
            quantized.abs().clamp(min=_MXFP4_EPSILON)
        )
    ).clamp(min=_MXFP4_MIN_EXP)

    quantized = (
        quantized
        * torch.exp2(-private_exp)
        * _MXFP4_SCALE_FACTOR
    )

    quantized_sign = torch.sign(quantized)

    quantized = (
        quantized_sign
        * torch.floor(quantized.abs() + 0.5)
    )

    quantized = (
        quantized
        * _MXFP4_INV_SCALE_FACTOR
        * torch.exp2(private_exp)
    ).clamp(
        -_MXFP4_MAX_NORM,
        _MXFP4_MAX_NORM,
    )

    # ----------------------------------------------------------
    # Dequantize
    # ----------------------------------------------------------
    dequantized = (
        quantized * scale
    ).to(x.dtype).reshape(x_padded.shape)

    return dequantized[..., :original_last_dim].reshape(original_shape)


def _hif8_pseudo_quantize_per_tensor(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """HiFloat8 (HiF8) per-tensor pseudo quantization.

    Strictly follows the official HiF8 format (no Python branches, TorchScript
    and graph-mode compatible).

    Args:
        x: Input tensor of dtype FP32/BF16/FP16.
        scale: Optional manual per-tensor scale. If ``None``, scale is computed
            automatically from ``max(|x|)``.

    Returns:
        A tensor with the same shape and dtype as ``x`` after a HiF8 round-trip.
    """
    # HiF8 format constants.
    MAX_HIF8 = 32768.0  # 2^15
    MIN_NORMAL_EXP = -15.0
    EPS = 1e-30

    orig_dtype = x.dtype
    xf = x.to(torch.float32)

    # 1. Compute per-tensor scale if not provided.
    # ``scale is None`` is a compile-time constant in our usage (we always pass
    # it from the per-token wrapper), so this branch is graph-mode safe.
    if scale is None:
        abs_max = torch.clamp(torch.max(torch.abs(xf)), min=EPS)
        scale = abs_max / MAX_HIF8
    x_scaled = xf / (scale + EPS)

    # 2. Extract sign and absolute value.
    sign = torch.sign(x_scaled)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    abs_x = torch.abs(x_scaled)

    # 3. Global exponent calculation.
    log_x = torch.log2(abs_x + EPS)
    e_floor = torch.floor(log_x)
    is_subnormal = e_floor < MIN_NORMAL_EXP
    e_clamped = torch.clamp(e_floor, min=MIN_NORMAL_EXP, max=15.0)

    # 4. Branch-less D-band to mantissa-width mapping (official HiF8 format).
    # D4 default: exponent ±[8, 15] -> M=1
    m_bits = torch.ones_like(e_clamped)

    # D3: exponent ±[4, 7] -> M=2
    mask_d3 = ((e_clamped >= -7.0) & (e_clamped <= -4.0)) | ((e_clamped >= 4.0) & (e_clamped <= 7.0))
    m_bits = torch.where(mask_d3, 2.0, m_bits)

    # D2: exponent ±[2, 3] -> M=3
    mask_d2 = ((e_clamped >= -3.0) & (e_clamped <= -2.0)) | ((e_clamped >= 2.0) & (e_clamped <= 3.0))
    m_bits = torch.where(mask_d2, 3.0, m_bits)

    # D1: exponent ±1 (including 0) -> M=3
    mask_d1 = (e_clamped >= -1.0) & (e_clamped <= 1.0)
    m_bits = torch.where(mask_d1, 3.0, m_bits)

    # D0 subnormal: M=4
    m_bits = torch.where(is_subnormal, 4.0, m_bits)

    # 5. Mantissa normalization and round-to-nearest quantization.
    mant_raw = abs_x / torch.pow(2.0, e_clamped)
    mant_quant = torch.round(mant_raw * torch.pow(2.0, m_bits)) / torch.pow(2.0, m_bits)

    # 6. Branch-less mantissa overflow: mant >= 2.0 -> exp+1, mant/2.
    overflow_mask = (mant_quant >= 2.0).to(xf.dtype)
    e_final = e_clamped + overflow_mask
    mant_final = mant_quant / torch.pow(2.0, overflow_mask)
    e_final = torch.clamp(e_final, max=15.0)

    # 7. Distinguish subnormal vs. normal quantized values.
    # Normal: X = (1 + M / 2^m) * 2^e
    val_normal = mant_final * torch.pow(2.0, e_final)
    # Subnormal: X = M / 2^4 * 2^-15
    val_subnormal = mant_final * (2.0 ** (-15.0 - 4.0))
    x_quant_abs = torch.where(is_subnormal, val_subnormal, val_normal)
    # Zero guard.
    x_quant_abs = torch.where(abs_x < EPS, torch.zeros_like(x_quant_abs), x_quant_abs)

    # 8. Restore sign and de-scale.
    x_quant = sign * x_quant_abs
    x_dequant = x_quant * scale

    return x_dequant.to(orig_dtype)


def _quant_hif8(x: torch.Tensor) -> torch.Tensor:
    """Raw HiFloat8 fake quantization for FP32 input."""

    assert x.dtype == torch.float32

    x_unsigned = torch.abs(x)
    sign = torch.sign(x)

    # 避免 log2(0)，不改变任何非零输入
    safe_x = torch.where(
        x_unsigned == 0,
        torch.ones_like(x_unsigned),
        x_unsigned,
    )

    e = torch.floor(torch.log2(safe_x))

    # HiF8:
    #   minimum non-zero = 2^-22
    #   maximum finite exponent = 15
    #
    # e < -22 时，统一按 2^-22 的量化步长处理，
    # 这样最终会在 0 和 2^-22 之间做 rounding。
    e = torch.clamp(e, min=-22.0, max=15.0)

    abse = e.abs()

    # |e| <= 3  : 3 mantissa bits
    # |e| <= 7  : 2 mantissa bits
    # |e| <= 15 : 1 mantissa bit
    # e=-16 ... -22:
    #     DML，只能表示 2^e，因此相当于 mant_bits=0
    mant_bits = torch.where(
        abse <= 3,
        3.0,
        torch.where(
            abse <= 7,
            2.0,
            torch.where(abse <= 15, 1.0, 0.0),
        ),
    )

    step = torch.pow(2.0, e - mant_bits)

    # x_unsigned >= 0，因此 floor(x + 0.5)
    # 对应 round-half-away-from-zero
    res = torch.floor(x_unsigned / step + 0.5) * step

    # 如果采用 saturation
    max_finite = 2.0**15
    res = torch.clamp(res, max=max_finite)

    # 保证 0 -> 0
    res = torch.where(
        x_unsigned == 0,
        torch.zeros_like(res),
        res,
    )

    return res * sign


def pseudo_quantize_hif8_per_tensor_fixed_scale(
    x: torch.Tensor,
    scale: float = 8.0,
) -> torch.Tensor:
    """Pseudo-quantize a tensor to HiFloat8 with a fixed per-tensor scale.

    The tensor is first divided by ``scale``, quantized to the nearest HiFloat8
    value, then multiplied back by ``scale``. This simulates a real HiF8
    per-tensor quantization/dequantization round-trip while keeping the output
    in high precision.

    Args:
        x: Input tensor of dtype FP32/BF16/FP16.
        scale: Fixed scale applied before quantization. Defaults to 8.0.

    Returns:
        A tensor with the same shape and dtype as ``x`` after the round-trip.
    """
    logger.info_once(f"对q进行hif8 per tensor量化，scale固定为{scale}")
    original_shape = x.shape
    orig_dtype = x.dtype
    xf = x.to(torch.float32)

    x_scaled = xf / scale
    x_quant = _quant_hif8(x_scaled)
    x_dequant = x_quant * scale

    return x_dequant.to(orig_dtype).reshape(original_shape)


def pseudo_quantize_hif8_per_token(
    x: torch.Tensor,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pseudo-quantize tensor to HiF8 with per-token scaling.

    Args:
        x: Input tensor of shape ``[num_tokens, ...]``. Per-token scale is
            computed independently for each token (the first dimension).
        scale_dtype: Dtype of the computed scale tensor. Defaults to bf16.

    Returns:
        A tensor with the same shape and dtype as ``x`` that has been through a
        simulated HiF8 round-trip.
    """
    logger.info_once(f"对q进行hif8 pertensor量化")
    original_shape = x.shape
    x_2d = x.reshape(x.size(0), -1)

    # Per-token scale: max(|x|) / 2^15. Clamp avoids div-by-zero in graph.
    xf = x_2d.to(torch.float32)
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    scale = max_abs / 32768.0
    scale = scale.to(scale_dtype)

    return _hif8_pseudo_quantize_per_tensor(x_2d, scale=scale).reshape(original_shape)


def pseudo_quantize_qkv_for_dsa(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_block_size: int = 32,
    kv_scale_dtype: torch.dtype = torch.bfloat16,
    q_scale_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply pseudo quantization to Q and KV before DSA sparse attention.

    Args:
        q: Query tensor, expected shape ``[num_tokens, num_heads, head_dim]``.
        kv: Key/value tensor, expected shape ``[num_tokens, num_kv_heads, head_dim]``.
        kv_block_size: Block size for per-block FP4 quantization of KV.
        kv_scale_dtype: Dtype for KV per-block scales.
        q_scale_dtype: Dtype for Q per-token scales.

    Returns:
        Tuple of pseudo-quantized ``(q, kv)``.
    """
    q_quant = pseudo_quantize_hif8_per_token(q, scale_dtype=q_scale_dtype)
    kv_quant = pseudo_quantize_fp4_per_block(kv, block_size=kv_block_size, scale_dtype=kv_scale_dtype)
    return q_quant, kv_quant
