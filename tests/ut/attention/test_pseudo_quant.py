#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Unit tests for the DSA pseudo-quantization helpers.

Covers the cmp-KV FP4 per-block pseudo-quantization with configurable block
size (32/16) and scale storage dtype (bfloat16 / float8_e4m3fn). Runs on CPU;
no NPU required.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.attention.pseudo_quant import (
    _SCALE_DTYPE_LIMITS,
    parse_fp4_max,
    parse_scale_dtype,
    pseudo_quantize_fp4_per_block,
)


def _ref_fp4_per_block(
    x: torch.Tensor, block_size: int, scale_dtype: torch.dtype, fp4_max: float = 7.0
) -> torch.Tensor:
    """Loop-based reference implementation of the FP4 pseudo-quantization.

    Mirrors ``pseudo_quantize_fp4_per_block`` with plain per-block loops so
    the vectorized graph-safe implementation can be verified against it.
    """
    original_last_dim = x.size(-1)
    pad = (block_size - x.size(-1) % block_size) % block_size
    x_padded = F.pad(x, (0, pad))
    out = torch.empty_like(x_padded)
    blocks_in = x_padded.reshape(-1, block_size).to(torch.float32)
    blocks_out = out.reshape(-1, block_size)
    scale_min, scale_max = _SCALE_DTYPE_LIMITS.get(
        scale_dtype, (1e-12, float("inf"))
    )
    for i in range(blocks_in.shape[0]):
        block = blocks_in[i]
        scale = block.abs().amax() / fp4_max
        scale = torch.clamp(scale, min=scale_min, max=scale_max)
        scale = scale.to(scale_dtype).to(torch.float32)
        for j in range(block_size):
            v = block[j] / scale
            e = torch.clamp(torch.floor(torch.log2(torch.clamp(v.abs(), min=1e-12))), min=0)
            m = v * torch.exp2(-e) * 2.0
            m = torch.sign(m) * torch.floor(m.abs() + 0.5)
            q = torch.clamp(m * 0.5 * torch.exp2(e), -6.0, 6.0)
            blocks_out[i, j] = (q * scale).to(x.dtype)
    return out[..., :original_last_dim]


def test_parse_scale_dtype():
    assert parse_scale_dtype("bfloat16") == torch.bfloat16
    assert parse_scale_dtype("BF16") == torch.bfloat16
    assert parse_scale_dtype("fp16") == torch.float16
    assert parse_scale_dtype("float8_e4m3fn") == torch.float8_e4m3fn
    assert parse_scale_dtype("e4m3") == torch.float8_e4m3fn
    assert parse_scale_dtype("fp8_e4m3") == torch.float8_e4m3fn
    with pytest.raises(ValueError, match="Unsupported pseudo-quant scale dtype"):
        parse_scale_dtype("int8")
    with pytest.raises(ValueError, match="Unsupported pseudo-quant scale dtype"):
        parse_scale_dtype("")


def test_parse_fp4_max():
    assert parse_fp4_max("c7") == 7.0
    assert parse_fp4_max("C6") == 6.0
    with pytest.raises(ValueError, match="Unsupported pseudo-quant FP4 format"):
        parse_fp4_max("c8")
    with pytest.raises(ValueError, match="Unsupported pseudo-quant FP4 format"):
        parse_fp4_max("")


@pytest.mark.parametrize(
    "block_size,scale_dtype,fp4_max",
    [
        (32, torch.bfloat16, 7.0),
        (16, torch.bfloat16, 7.0),
        (32, torch.float8_e4m3fn, 7.0),
        (16, torch.float8_e4m3fn, 7.0),
        (32, torch.bfloat16, 6.0),
        (16, torch.bfloat16, 6.0),
        (32, torch.float8_e4m3fn, 6.0),
        (16, torch.float8_e4m3fn, 6.0),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fp4_per_block_matches_reference(block_size, scale_dtype, fp4_max, dtype):
    torch.manual_seed(0)
    # Last dim 190 is not a multiple of 16 or 32: exercises the padding path.
    x = (torch.randn(7, 3, 190) * 2.5).to(dtype)
    out = pseudo_quantize_fp4_per_block(
        x, block_size=block_size, scale_dtype=scale_dtype, fp4_max=fp4_max
    )
    ref = _ref_fp4_per_block(x, block_size=block_size, scale_dtype=scale_dtype, fp4_max=fp4_max)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    # Output is bf16-rounded, so allow a 1-ulp tolerance.
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=2**-8)


def test_fp4_per_block_zero_and_tiny_values_stay_finite():
    # All-zero blocks must map to exact zeros (not nan/inf from a zero scale).
    x = torch.zeros(4, 192, dtype=torch.bfloat16)
    for scale_dtype in (torch.bfloat16, torch.float8_e4m3fn):
        out = pseudo_quantize_fp4_per_block(x, block_size=32, scale_dtype=scale_dtype)
        assert torch.isfinite(out).all()
        assert torch.equal(out, x)

    # Tiny magnitudes underflow the e4m3 scale range: the clamp keeps the
    # scale at 2^-9 so values flush to zero instead of becoming inf/nan.
    x_tiny = torch.full((2, 128), 1e-6, dtype=torch.bfloat16)
    out = pseudo_quantize_fp4_per_block(x_tiny, block_size=16, scale_dtype=torch.float8_e4m3fn)
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))


def test_fp4_per_block_error_ordering():
    """Higher-precision scales must not increase the quantization error.

    Note: no block-size ordering is asserted here. Unlike uniform INT4, the
    c7 FP4 grid ({m/2 * 2^e}) is scale-relative: with block=32 the (larger)
    scale maps values into the relatively denser low-magnitude region of the
    float grid, so block=16 does NOT strictly reduce mean absolute error
    under this format (verified empirically for several distributions).
    """
    torch.manual_seed(42)
    x = (torch.randn(64, 576) * 3.0).to(torch.bfloat16)
    ref = x.float()

    def mae(block_size, scale_dtype, fp4_max=7.0):
        out = pseudo_quantize_fp4_per_block(
            x, block_size=block_size, scale_dtype=scale_dtype, fp4_max=fp4_max
        )
        return (out.float() - ref).abs().mean()

    # e4m3 scales (3 mantissa bits) lose precision relative to bf16 (8 bits),
    # for both block sizes.
    for block_size in (16, 32):
        assert mae(block_size, torch.float8_e4m3fn) >= mae(block_size, torch.bfloat16)
        # c6 (scale = amax/6) avoids c7's top-of-block clipping at the +-6
        # clamp and keeps normalized values in the relatively denser grid
        # region, so it must not increase error.
        assert mae(block_size, torch.bfloat16, fp4_max=6.0) <= mae(
            block_size, torch.bfloat16, fp4_max=7.0
        )
