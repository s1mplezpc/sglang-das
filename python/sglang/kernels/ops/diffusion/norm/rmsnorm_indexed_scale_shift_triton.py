# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sglang v0.5.22 for the BF16 indexed path.
"""MiniMax-H3 BF16 RMSNorm and indexed AdaLN with one final rounding."""

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _rmsnorm_indexed_scale_shift_kernel(
    y_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE_DIM)
    mask = cols < DIM
    mod_ptr = tl.load(idx_ptr + row * idx_stride) * mod_row_stride + cols

    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    tl.store(y_ptr + row * DIM + cols, y, mask=mask)


@register_custom_op(op_name="rmsnorm_indexed_scale_shift_cuda", out_shape="x")
def rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    S, D = x.shape
    # one row per program: packing more rows spills the fp32 row tiles
    # (16 rows of 5376 ran 24x slower on H200)
    with torch.cuda.device(x.device):
        _rmsnorm_indexed_scale_shift_kernel[(S,)](
            out,
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=D,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            num_warps=8,
        )
    return out


def can_use_rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.dtype == weight.dtype == shift.dtype == scale.dtype == torch.bfloat16
        and x.numel() > 0
        and weight.is_contiguous()
        and x.device == weight.device == shift.device == scale.device == indices.device
        and weight.dim() == 1
        and weight.numel() == x.shape[1]
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[0] > 0
        and shift.shape[1] == x.shape[1]
        and shift.stride(0) == scale.stride(0)
        and shift.stride(1) == scale.stride(1) == 1
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and indices.dtype in (torch.int32, torch.int64)
    )
