# SPDX-License-Identifier: Apache-2.0
"""BF16 DiT dispatch, rounding and packed QKV contracts for MiniMax-H3."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.kernels.ops import diffusion
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("gfx936:sramecc+", True),
        ("gfx946", True),
        ("gfx946:sramecc+:xnack-", True),
        ("gfx9460", False),
        ("gfx938", False),
        ("gfx92a", False),
    ],
)
def test_h3_qk_dispatch_uses_current_device(arch, expected):
    with (
        patch.object(h3, "is_hcu", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=2),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(gcnArchName=arch),
        ) as props,
    ):
        assert h3._supports_hcu_qk_fusion() is expected
        props.assert_called_once_with(2)


@pytest.mark.parametrize(
    "allow,compile_mode,probe_ok",
    [
        (False, False, True),
        (True, True, True),
        (True, False, False),
        (True, False, True),
    ],
)
@torch.no_grad()
def test_qk_norm_probe_and_fallback(allow, compile_mode, probe_ok):
    q = Mock(is_cuda=True, dtype=torch.bfloat16)
    q.stride.side_effect = {-1: 1, -2: 128}.__getitem__
    k = Mock(dtype=q.dtype, stride=q.stride)
    qn, kn = Mock(eps=1e-6), Mock(eps=1e-6)
    qn.weight.dtype = kn.weight.dtype = q.dtype
    with (
        patch.object(h3, "is_hcu", return_value=True),
        patch.object(torch.compiler, "is_compiling", return_value=compile_mode),
        patch.object(
            h3, "can_use_fused_inplace_qknorm", return_value=probe_ok
        ) as probe,
        patch.object(h3, "fused_inplace_qknorm") as fused,
    ):
        result = h3._apply_qk_norm(q, k, qn, kn, 128, allow_hcu=allow)
    assert probe.called == (allow and not compile_mode)
    if allow and not compile_mode and probe_ok:
        assert result == (q, k)
        fused.assert_called_once_with(
            q, k, qn.weight, kn.weight, eps=1e-6, head_dim=128
        )
    else:
        assert result == (qn.return_value, kn.return_value)
        fused.assert_not_called()


@pytest.mark.parametrize(
    "arch,quantized,probe_success,expect_fused",
    [
        ("gfx936", False, True, True),
        ("gfx936", False, False, False),
        ("gfx936", True, True, False),
        ("gfx946", False, True, True),
        ("gfx946", False, False, False),
        ("gfx946", True, True, False),
        ("gfx938", False, True, False),
    ],
)
def test_hcu_bf16_attention_opts_into_rope(
    arch, quantized, probe_success, expect_fused
):
    config = SimpleNamespace(
        num_attention_heads=56,
        attention_head_dim=128,
        hidden_size=5376,
        checkpoint_uses_diffusers_layout=True,
        qk_norm_eps=1e-6,
        rope_inv_freq_len=16,
    )
    quant = SimpleNamespace(get_name=lambda: "gguf") if quantized else None
    with (
        patch.object(h3, "get_tp_world_size", return_value=1),
        patch.object(
            h3, "MergedColumnParallelLinear", return_value=torch.nn.Identity()
        ),
        patch.object(h3, "RowParallelLinear", return_value=torch.nn.Identity()),
        patch.object(h3, "current_platform", SimpleNamespace(is_cuda=lambda: False)),
        patch.object(h3, "is_hcu", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=1),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(gcnArchName=arch),
        ),
        patch.object(
            h3, "can_use_fused_inplace_qknorm_rope", return_value=probe_success
        ) as probe,
        patch.object(
            h3,
            "envs",
            SimpleNamespace(
                SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_DIT_QKNORM_ROPE_4HEADS=True
            ),
        ),
    ):
        layer = h3.MiniMaxH3Attention(config, quant, prefix="blocks.0.attn")
    assert probe.called == (arch in ("gfx936", "gfx946") and not quantized)
    assert layer._use_fused_qknorm_rope is expect_fused
    assert layer._use_hcu_4heads is expect_fused


def test_four_head_fallback_does_not_reapply_norm_on_launch_error():
    with (
        patch.object(
            diffusion, "try_fused_inplace_qknorm_rope_4heads", create=True
        ) as four,
        patch.object(h3, "fused_inplace_qknorm_rope") as jit,
    ):
        four.return_value = True
        h3._hcu_qknorm_rope_4heads("sentinel")
        jit.assert_not_called()
        four.return_value = False
        h3._hcu_qknorm_rope_4heads("sentinel")
        jit.assert_called_once_with("sentinel")
        four.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            h3._hcu_qknorm_rope_4heads("sentinel")
        assert jit.call_count == 1


def _modulation_inputs(device, width):
    generator = torch.Generator().manual_seed(17)
    x = torch.randn((9, width), generator=generator).to(device, torch.bfloat16)
    tables = torch.randn((3, 6 * width), generator=generator).to(device, x.dtype)
    shift, scale, gate = tables.chunk(6, dim=-1)[:3]
    indices = torch.arange(18, device=device).remainder_(3)[::2]
    return x, shift, scale, gate, indices


@torch.no_grad()
def test_norm_modulation_keeps_cpu_and_hooked_norm_on_eager_path():
    x, shift, scale, _, indices = _modulation_inputs("cpu", 32)
    norm = torch.nn.RMSNorm(32, eps=1e-6, dtype=x.dtype)
    block = h3.MiniMaxH3DiTBlock.__new__(h3.MiniMaxH3DiTBlock)
    torch.nn.Module.__init__(block)
    block._fused_fp32_modulation = False
    block._fuse_norm_modulation = True
    expected = norm(x) * (1 + scale[indices]) + shift[indices]
    result = block._norm_modulate(x, norm, shift, scale, indices)
    assert torch.equal(result, expected)
    norm.register_forward_hook(lambda module, args, out: torch.zeros_like(out))
    with patch.object(
        diffusion, "can_use_rmsnorm_indexed_scale_shift", return_value=True
    ) as probe:
        result = block._norm_modulate(x, norm, shift, scale, indices)
    probe.assert_not_called()
    assert torch.equal(result, shift[indices])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or HCU required")
@pytest.mark.parametrize("width", [1024, 2048, 2049, 5376])
@torch.no_grad()
def test_indexed_bf16_tail_and_residual_ownership(width):
    x, shift, scale, gate, indices = _modulation_inputs("cuda", width)
    expected = x * (1 + scale[indices]) + shift[indices]
    modulated = diffusion.indexed_scale_shift_bf16_(x.clone(), shift, scale, indices)
    assert torch.equal(modulated, expected)
    residual = x.clone()
    expected = x + gate[indices] * modulated
    assert torch.equal(
        diffusion.indexed_gate_bf16(residual, gate, modulated, indices), expected
    )
    assert torch.equal(residual, x)
    assert torch.equal(
        diffusion.indexed_gate_bf16_(residual, gate, modulated, indices), expected
    )
    assert torch.equal(residual, expected)
    weight = torch.ones(width, dtype=x.dtype, device=x.device)
    assert diffusion.can_use_rmsnorm_indexed_scale_shift(
        x, weight, shift, scale, indices
    )
    out = diffusion.rmsnorm_indexed_scale_shift(x, weight, shift, scale, indices, 1e-6)
    normalized = torch.nn.functional.rms_norm(x.float(), (width,), weight.float(), 1e-6)
    reference = normalized * (1 + scale[indices].float()) + shift[indices].float()
    torch.testing.assert_close(out, reference.bfloat16(), rtol=0.01, atol=0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required")
@torch.no_grad()
def test_hcu_refiner_qknorm_without_rope():
    if not h3._supports_hcu_qk_fusion():
        pytest.skip("gfx936 or gfx946 required")
    torch.manual_seed(73)
    packed = torch.randn(117, 3, 28, 128, dtype=torch.bfloat16, device="cuda")
    work = packed.clone()
    q, k, v = work.unbind(dim=1)
    qn, kn = (h3._norm(128, eps=1e-5).cuda() for _ in range(2))
    for norm in (qn, kn):
        norm.weight.normal_(mean=1.0, std=0.1)
    assert h3.can_use_fused_inplace_qknorm(128, q.dtype)
    actual = h3._apply_qk_norm(q, k, qn, kn, 128, allow_hcu=True)
    assert torch.equal(v, packed[:, 2])
    for i, norm in enumerate((qn, kn)):
        assert actual[i].data_ptr() == work[:, i].data_ptr()
        expected = norm(packed[:, i]).float()
        error = (actual[i].float() - expected).norm() / expected.norm()
        assert error.item() < 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required")
@pytest.mark.parametrize("heads", [5, 56])
@torch.no_grad()
def test_hcu_partial_rope_preserves_packed_v(heads):
    if not h3._supports_hcu_qk_fusion():
        pytest.skip("gfx936 or gfx946 required")
    torch.manual_seed(19)
    packed = torch.randn(17, 3, heads, 128, dtype=torch.bfloat16, device="cuda")
    wq, wk = torch.randn(2, 128, device="cuda").bfloat16().unbind()
    theta = torch.randn(17, 48, device="cuda")
    cache = torch.cat((theta.cos(), theta.sin()), dim=-1).bfloat16()
    pos = torch.arange(16, -1, -1, device="cuda")
    kwargs = dict(
        is_neox=True, round_norm_before_rope=True, head_dim=128, rope_dim=96, eps=1e-6
    )
    for kernel in (
        diffusion.try_fused_inplace_qknorm_rope_4heads,
        h3.fused_inplace_qknorm_rope,
    ):
        work = packed.clone()
        q, k, v = work.unbind(dim=1)
        if kernel is h3.fused_inplace_qknorm_rope:
            if not h3.can_use_fused_inplace_qknorm_rope(
                128,
                96,
                True,
                q.dtype,
                cache_dtype=q.dtype,
                round_norm_before_rope=True,
                allow_hcu=True,
            ):
                pytest.fail("HCU JIT probe failed; check the HCU build environment")
        assert kernel(q, k, wq, wk, cache, pos, **kwargs) is not False
        assert torch.equal(v, packed[:, 2])
        for index, (actual, weight) in enumerate(((q, wq), (k, wk))):
            normalized = (
                torch.nn.functional.rms_norm(
                    packed[:, index].float(), (128,), weight.float(), 1e-6
                )
                .bfloat16()
                .float()
            )
            cos, sin = cache[pos].float().unsqueeze(1).chunk(2, dim=-1)
            left, right, tail = normalized.split((48, 48, 32), dim=-1)
            reference = torch.cat(
                (left * cos - right * sin, right * cos + left * sin, tail), dim=-1
            )
            error = (actual.float() - reference).norm() / reference.norm()
            assert error.item() < 0.01
