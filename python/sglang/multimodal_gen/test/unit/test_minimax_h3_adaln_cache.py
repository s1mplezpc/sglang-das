# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3AdalnCache,
    MiniMaxH3DiTModel,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

_ARCH = MiniMaxH3DiTArchConfig(
    num_layers=2,
    hidden_size=4,
    time_embed_dim=3,
)
_BLOCK_WIDTH = 6 * MINIMAX_H3_ADALN_MODALITY_NUM * _ARCH.hidden_size
_FINAL_WIDTH = 2 * _ARCH.hidden_size


def _ensure_single_process_parallel_runtime() -> None:
    if model_parallel_is_initialized():
        return
    ensure_distributed_env_defaults()
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


def _write_online_weights(
    path: Path,
    *,
    omit: str | None = None,
) -> None:
    # These cache-state tests need checkpoint-compatible shapes, not values.
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(_ARCH.num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        tensors[f"{prefix}.weight"] = torch.zeros(_BLOCK_WIDTH, _ARCH.time_embed_dim)
        tensors[f"{prefix}.bias"] = torch.zeros(_BLOCK_WIDTH)
    prefix = "final_layer.adaln_proj.linear"
    tensors[f"{prefix}.weight"] = torch.zeros(_FINAL_WIDTH, _ARCH.time_embed_dim)
    tensors[f"{prefix}.bias"] = torch.zeros(_FINAL_WIDTH)
    if omit is not None:
        tensors.pop(omit)
    save_file(tensors, path)


def _online_cache(
    tmp_path: Path,
    *,
    max_plans: int = 2,
    max_plan_width: int = 2,
    omit: str | None = None,
    host_cache_bytes: int = 0,
) -> MiniMaxH3AdalnCache:
    _ensure_single_process_parallel_runtime()
    weight_path = tmp_path / "model.safetensors"
    _write_online_weights(weight_path, omit=omit)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weight_path)],
        max_plans=max_plans,
        max_plan_width=max_plan_width,
        host_cache_bytes=host_cache_bytes,
    )
    cache.load(torch.device("cpu"))
    return cache


def _embed(timesteps: torch.Tensor) -> torch.Tensor:
    return timesteps[:, None].expand(-1, _ARCH.time_embed_dim)


def test_minimax_h3_adaln_cache_matches_bf16_embedding(tmp_path):
    cache_path = tmp_path / "adaln.safetensors"
    plan_timesteps = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    plan_lengths = torch.tensor([1, 2], dtype=torch.int64)
    block_params = (
        torch.arange(2 * 2 * 2 * _BLOCK_WIDTH, dtype=torch.float32)
        .reshape(2, 2, 2, _BLOCK_WIDTH)
        .bfloat16()
    )
    final_params = (
        torch.arange(2 * 2 * _FINAL_WIDTH, dtype=torch.float32)
        .reshape(2, 2, _FINAL_WIDTH)
        .bfloat16()
    )
    save_file(
        {
            "plan_timesteps": plan_timesteps,
            "plan_lengths": plan_lengths,
            "block_params": block_params,
            "final_params": final_params,
        },
        cache_path,
        metadata={"format_version": "2", "model_variant": "fl2va"},
    )

    cache = MiniMaxH3AdalnCache(
        _ARCH,
        path=str(cache_path),
        model_variant="fl2va",
    )
    cache.load(torch.device("cpu"))

    cache_plan_index = cache.lookup(plan_timesteps[1])
    block = cache.block(1, cache_plan_index, 2)
    final = cache.final(cache_plan_index, 2)

    # block() hands the forward pass six [num_timesteps * modality, hidden]
    # chunks, while the checkpoint stores a plan as one flat
    # [num_timesteps, 6 * modality * hidden] row -- same elements, and the
    # modality axis folds into the leading one rather than staying separate.
    assert torch.equal(
        torch.cat(block, dim=-1).reshape(block_params[1, :, 1].shape),
        block_params[1, :, 1],
    )
    assert torch.equal(torch.cat(final, dim=-1), final_params[1])

    # The sidecar path resolves every step once, with no online projections.
    plans = [plan_timesteps[0, :1], plan_timesteps[1], plan_timesteps[1]]
    model = SimpleNamespace(adaln_cache=cache)
    slots = MiniMaxH3DiTModel.prepare_adaln_plans(model, plans)
    assert slots.dtype == torch.int64
    assert slots.tolist() == [0, 1, 1]
    for slot, plan in zip(slots, plans):
        layers = cache.block_all(cache_plan_index=slot, num_timesteps=plan.numel())
        assert len(layers) == _ARCH.num_layers
        for index, layer in enumerate(layers):
            reference = cache.block(index, slot, plan.numel())
            for got, want in zip(layer, reference):
                assert torch.equal(got, want)
                assert got.stride() == want.stride()
    with pytest.raises(ValueError, match="does not cover"):
        cache.resolve_slots([torch.tensor([9.0])])


def test_online_cache_reset_rebuilds_previously_resident_request_plans(tmp_path):
    """A capacity reset must not drop plans reused by the current request."""
    cache = _online_cache(tmp_path, max_plan_width=1)
    plan_a = torch.tensor([1.0])
    plan_b = torch.tensor([2.0])
    plan_c = torch.tensor([3.0])

    cache.build([plan_a, plan_b], embed=_embed)
    cache.build([plan_a, plan_c], embed=_embed)
    assert cache.stats.built_plans == 3
    assert cache.stats.gpu_hit_plans == 1
    with pytest.raises(ValueError, match="does not cover"):
        cache.lookup(plan_b)
    cache.lookup(plan_a)
    cache.lookup(plan_c)


def test_online_cache_failed_rebuild_can_be_retried(tmp_path):
    """A failed rebuild must not publish a cache hit that blocks its retry."""
    missing_name = "final_layer.adaln_proj.linear.bias"
    cache = _online_cache(tmp_path, omit=missing_name)
    plan_a = torch.tensor([1.0])

    with pytest.raises(KeyError, match=missing_name):
        cache.build([plan_a], embed=_embed)

    _write_online_weights(tmp_path / "model.safetensors")
    cache.build([plan_a], embed=_embed)
    cache.lookup(plan_a)


def test_online_cache_width_rejection_preserves_resident_plans(tmp_path):
    """Rejecting an over-width plan must not evict usable resident plans."""
    cache = _online_cache(tmp_path, max_plan_width=1)
    plan_a = torch.tensor([1.0])
    plan_b = torch.tensor([2.0])
    wide_plan = torch.tensor([3.0, 4.0])

    cache.build([plan_a, plan_b], embed=_embed)
    with pytest.raises(ValueError, match="--minimax-h3-adaln-plan-width"):
        cache.build([wide_plan], embed=_embed)

    cache.lookup(plan_a)
    cache.lookup(plan_b)


def test_online_cache_touches_pure_hits_and_recovers_after_embed_failure(tmp_path):
    cache = _online_cache(tmp_path)
    assert cache._host_tier is None
    a, b, c = [torch.tensor([value]) for value in (0.1, 0.2, 0.3)]
    cache.build([a, b], embed=_embed)
    pointers = (cache.block_params.data_ptr(), cache.final_params.data_ptr())
    cache.build([a], embed=_embed)

    def fail(_):
        raise RuntimeError("embedding failed")

    with pytest.raises(RuntimeError, match="embedding failed"):
        cache.build([c], embed=fail)
    # The touched plan survived. The interrupted slot must not be a hit.
    cache.lookup(a)
    for plan in (b, c):
        with pytest.raises(ValueError, match="does not cover"):
            cache.resolve_slots([plan])
    cache.build([a, c], embed=_embed)
    assert len(set(cache.resolve_slots([a, c]).tolist())) == 2
    assert pointers == (cache.block_params.data_ptr(), cache.final_params.data_ptr())


def test_bf16_online_matches_direct_projection_and_host_refill(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits import (
        minimax_h3_adaln_cache as adaln,
    )

    # Use a deterministic host budget even in a memory-constrained CI container.
    monkeypatch.setattr(adaln, "_host_cache_budget_bytes", lambda: 65536)
    monkeypatch.setattr(adaln, "get_tp_world_size", lambda: 1)
    generator = torch.Generator().manual_seed(2026)
    weights = {}
    for name, width in (
        ("blocks.0", _BLOCK_WIDTH),
        ("blocks.1", _BLOCK_WIDTH),
        ("final_layer", _FINAL_WIDTH),
    ):
        prefix = f"{name}.adaln_proj.linear"
        weights[f"{prefix}.weight"] = torch.randn(
            width, _ARCH.time_embed_dim, generator=generator
        ).bfloat16()
        weights[f"{prefix}.bias"] = torch.randn(width, generator=generator).bfloat16()

    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(path)],
        max_plans=2,
        max_plan_width=4,
        host_cache_bytes=65536,
    )
    cache.load(torch.device("cpu"))
    model = SimpleNamespace(adaln_cache=cache, time_embedder=_embed)
    a, b = torch.tensor([0.25]), torch.tensor([0.5, 0.6, 0.7, 1.0])
    plans = [a, b, a]

    def check():
        slots = MiniMaxH3DiTModel.prepare_adaln_plans(model, plans)
        assert slots[0] == slots[2] and slots[0] != slots[1]
        for plan, slot in zip(plans, slots):
            length = plan.numel()
            embedding = torch.nn.functional.silu(_embed(plan)).bfloat16()
            layers = cache.block_all(cache_plan_index=slot, num_timesteps=length)
            for index, params in enumerate((*layers, cache.final(slot, length))):
                target = f"blocks.{index}" if index < len(layers) else "final_layer"
                prefix = f"{target}.adaln_proj.linear"
                expected = torch.nn.functional.linear(
                    embedding, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"]
                )
                actual = torch.cat(params, dim=-1).reshape_as(expected)
                assert actual.dtype == torch.bfloat16
                assert torch.equal(actual, expected)

    check()
    MiniMaxH3DiTModel.prepare_adaln_plans(
        model, [torch.tensor([0.4]), torch.tensor([0.8])]
    )
    assert cache.rebuilds == 2
    # Remove the synthetic source to prove that the third call uses host pages.
    path.unlink()
    check()
    assert cache.rebuilds == 2
    assert cache.stats.host_hit_plans == 2


def test_host_group_capacity_falls_back_to_rebuild(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits import (
        minimax_h3_adaln_cache as adaln,
    )

    monkeypatch.setattr(adaln, "_host_cache_budget_bytes", lambda: 65536)
    page_bytes = 2 * (_ARCH.num_layers * _BLOCK_WIDTH + _FINAL_WIDTH)
    cache = _online_cache(tmp_path, max_plans=1, host_cache_bytes=page_bytes)
    plan = torch.tensor([0.4, 0.5])
    cache.build([plan], embed=_embed)
    assert cache.stats.host_pressure_skips == 1
    cache.build([torch.tensor([0.7])], embed=_embed)
    cache.build([plan], embed=_embed)
    assert cache.rebuilds == 3
    assert cache.stats.host_hit_plans == 0


@pytest.mark.parametrize("cached", [False, True])
def test_denoise_loop_passes_dynamic_slot_views_only_in_cache_mode(cached):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MiniMaxH3DenoiseBranch,
        minimax_h3_denoise_loop,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
    )

    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=2,
        latent_h=4,
        latent_w=4,
        audio_t=3,
        include_keyframe_cond=False,
    )
    branch = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(3, 4),
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    slots = torch.tensor([3, 1])
    calls = []

    def prepare(plans):
        calls.append("prepare")
        assert [plan.tolist() for plan in plans] == [[0.0], [0.5, 0.75]]
        return slots if cached else None

    def forward(_model, kwargs, step):
        calls.append(step)
        if cached:
            slot = kwargs["adaln_cache_slot"]
            assert slot.shape == () and slot.dtype == torch.int64
            assert slot.data_ptr() == slots[step].data_ptr()
        else:
            assert "adaln_cache_slot" not in kwargs
        return (
            torch.zeros(branch.img_pos.numel(), 96),
            torch.zeros(branch.audio_pos.numel(), 32),
        )

    minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=prepare),
        model_forward=forward,
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=[1.0, 0.5, 0.0],
        sigmas_audio=[1.0, 0.25, 0.0],
        device=torch.device("cpu"),
    )
    assert calls == ["prepare", 0, 1]
