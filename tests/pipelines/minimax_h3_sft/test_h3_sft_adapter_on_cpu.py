# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""The ``(MiniMaxH3Pipeline, sft_flow)`` adapter on a tiny H3: noise, time, targets, keyframe anchors, refusals.

Each check writes DiffSynth-Studio's formula itself (974cfa37): ``diffusion/loss.py:70-72`` (one index per sample
for its video and audio sigmas), ``diffusion/flow_match.py:409-419`` (``x_t`` and the target),
``pipelines/minimax_h3_audio_video.py:450-462`` (the keyframe anchor and its seed-42 noise) and ``:1008`` (anchor
rows at time ``max(t_video, 0.999)``).
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from verl.utils.torch_dtypes import BFLOAT_LIST, FLOAT_LIST, HALF_LIST
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
)

import verl_omni.pipelines  # noqa: F401  (registers the adapters)
from tests.pipelines.minimax_h3_sft.h3_sft_fixtures import (
    ARCHITECTURE,
    AUDIO_WIDTH,
    LATENT_META,
    ROWS_PER_FRAME,
    VIDEO_WIDTH,
    micro_batch,
    reference_grid,
    sft_row,
    tiny_h3,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import H3_LORA_TARGETS
from verl_omni.pipelines.model_base import DiffusionModelBase

_, AUDIO_ROWS, FRAMES, HEIGHT, WIDTH, AUDIO_T = LATENT_META
VIDEO_CHANNELS = VIDEO_WIDTH // 4  # patch 1x2x2


def _adapter() -> Any:
    return DiffusionModelBase.peek_class(ARCHITECTURE, "sft_flow")


def _generators(seeds):
    return [torch.Generator().manual_seed(seed) for seed in seeds]


def _reference_draw(seed: int):
    """One sample's draws in the adapter's documented order: the time index, then the video noise in DiffSynth's
    latent layout ``(1, C, T, H, W)``, then the audio noise ``(A, D, T_audio)``, each packed into rows."""
    generator = torch.Generator().manual_seed(seed)
    index = int(torch.randint(0, 1000, (1,), generator=generator))
    video = torch.randn((1, VIDEO_CHANNELS, FRAMES, HEIGHT, WIDTH), generator=generator)
    audio = torch.randn((AUDIO_ROWS // AUDIO_T, AUDIO_WIDTH, AUDIO_T), generator=generator)
    patch = (1, 2, 2)
    video_rows = minimax_h3_patchify_video_latent(video, patch_size=patch).reshape(-1, VIDEO_WIDTH)
    return index, video_rows, minimax_h3_pack_audio_latent(audio).reshape(-1, AUDIO_WIDTH)


def _record_dit_calls(module) -> list[dict]:
    calls = []
    module.register_forward_pre_hook(
        lambda _module, args, kwargs: calls.append({**kwargs, "_grad": torch.is_grad_enabled()}), with_kwargs=True
    )
    return calls


def test_the_adapter_is_registered_under_the_loss_key():
    assert _adapter() is not None


def test_the_training_grid_is_diffsynths_shift_2_22_grid_with_its_time_weights():
    from verl_omni.pipelines.minimax_h3_sft.diffusers_training_adapter import h3_sft_training_grid

    sigmas, weights = h3_sft_training_grid()
    reference_sigmas, reference_weights = reference_grid()
    torch.testing.assert_close(sigmas, reference_sigmas, rtol=0, atol=0)
    torch.testing.assert_close(weights, reference_weights, rtol=1e-6, atol=1e-6)


def test_each_sample_draws_one_index_shared_by_its_video_and_audio():
    """A batch of 2 with a seeded draw: each sample's sigmas, x_t, target and weight follow its own index."""
    rows = [sft_row(seed=1), sft_row(seed=2)]
    batch = micro_batch(rows)
    seeds = (11, 12)
    inputs = _adapter().sft_inputs(batch, _generators(seeds), guidance_scale=1.0)
    sigmas, weights = reference_grid()
    indices = []
    for sample, (row, seed) in enumerate(zip(rows, seeds, strict=True)):
        index, video_noise, audio_noise = _reference_draw(seed)
        indices.append(index)
        sigma = sigmas[index]
        assert inputs.sigmas[sample].item() == sigma.item()
        assert inputs.time_weight[sample].item() == pytest.approx(weights[index].item(), rel=1e-6)
        torch.testing.assert_close(
            inputs.noisy["video"][sample], (1 - sigma) * row["video_latents"] + sigma * video_noise, rtol=0, atol=0
        )
        torch.testing.assert_close(
            inputs.noisy["audio"][sample], (1 - sigma) * row["audio_latents"] + sigma * audio_noise, rtol=0, atol=0
        )
        torch.testing.assert_close(inputs.targets["video"][sample], video_noise - row["video_latents"], rtol=0, atol=0)
        torch.testing.assert_close(inputs.targets["audio"][sample], audio_noise - row["audio_latents"], rtol=0, atol=0)
    assert indices[0] != indices[1], "the fixture seeds must draw two different indices"


def _bf16_row(seed: int) -> dict[str, torch.Tensor]:
    row = sft_row(seed=seed)
    return {**row, "video_latents": row["video_latents"].bfloat16(), "audio_latents": row["audio_latents"].bfloat16()}


def test_bf16_latents_are_noised_at_the_fp32_sigma():
    """``flow_match.py:409-415``: DiffSynth's sigma is a CPU FP32 scalar, which a CUDA kernel reads at FP32 against
    BF16 latents (a Python float does the same on any device); a 0-d tensor sigma would be rounded to BF16 first."""
    rows = [_bf16_row(seed) for seed in (1, 2)]
    seeds = (11, 12)
    inputs = _adapter().sft_inputs(micro_batch(rows), _generators(seeds), guidance_scale=1.0)
    sigmas, _ = reference_grid()
    for sample, (row, seed) in enumerate(zip(rows, seeds, strict=True)):
        index, video_noise, audio_noise = _reference_draw(seed)
        sigma = float(sigmas[index])
        assert torch.tensor(sigma).bfloat16().item() != sigma, "the fixture sigma must not be exact in BF16"
        video, audio = row["video_latents"], row["audio_latents"]
        expected_video = (1 - sigma) * video + sigma * video_noise.bfloat16()
        expected_audio = (1 - sigma) * audio + sigma * audio_noise.bfloat16()
        torch.testing.assert_close(inputs.noisy["video"][sample], expected_video, rtol=0, atol=0)
        torch.testing.assert_close(inputs.noisy["audio"][sample], expected_audio, rtol=0, atol=0)


def test_the_dit_time_is_one_minus_the_fp32_timestep_over_1000_in_double():
    """``loss.py:71`` and ``minimax_h3_audio_video.py:968``: ``t = 1.0 - float(timestep) / 1000`` in double on the
    FP32 ``timestep = 1000 * sigma``, then an FP32 row time, as are the anchor rows' ``max(t, 0.999)`` (``:1008``)."""
    module = tiny_h3()
    calls = _record_dit_calls(module)
    seeds = tuple(range(21, 29))
    rows = [sft_row((0, -1), seed=seed) for seed in seeds]
    adapter = _adapter()
    inputs = adapter.sft_inputs(micro_batch(rows), _generators(seeds), guidance_scale=1.0)
    with torch.no_grad():
        adapter.sft_predict(module, inputs, negative=False)
    sigmas, _ = reference_grid()
    fp32_path_differs = False
    for call, seed in zip(calls, seeds, strict=True):
        index, _, _ = _reference_draw(seed)
        timestep = sigmas[index] * 1000  # FP32, as DiffSynth's scheduler.timesteps
        t = 1.0 - float(timestep) / 1000
        expected = torch.tensor(sorted({t, max(t, 0.999)}), dtype=torch.float32)
        torch.testing.assert_close(call["timestep"], expected, rtol=0, atol=0)
        fp32_path_differs |= (1 - timestep / 1000).item() != torch.tensor(t, dtype=torch.float32).item()
    assert fp32_path_differs, "the fixture seeds must include a sigma whose FP32 and double times differ"


def test_the_dit_runs_at_one_minus_sigma_for_video_and_audio_of_each_sample():
    """``minimax_h3_audio_video.py:968``: H3's data-fraction time ``t = 1 - timestep / 1000``, the same for both
    streams."""
    module = tiny_h3()
    calls = _record_dit_calls(module)
    batch = micro_batch([sft_row(seed=1), sft_row(seed=2)])
    adapter = _adapter()
    inputs = adapter.sft_inputs(batch, _generators((11, 12)), guidance_scale=1.0)
    with torch.no_grad():
        prediction = adapter.sft_predict(module, inputs, negative=False)
    assert len(calls) == 2
    for sample, call in enumerate(calls):
        expected = 1.0 - inputs.sigmas[sample].item()
        assert call["timestep"].tolist() == pytest.approx([expected])
    assert prediction["video"].shape == (2, LATENT_META[0], VIDEO_WIDTH)
    assert prediction["audio"].shape == (2, AUDIO_ROWS, AUDIO_WIDTH)


def _reference_anchor(clean_rows: torch.Tensor, keyframes: int) -> torch.Tensor:
    """``minimax_h3_audio_video.py:450-462``: seed-42 noise of shape ``(1, C, T + K, H, W)``, its first latent frame,
    and ``0.999 * clean + 0.001 * noise`` for each keyframe, at ``imgvid_cond_noise_aug = 0.999`` in the rows' dtype."""
    generator = torch.Generator("cpu").manual_seed(42)
    noise = torch.randn((1, VIDEO_CHANNELS, FRAMES + keyframes, HEIGHT, WIDTH), generator=generator)[:, :, :1]
    noise_rows = minimax_h3_patchify_video_latent(noise, patch_size=(1, 2, 2)).reshape(-1, VIDEO_WIDTH)
    noise_rows = noise_rows.to(clean_rows.dtype)
    ts = torch.tensor(0.999, dtype=clean_rows.dtype)
    parts = [
        ts * clean_rows[index * ROWS_PER_FRAME : (index + 1) * ROWS_PER_FRAME] + (1.0 - ts) * noise_rows
        for index in range(keyframes)
    ]
    return torch.cat(parts)


@pytest.mark.parametrize("keyframe_indices", [(0,), (-1,), (0, -1)])
def test_keyframe_anchors_follow_diffsynth_with_its_seed_42_noise(keyframe_indices):
    row = sft_row(keyframe_indices, seed=3)
    inputs = _adapter().sft_inputs(micro_batch([row]), _generators((5,)), guidance_scale=1.0)
    expected = _reference_anchor(row["keyframe_latents"], len(keyframe_indices))
    torch.testing.assert_close(inputs.anchors[0], expected, rtol=0, atol=0)
    assert not torch.equal(inputs.anchors[0], row["keyframe_latents"]), "fp32 anchors carry the 0.001 noise share"


def test_an_anchor_is_fixed_per_row_not_drawn_per_step():
    row = sft_row((0, -1), seed=3)
    adapter = _adapter()
    first = adapter.sft_inputs(micro_batch([row]), _generators((5,)), guidance_scale=1.0)
    second = adapter.sft_inputs(micro_batch([row], first_sample=7), _generators((99,)), guidance_scale=1.0)
    assert first.sigmas[0] != second.sigmas[0]
    torch.testing.assert_close(first.anchors[0], second.anchors[0], rtol=0, atol=0)


def test_anchor_rows_go_before_the_video_rows_at_time_max_t_and_0_999_and_stay_out_of_the_prediction():
    module = tiny_h3()
    calls = _record_dit_calls(module)
    keyframed, plain = sft_row((0, -1), seed=3), sft_row(seed=4)
    adapter = _adapter()
    inputs = adapter.sft_inputs(micro_batch([keyframed, plain]), _generators((5, 6)), guidance_scale=1.0)
    with torch.no_grad():
        prediction = adapter.sft_predict(module, inputs, negative=False)
    anchor_rows = 2 * ROWS_PER_FRAME
    hidden = calls[0]["hidden_states"][0]
    torch.testing.assert_close(hidden[:anchor_rows], inputs.anchors[0], rtol=0, atol=0)
    torch.testing.assert_close(hidden[anchor_rows:], inputs.noisy["video"][0], rtol=0, atol=0)
    t_video = 1.0 - inputs.sigmas[0].item()
    timesteps = calls[0]["timestep"][calls[0]["timestep_indices"]]
    video_positions = calls[0]["video_indices"]
    assert timesteps[video_positions[:anchor_rows]].tolist() == pytest.approx([max(t_video, 0.999)] * anchor_rows)
    assert timesteps[video_positions[anchor_rows:]].tolist() == pytest.approx([t_video] * LATENT_META[0])
    assert calls[1]["hidden_states"].shape[1] == LATENT_META[0], "a sample without keyframes has no anchor rows"
    assert prediction["video"].shape == (2, LATENT_META[0], VIDEO_WIDTH)


def test_the_uncond_prediction_uses_the_negative_prompt_and_the_same_noisy_rows_and_time():
    module = tiny_h3()
    calls = _record_dit_calls(module)
    row = sft_row((0,), seed=3)
    adapter = _adapter()
    inputs = adapter.sft_inputs(micro_batch([row]), _generators((5,)), guidance_scale=4.0)
    with torch.no_grad():
        adapter.sft_predict(module, inputs, negative=False)
        adapter.sft_predict(module, inputs, negative=True)
    positive, negative = calls
    torch.testing.assert_close(positive["encoder_hidden_states"][0], row["prompt_embeds"], rtol=0, atol=0)
    torch.testing.assert_close(negative["encoder_hidden_states"][0], row["negative_prompt_embeds"], rtol=0, atol=0)
    torch.testing.assert_close(positive["hidden_states"], negative["hidden_states"], rtol=0, atol=0)
    torch.testing.assert_close(positive["timestep"], negative["timestep"], rtol=0, atol=0)


@pytest.mark.parametrize("keyframe_indices", [(), (0,), (-1,), (0, -1)])
def test_keyframes_are_accepted_per_sample_as_diffsynth_parses_them(keyframe_indices):
    rows = [sft_row(keyframe_indices, seed=3), sft_row(seed=4)]
    inputs = _adapter().sft_inputs(micro_batch(rows), _generators((5, 6)), guidance_scale=4.0)
    assert inputs.anchors[0].shape[0] == len(keyframe_indices) * ROWS_PER_FRAME
    assert inputs.anchors[1].shape[0] == 0


def _refused(batch, match, guidance_scale=4.0):
    with pytest.raises((KeyError, ValueError), match=match):
        _adapter().sft_inputs(batch, _generators(range(len(batch))), guidance_scale=guidance_scale)


@pytest.mark.parametrize("key", ["negative_prompt_embeds", "negative_prompt_token_tags"])
def test_guidance_without_uncond_embeddings_is_refused_by_name(key):
    batch = micro_batch([sft_row(seed=1)])
    del batch[key]
    _refused(batch, key)


def test_guidance_with_uncond_tags_that_miss_the_keyframe_images_is_refused():
    _refused(micro_batch([sft_row((0, -1), seed=1, uncond_keyframes=0)]), "negative_prompt_token_tags")


def test_without_guidance_the_uncond_embeddings_are_not_needed():
    batch = micro_batch([sft_row(seed=1)])
    for key in ("negative_prompt_embeds", "negative_prompt_embeds_mask", "negative_prompt_token_tags"):
        del batch[key]
    inputs = _adapter().sft_inputs(batch, _generators((0,)), guidance_scale=1.0)
    assert inputs.negative is None


@pytest.mark.parametrize("key", ["prompt_embeds", "prompt_token_tags"])
def test_a_microbatch_without_precomputed_prompt_embeddings_is_refused_by_name(key):
    batch = micro_batch([sft_row(seed=1)])
    del batch[key]
    _refused(batch, key)


@pytest.mark.parametrize("key", ["ref_block_meta", "ref_block_count"])
def test_a_ref2va_reference_block_is_refused_by_name(key):
    batch = micro_batch([sft_row(seed=1)])
    batch[key] = torch.zeros(1, 1, dtype=torch.long)
    _refused(batch, key)


def _lora_config(lora_dtype) -> SimpleNamespace:
    return SimpleNamespace(lora_rank=4, target_modules=sorted(H3_LORA_TARGETS), lora_dtype=lora_dtype)


@pytest.mark.parametrize("lora_dtype", [None, "mixed", *BFLOAT_LIST, *HALF_LIST], ids=str)
def test_a_lora_dtype_other_than_fp32_is_refused_by_name(lora_dtype):
    with pytest.raises(ValueError, match="lora_dtype"):
        _adapter().validate_lora_config(_lora_config(lora_dtype))


@pytest.mark.parametrize("lora_dtype", FLOAT_LIST, ids=str)
def test_every_spelling_verl_maps_to_fp32_is_accepted(lora_dtype):
    _adapter().validate_lora_config(_lora_config(lora_dtype))
