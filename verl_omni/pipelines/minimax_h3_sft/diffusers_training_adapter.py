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
"""MiniMax H3 training adapter for flow-matching SFT on cached latents, text or first/last frames to video and audio.

It follows DiffSynth-Studio's MiniMax H3 SFT (https://github.com/modelscope/DiffSynth-Studio at 974cfa37): the
training step of ``diffsynth/diffusion/flow_match.py`` and ``diffusion/loss.py``, and the keyframe anchors of
``diffsynth/pipelines/minimax_h3_audio_video.py``.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from diffusers import ModelMixin
from tensordict import TensorDict
from verl.utils.torch_dtypes import PrecisionType
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
)

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    build_layout_from_meta,
    h3_sample_model_inputs,
    h3_target_velocities,
    h3_ulysses_forward,
    validate_lora_target_modules,
)
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.utils.dataset.sft_latent_cache_dataset import image_token_blocks
from verl_omni.workers.config import DiffusionModelConfig

__all__ = ["H3SFTInputs", "MiniMaxH3SFT", "h3_sft_training_grid"]

_VIDEO_PATCH_SIZE = (1, 2, 2)  # the H3 DiT's (T, H, W) patch, which packs latents into video rows
_TRAINING_STEPS = 1000  # DiffSynth trains on 1000-step grids for both streams
_TRAINING_SHIFT = 2.22  # DiffSynth's "MiniMax-H3" scheduler template, for video and audio alike
_KEYFRAME_NOISE_AUG = 0.999  # DiffSynth's imgvid_cond_noise_aug: anchor share of the clean keyframe, and its time floor
_KEYFRAME_NOISE_SEED = 42  # the seed DiffSynth's training draws the anchor noise with (model_training/train.py)
_ANCHOR_NAMES = ("first", "last")  # the keyframe_mask slots, in the anchor order of the packed sequence
_PROMPT_KEYS = ("prompt_embeds", "prompt_embeds_mask", "prompt_token_tags")
_NEGATIVE_KEYS = ("negative_prompt_embeds", "negative_prompt_embeds_mask", "negative_prompt_token_tags")
_LATENT_KEYS = ("video_latents", "audio_latents", "latent_meta")
_REFERENCE_KEYS = ("ref_block_meta", "ref_block_count", "condition_audio_rows")


def h3_sft_training_grid() -> tuple[torch.Tensor, torch.Tensor]:
    """DiffSynth's 1000-step MiniMax H3 training sigmas and their time weights ``w(t)``, FP32 ``(1000,)`` each.

    ``sigma = shift * b / (1 + (shift - 1) * b)`` on ``b = linspace(1, 0, 1001)[:-1]``; ``w`` is a Gaussian bump in
    ``1000 * sigma`` around 500, shifted to a minimum of 0 and scaled to sum to 1000.
    """
    base = torch.linspace(1.0, 0.0, _TRAINING_STEPS + 1, dtype=torch.float32)[:-1]
    sigmas = _TRAINING_SHIFT * base / (1 + (_TRAINING_SHIFT - 1) * base)
    timesteps = sigmas * _TRAINING_STEPS
    bump = torch.exp(-2 * ((timesteps - _TRAINING_STEPS / 2) / _TRAINING_STEPS) ** 2)
    shifted = bump - bump.min()
    return sigmas, shifted * (_TRAINING_STEPS / shifted.sum())


@dataclass
class H3SFTInputs:
    """One microbatch's noised inputs, targets and conditioning.

    ``noisy`` and ``targets`` are ``{"video": (B, video rows, width), "audio": (B, audio rows, width)}``; the targets
    are ``noise - x0``. ``sigmas`` and ``time_weight`` are FP32 ``(B,)``. ``prompt`` holds one ``(embeds (L_i, D),
    token tags (L_i,))`` pair per sample, ``negative`` likewise or None. ``anchors`` holds each sample's keyframe
    anchor rows ``(K_i * rows per frame, width)`` and ``keyframe_anchors`` their names in the packed sequence.
    """

    noisy: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    sigmas: torch.Tensor
    time_weight: torch.Tensor
    prompt: list[tuple[torch.Tensor, torch.Tensor]]
    negative: Optional[list[tuple[torch.Tensor, torch.Tensor]]]
    anchors: list[torch.Tensor]
    keyframe_anchors: list[tuple[str, ...]]
    latent_meta: tuple[int, ...]


def _cut_prompts(micro_batch: TensorDict, embeds: str, mask: str, tags: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    lengths = micro_batch[mask].sum(dim=-1).tolist()  # one host sync per microbatch
    return [
        (micro_batch[embeds][index, :length], micro_batch[tags][index, :length]) for index, length in enumerate(lengths)
    ]


def _latent_meta(micro_batch: TensorDict) -> tuple[int, ...]:
    latent_meta = micro_batch["latent_meta"]
    if not torch.all(latent_meta == latent_meta[0]):
        raise ValueError("MiniMax H3 SFT needs one latent geometry per microbatch; bucket the rows by latent_meta.")
    return tuple(int(value) for value in latent_meta[0].tolist())


def _patchify(video: torch.Tensor) -> torch.Tensor:
    """``(1, C, T, H, W)`` latents as ``(rows, C * patch volume)`` video rows."""
    rows = minimax_h3_patchify_video_latent(video, patch_size=_VIDEO_PATCH_SIZE)
    return rows.reshape(-1, rows.shape[-1])


def _keyframe_anchor(clean_rows: torch.Tensor, latent_meta: tuple[int, ...], keyframes: int) -> torch.Tensor:
    """DiffSynth's anchor rows: ``a * clean + (1 - a) * noise`` per keyframe with ``a = 0.999`` in the rows' dtype,
    the noise the first latent frame of a seed-42 draw of shape ``(1, C, T + K, H, W)``, shared by the keyframes.

    In BF16, ``a`` rounds to 1 and the anchor is the clean rows, as in DiffSynth's BF16 training.
    """
    _, _, frames, height, width = latent_meta[:5]
    channels = clean_rows.shape[-1] // (_VIDEO_PATCH_SIZE[1] * _VIDEO_PATCH_SIZE[2])
    generator = torch.Generator("cpu").manual_seed(_KEYFRAME_NOISE_SEED)
    noise = torch.randn((1, channels, frames + keyframes, height, width), generator=generator)[:, :, :1]
    noise_rows = _patchify(noise).to(device=clean_rows.device, dtype=clean_rows.dtype)
    share = torch.tensor(_KEYFRAME_NOISE_AUG, dtype=clean_rows.dtype, device=clean_rows.device)
    rows_per_frame = noise_rows.shape[0]
    return torch.cat(
        [
            share * clean_rows[index * rows_per_frame : (index + 1) * rows_per_frame] + (1.0 - share) * noise_rows
            for index in range(keyframes)
        ]
    )


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="sft_flow")
class MiniMaxH3SFT(DiffusionModelBase):
    """Noise cached H3 latents at one drawn time per sample and predict their velocities, for the SFT engine.

    Rows carry clean latents, precomputed prompt and uncond prompt embeddings and the clean rows of their keyframes,
    so the trainer loads no VAE and no text encoder.
    """

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        """Reject LoRA targets the H3 weight export cannot map, and LoRA masters other than fp32.

        The adapters train as fp32 masters that compute in bf16, as pdmd's do
        (https://github.com/ZeamoxWang/pdmd at 6b6e106, ``src/pdmd/adapters.py:16-27``).

        Raises:
            ValueError: The targets are not an explicit list of mappable H3 modules, or ``lora_dtype`` is not a
                spelling of fp32, or is unset.
        """
        if model_config.lora_rank > 0:
            validate_lora_target_modules(model_config.target_modules)
            if not PrecisionType.is_fp32(model_config.lora_dtype):
                raise ValueError(
                    f"MiniMax H3 SFT trains fp32 LoRA masters; set lora_dtype=fp32, got {model_config.lora_dtype!r}."
                )

    @classmethod
    def preserve_fp32_modules(cls) -> bool:
        """Run every DiT parameter in ``model_dtype``, as DiffSynth trains the DiT in BF16."""
        return False

    @classmethod
    def keep_input_and_buffer_dtypes(cls) -> bool:
        """Keep RoPE's fp32 ``inv_freq`` and the float64 ``position_ids``: bf16 rounds the rotary positions.

        H3's forward casts its latents, text and time embedding to each layer's dtype itself.
        """
        return True

    @classmethod
    def sft_inputs(
        cls, micro_batch: TensorDict, generators: list[torch.Generator], guidance_scale: float
    ) -> H3SFTInputs:
        """Draw each sample's time index, video noise and audio noise, in that order, from its generator, and build
        the noised rows, targets and conditioning.

        The index is uniform over the 1000-step grid and shared by video and audio; the noise is drawn in the latent
        layout, video ``(1, C, T, H, W)`` and audio ``(A, D, T_audio)``, and packed into rows, as DiffSynth draws it.

        Raises:
            KeyError: A latent or prompt key is missing, or an uncond key at ``guidance_scale > 1``.
            ValueError: The microbatch carries a Ref2VA reference, rows of several latent geometries, uncond tags
                that do not show a sample's keyframe images at ``guidance_scale > 1``, or not one generator per row.
        """
        references = [key for key in _REFERENCE_KEYS if key in micro_batch.keys()]
        if references:
            raise ValueError(f"MiniMax H3 SFT trains t2va and fl2va only; the microbatch carries Ref2VA {references}.")
        missing = [key for key in (*_LATENT_KEYS, *_PROMPT_KEYS) if key not in micro_batch.keys()]
        if missing:
            raise KeyError(
                f"MiniMax H3 SFT needs cached latents and prompt embeddings; the microbatch lacks {missing}."
            )
        guided = guidance_scale > 1
        if guided:
            missing = [key for key in _NEGATIVE_KEYS if key not in micro_batch.keys()]
            if missing:
                raise KeyError(
                    f"sft_guidance_scale={guidance_scale} needs each sample's uncond embeddings; the microbatch lacks "
                    f"{missing}."
                )
        if len(generators) != len(micro_batch):
            raise ValueError(f"sft_inputs needs one generator per row: {len(generators)} for {len(micro_batch)}")
        latent_meta = _latent_meta(micro_batch)
        prompt = _cut_prompts(micro_batch, *_PROMPT_KEYS)
        negative = _cut_prompts(micro_batch, *_NEGATIVE_KEYS) if guided else None

        video, audio = micro_batch["video_latents"], micro_batch["audio_latents"]
        frames, height, width, audio_t = latent_meta[2:6]
        rows_per_frame = video.shape[1] // frames
        keyframe_mask = micro_batch.get("keyframe_mask", None)
        anchors, keyframe_anchors = [], []
        for index in range(len(micro_batch)):
            names = (
                ()
                if keyframe_mask is None
                else tuple(
                    name for name, present in zip(_ANCHOR_NAMES, keyframe_mask[index].tolist(), strict=True) if present
                )
            )
            clean = micro_batch["keyframe_latents"][index, : len(names) * rows_per_frame] if names else video[index, :0]
            anchors.append(_keyframe_anchor(clean, latent_meta, len(names)) if names else clean)
            keyframe_anchors.append(names)
            blocks = image_token_blocks(negative[index][1]) if negative is not None else len(names)
            if blocks != len(names):
                raise ValueError(
                    f"Sample {index} has keyframes {list(names)}, but its negative_prompt_token_tags show {blocks} "
                    "image blocks; cache the uncond prompt with the sample's keyframe images."
                )

        sigma_grid, weight_grid = h3_sft_training_grid()
        sigmas, weights, noisy_video, noisy_audio, target_video, target_audio = [], [], [], [], [], []
        video_channels = video.shape[-1] // (_VIDEO_PATCH_SIZE[1] * _VIDEO_PATCH_SIZE[2])
        audio_rows_per_latent = audio.shape[1] // audio_t
        for index, generator in enumerate(generators):
            step = int(torch.randint(0, _TRAINING_STEPS, (1,), generator=generator, device=generator.device))
            video_noise = torch.randn(
                (1, video_channels, frames, height, width), generator=generator, device=generator.device
            )
            audio_noise = torch.randn(
                (audio_rows_per_latent, audio.shape[-1], audio_t), generator=generator, device=generator.device
            )
            video_noise = _patchify(video_noise).to(device=video.device, dtype=video.dtype)
            audio_noise = minimax_h3_pack_audio_latent(audio_noise).reshape(audio.shape[1:])
            audio_noise = audio_noise.to(device=audio.device, dtype=audio.dtype)
            sigmas.append(sigma_grid[step])
            weights.append(weight_grid[step])
            sigma = float(sigma_grid[step])  # a 0-d tensor would round to the latents' BF16; DiffSynth mixes at FP32
            noisy_video.append((1 - sigma) * video[index] + sigma * video_noise)
            noisy_audio.append((1 - sigma) * audio[index] + sigma * audio_noise)
            target_video.append(video_noise - video[index])
            target_audio.append(audio_noise - audio[index])
        return H3SFTInputs(
            noisy={"video": torch.stack(noisy_video), "audio": torch.stack(noisy_audio)},
            targets={"video": torch.stack(target_video), "audio": torch.stack(target_audio)},
            sigmas=torch.stack(sigmas).to(video.device),
            time_weight=torch.stack(weights).to(video.device),
            prompt=prompt,
            negative=negative,
            anchors=anchors,
            keyframe_anchors=keyframe_anchors,
            latent_meta=latent_meta,
        )

    @classmethod
    def sft_predict(cls, module: ModelMixin, inputs: H3SFTInputs, negative: bool) -> dict[str, torch.Tensor]:
        """Run the DiT once per sample on its noised rows, keyframe anchor rows first, under its prompt or, with
        ``negative``, its uncond prompt.

        Video and audio run at DiffSynth's ``t = 1 - timestep / 1000``, computed in double on the FP32
        ``timestep = 1000 * sigma``; anchor rows at ``max(t, 0.999)``.

        Returns:
            The velocities ``z - x0`` of the target rows, with ``inputs.noisy``'s keys and shapes.

        Raises:
            ValueError: ``negative`` is set, but ``inputs`` holds no uncond prompt.
        """
        prompts = inputs.negative if negative else inputs.prompt
        if prompts is None:
            raise ValueError(
                "An uncond prediction needs uncond embeddings; build the inputs at sft_guidance_scale > 1."
            )
        patch_t, patch_h, patch_w = (int(value) for value in module.config["patch_size"])
        timesteps = [1.0 - timestep / 1000.0 for timestep in (inputs.sigmas.float() * 1000).tolist()]
        video_velocities, audio_velocities = [], []
        for index, (prompt_embeds, token_tags) in enumerate(prompts):
            layout = build_layout_from_meta(
                inputs.latent_meta,
                prompt_embeds.shape[0],
                (patch_t, patch_h, patch_w),
                keyframe_anchors=inputs.keyframe_anchors[index],
                text_token_tags=token_tags,
            )
            timestep = timesteps[index]
            video_rows = torch.cat([inputs.anchors[index], inputs.noisy["video"][index]]).unsqueeze(0)
            sample_inputs = h3_sample_model_inputs(
                layout,
                video_rows,
                inputs.noisy["audio"][index : index + 1],
                prompt_embeds.unsqueeze(0),
                video_timestep=timestep,
                audio_timestep=timestep,
                condition_video_timestep=max(timestep, _KEYFRAME_NOISE_AUG),
                condition_audio_timestep=timestep,  # fl2va has no audio condition rows
            )
            video_velocity, audio_velocity = h3_target_velocities(h3_ulysses_forward(module, sample_inputs), layout)
            video_velocities.append(video_velocity)
            audio_velocities.append(audio_velocity)
        return {"video": torch.cat(video_velocities), "audio": torch.cat(audio_velocities)}
