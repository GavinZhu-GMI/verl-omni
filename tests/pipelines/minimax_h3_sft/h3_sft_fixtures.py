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
"""SFT microbatches for a tiny MiniMax H3, and the DiffSynth-Studio reference formulas the tests check against.

The reference is DiffSynth-Studio at 974cfa37; each formula names the lines it is written from.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig
from tensordict import TensorDict
from verl.workers.config import FSDPOptimizerConfig

from tests.model_merger.model_fixtures import tiny_transformer
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import H3_LORA_TARGETS, TEXT_TAG, VIDEO_TAG

ARCHITECTURE = "MiniMaxH3Pipeline"
TEXT_DIM = 16  # the tiny H3's text_dim
# 4 video rows (1 latent frame of 4x4 with 2x2 patches), 6 audio rows (3 audio latents of 2 rows each)
LATENT_META = (4, 6, 1, 4, 4, 3)
ROWS_PER_FRAME = 4
VIDEO_WIDTH = 16  # in_channels 4 x patch 1x2x2
AUDIO_WIDTH = 4  # audio_in_channels
IMAGE_TOKENS = 2  # image tokens per keyframe in the fixture's token tags


def reference_grid(shift: float = 2.22) -> tuple[torch.Tensor, torch.Tensor]:
    """The 1000-step training sigmas and time weights of DiffSynth's MiniMax-H3 scheduler.

    ``flow_match.py:341-346`` (``set_timesteps_minimax_h3`` at 1000 steps) and ``:365-375`` (``set_training_weight``,
    1000 steps, so the empirical branch does not run).
    """
    base = torch.linspace(1.0, 0.0, 1001, dtype=torch.float32)[:-1]
    sigmas = shift * base / (1 + (shift - 1) * base)
    x = sigmas * 1000
    y = torch.exp(-2 * ((x - 1000 / 2) / 1000) ** 2)
    y_shifted = y - y.min()
    weights = y_shifted * (1000 / y_shifted.sum())
    return sigmas, weights


def reference_loss(pred, uncond, target, weight, scale, audio_weight) -> torch.Tensor:
    """``loss.py:105-117`` for one sample: ``pred``, ``uncond`` and ``target`` are ``{"video", "audio"}`` dicts."""
    total = 0.0
    for name, modality_weight in (("video", 1.0), ("audio", audio_weight)):
        prediction = pred[name]
        if scale > 1.0:
            prediction = (prediction + (scale - 1.0) * uncond[name]) / scale
        total = (
            total + torch.nn.functional.mse_loss(prediction.float(), target[name].float()) * weight * modality_weight
        )
    return total


def musubi_loss(pred, uncond, target, weight, scale, audio_weight) -> torch.Tensor:
    """musubi's guidance loss ``MSE(pred, u + s * (v - u))``, with the same time weight and audio weight."""
    total = 0.0
    for name, modality_weight in (("video", 1.0), ("audio", audio_weight)):
        guided = uncond[name] + scale * (target[name] - uncond[name])
        total = total + torch.nn.functional.mse_loss(pred[name].float(), guided.float()) * weight * modality_weight
    return total


def tiny_h3(lora: bool = True, seed: int = 100) -> torch.nn.Module:
    """The tiny H3 on native attention; with ``lora``, a ``default`` LoRA on the H3 targets whose ``lora_B`` is random,
    so that LoRA on differs from LoRA off."""
    module = tiny_transformer(ARCHITECTURE)
    module.set_attention_backend("native")
    if lora:
        module.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=sorted(H3_LORA_TARGETS)))
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, parameter in module.named_parameters():
                if ".lora_B." in name:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
        module.set_adapter("default")
    module.eval()
    return module


def _tags(text_tokens: int, keyframes: int) -> torch.Tensor:
    """``presentation_fl2va``'s tags: per keyframe a text label and a block of image tokens, tagged as video, then the
    prompt (``minimax_h3_text_encoder.py:140-169``)."""
    tags = []
    for _ in range(keyframes):
        tags += [TEXT_TAG] + [VIDEO_TAG] * IMAGE_TOKENS
    return torch.tensor(tags + [TEXT_TAG] * text_tokens, dtype=torch.long)


def sft_row(
    keyframe_indices: tuple[int, ...] = (), text_tokens: int = 3, seed: int = 0, uncond_keyframes: int | None = None
) -> dict[str, torch.Tensor]:
    """One cached SFT row, as the dataset yields it; ``uncond_keyframes`` overrides the image blocks of its uncond
    tags (default: one per keyframe)."""
    generator = torch.Generator().manual_seed(seed)
    keyframes = len(keyframe_indices)
    uncond_keyframes = keyframes if uncond_keyframes is None else uncond_keyframes
    prompt_tags = _tags(text_tokens, keyframes)
    negative_tags = _tags(1, uncond_keyframes)
    row = {
        "video_latents": torch.randn(LATENT_META[0], VIDEO_WIDTH, generator=generator),
        "audio_latents": torch.randn(LATENT_META[1], AUDIO_WIDTH, generator=generator),
        "latent_meta": torch.tensor(LATENT_META),
        "prompt_embeds": torch.randn(prompt_tags.shape[0], TEXT_DIM, generator=generator),
        "prompt_token_tags": prompt_tags,
        "negative_prompt_embeds": torch.randn(negative_tags.shape[0], TEXT_DIM, generator=generator),
        "negative_prompt_token_tags": negative_tags,
    }
    if keyframes:
        row["keyframe_latents"] = torch.randn(keyframes * ROWS_PER_FRAME, VIDEO_WIDTH, generator=generator)
        row["keyframe_indices"] = torch.tensor(keyframe_indices, dtype=torch.long)
    return row


def micro_batch(rows: list[dict[str, torch.Tensor]], first_sample: int = 0) -> TensorDict:
    """Collate ``rows`` as the SFT loader does, with ``global_sample`` counting from ``first_sample``."""
    from verl_omni.utils.dataset.sft_latent_cache_dataset import collate_sft_rows

    batch = collate_sft_rows(rows)
    batch["global_sample"] = torch.arange(first_sample, first_sample + len(rows))
    return batch


def make_sft_engine(module: torch.nn.Module, lr: float = 1e-3, seed: int = 3):
    """Return the SFT engine over ``module`` with its optimizer built, on the CPU.

    The engine runs its own ``__init__`` and optimizer build; only the base engine's device-mesh setup and model load
    are replaced, so the caller owns the module, plain or FSDP2.
    """
    from verl_omni.workers.engine.fsdp import sft_impl
    from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine
    from verl_omni.workers.engine.fsdp.sft_impl import SFTDiffusersFSDPEngine

    def base_init(engine, model_config, engine_config, optimizer_config, checkpoint_config):
        engine.model_config = model_config
        engine.engine_config = engine_config
        engine.optimizer_config = optimizer_config
        engine.checkpoint_config = checkpoint_config
        engine.rank = 0
        engine.ulysses_device_mesh = None
        engine.ulysses_sequence_parallel_size = 1
        engine._is_offload_param = engine._is_offload_optimizer = False

    def base_build_model_optimizer(engine):
        engine.module = module
        engine.optimizer = engine._build_optimizer(module)
        engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)

    sft_impl.get_device_id = lambda: torch.device("cpu")
    optimizer = FSDPOptimizerConfig(
        lr=lr, weight_decay=0.0, betas=(0.9, 0.999), clip_grad=1.0, lr_warmup_steps=-1, total_training_steps=100
    )
    model_config = SimpleNamespace(architecture=ARCHITECTURE, algorithm="sft_flow", external_lib=None, lora_rank=4)
    with (
        patch.object(DiffusersFSDPEngine, "__init__", base_init),
        patch.object(DiffusersFSDPEngine, "_build_model_optimizer", base_build_model_optimizer),
    ):
        engine = SFTDiffusersFSDPEngine(
            model_config,
            SimpleNamespace(strategy="fsdp2", forward_only=False, seed=seed, ulysses_sequence_parallel_size=1),
            optimizer,
            None,
        )
        engine._build_model_optimizer()
    return engine


__all__ = [
    "make_sft_engine",
    "ARCHITECTURE",
    "AUDIO_WIDTH",
    "LATENT_META",
    "ROWS_PER_FRAME",
    "TEXT_DIM",
    "VIDEO_WIDTH",
    "micro_batch",
    "musubi_loss",
    "reference_grid",
    "reference_loss",
    "sft_row",
    "tiny_h3",
]
