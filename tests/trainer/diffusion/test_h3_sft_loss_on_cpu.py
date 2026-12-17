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
"""The ``sft_flow`` loss against DiffSynth-Studio's ``FlowMatchSFTMiniMaxH3AudioVideoLoss``, and the SFT engine's
guidance forward on a tiny H3.

The reference formulas are written in ``tests/pipelines/minimax_h3_sft/h3_sft_fixtures.py`` from DiffSynth-Studio at
974cfa37 (``diffusion/loss.py:66-118``, ``diffusion/flow_match.py:365-375``); no test imports the code it checks to
build its expectation.
"""

from typing import Any

import pytest
import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu

import verl_omni.pipelines  # noqa: F401  (registers the adapters)
from tests.pipelines.minimax_h3_sft.h3_sft_fixtures import (
    make_sft_engine,
    micro_batch,
    musubi_loss,
    reference_loss,
    sft_row,
    tiny_h3,
)
from verl_omni.trainer.diffusion.diffusion_algos import SFTFlowLoss, get_diffusion_loss_fn
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss

AUDIO_WEIGHT = 0.7


def make_actor(audio_weight: float = AUDIO_WEIGHT) -> DiffusionActorConfig:
    return DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(loss_mode="sft_flow", audio_weight=audio_weight),
    )


def fixed_tensors(batch: int, seed: int = 0, uncond: bool = True):
    generator = torch.Generator().manual_seed(seed)

    def pair():
        return {
            "video": torch.randn(batch, 4, 16, generator=generator),
            "audio": torch.randn(batch, 6, 4, generator=generator),
        }

    weight = torch.rand(batch, generator=generator) + 0.5
    return pair(), (pair() if uncond else None), pair(), weight


def loss_data(target, weight, scale, accumulation=1) -> TensorDict:
    data = TensorDict(
        {"video_target": target["video"], "audio_target": target["audio"], "time_weight": weight},
        batch_size=[weight.shape[0]],
    )
    tu.assign_non_tensor(data, sft_guidance_scale=scale, gradient_accumulation_steps=accumulation, sp_size=1)
    return data


def model_output(pred, uncond):
    return {"prediction": pred} | ({} if uncond is None else {"uncond_prediction": uncond})


def sample(tensors: dict, index: int) -> dict:
    return {name: value[index : index + 1] for name, value in tensors.items()}


def test_the_loss_is_registered_under_sft_flow():
    assert isinstance(get_diffusion_loss_fn("sft_flow"), SFTFlowLoss)
    assert DiffusionLossConfig(loss_mode="sft_flow").loss_mode == "sft_flow"


@pytest.mark.parametrize("scale", [1.0, 4.0])
@pytest.mark.parametrize("batch", [1, 2])
def test_the_loss_equals_diffsynths_reference_on_fixed_tensors(batch, scale):
    """C1: each sample's loss is DiffSynth's; a batch averages its samples."""
    pred, uncond, target, weight = fixed_tensors(batch, uncond=scale > 1)
    loss, _ = diffusion_loss(
        config=make_actor(), model_output=model_output(pred, uncond), data=loss_data(target, weight, scale)
    )
    expected = torch.stack(
        [
            reference_loss(
                sample(pred, index),
                None if uncond is None else sample(uncond, index),
                sample(target, index),
                weight[index],
                scale,
                AUDIO_WEIGHT,
            )
            for index in range(batch)
        ]
    ).mean()
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)


def test_the_loss_is_computed_in_fp32_from_bf16_predictions():
    pred, uncond, target, weight = fixed_tensors(1)
    as_bf16 = {name: value.bfloat16() for name, value in pred.items()}
    loss, _ = diffusion_loss(
        config=make_actor(), model_output=model_output(as_bf16, uncond), data=loss_data(target, weight, 4.0)
    )
    expected = reference_loss(as_bf16, uncond, target, weight[0], 4.0, AUDIO_WEIGHT)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)


def test_at_scale_1_the_loss_is_the_plain_flow_loss():
    """C2: ``w(t) * MSE(pred, v)`` plus the audio term."""
    pred, _, target, weight = fixed_tensors(1, uncond=False)
    loss, _ = diffusion_loss(
        config=make_actor(), model_output=model_output(pred, None), data=loss_data(target, weight, 1.0)
    )
    plain = weight[0] * (
        torch.nn.functional.mse_loss(pred["video"], target["video"])
        + AUDIO_WEIGHT * torch.nn.functional.mse_loss(pred["audio"], target["audio"])
    )
    torch.testing.assert_close(loss, plain, rtol=1e-6, atol=1e-7)


def test_the_guidance_scale_and_the_uncond_prediction_come_together():
    pred, uncond, target, weight = fixed_tensors(1)
    with pytest.raises(ValueError, match="uncond_prediction"):
        diffusion_loss(config=make_actor(), model_output=model_output(pred, None), data=loss_data(target, weight, 4.0))
    with pytest.raises(ValueError, match="uncond_prediction"):
        diffusion_loss(
            config=make_actor(), model_output=model_output(pred, uncond), data=loss_data(target, weight, 1.0)
        )
    with pytest.raises(ValueError, match="sft_guidance_scale"):
        diffusion_loss(config=make_actor(), model_output=model_output(pred, None), data=loss_data(target, weight, 0.5))


def test_the_gradient_reaches_pred_as_the_reference_s_and_not_the_uncond_prediction():
    """C3: d loss / d pred equals the reference's; ``u`` receives none."""
    pred, uncond, target, weight = fixed_tensors(1)
    assert uncond is not None
    pred = {name: value.clone().requires_grad_(True) for name, value in pred.items()}
    uncond = {name: value.clone().requires_grad_(True) for name, value in uncond.items()}
    loss, _ = diffusion_loss(
        config=make_actor(), model_output=model_output(pred, uncond), data=loss_data(target, weight, 4.0)
    )
    loss.backward()
    reference_pred = {name: value.detach().clone().requires_grad_(True) for name, value in pred.items()}
    reference_loss(
        reference_pred, {k: v.detach() for k, v in uncond.items()}, target, weight[0], 4.0, AUDIO_WEIGHT
    ).backward()
    for name in ("video", "audio"):
        torch.testing.assert_close(pred[name].grad, reference_pred[name].grad, rtol=1e-6, atol=1e-9)
        assert uncond[name].grad is None


@pytest.mark.parametrize("scale", [2.0, 4.0])
def test_the_loss_times_s_squared_is_musubis_guidance_loss(scale):
    """C4: ``s^2 * MSE((pred + (s - 1) u) / s, v) = MSE(pred, u + s (v - u))``."""
    pred, uncond, target, weight = fixed_tensors(1, seed=3)
    loss, _ = diffusion_loss(
        config=make_actor(), model_output=model_output(pred, uncond), data=loss_data(target, weight, scale)
    )
    expected = musubi_loss(pred, uncond, target, weight[0], scale, AUDIO_WEIGHT)
    torch.testing.assert_close(loss * scale**2, expected, rtol=1e-5, atol=1e-6)


# --- the engine's guidance forward on a tiny H3 (C2, C3) ---


def _record_dit_calls(module) -> list[dict]:
    calls = []

    def record(_module, args, kwargs):
        lora_layers = [layer for layer in module.modules() if isinstance(layer, BaseTunerLayer)]
        disabled = all(layer.disable_adapters for layer in lora_layers)
        active = {layer.active_adapters[0] for layer in lora_layers}
        calls.append(
            {
                "grad": torch.is_grad_enabled(),
                "adapter": None if disabled else active.pop(),
                "text": kwargs["encoder_hidden_states"].detach().clone(),
            }
        )

    module.register_forward_pre_hook(record, with_kwargs=True)
    return calls


def _engine_batch(rows, scale: float) -> TensorDict:
    batch = micro_batch(rows)
    tu.assign_non_tensor(
        batch, sft_update=0, sft_guidance_scale=scale, micro_batch_size_per_gpu=len(rows), use_dynamic_bsz=False
    )
    return batch


def _recording_loss(seen: list):
    def loss_function(model_output, data, dp_group=None):
        seen.append({"model_output": model_output, "data": data})
        loss, metrics = diffusion_loss(config=make_actor(), model_output=model_output, data=data)
        return loss, metrics

    return loss_function


def test_at_scale_1_the_engine_runs_the_model_once_per_sample():
    """C2: no uncond forward."""
    module = tiny_h3()
    calls = _record_dit_calls(module)
    engine = make_sft_engine(module)
    engine.forward_backward_batch(_engine_batch([sft_row(seed=1), sft_row(seed=2)], 1.0), _recording_loss([]))
    assert len(calls) == 2
    assert all(call["grad"] for call in calls)


def test_at_scale_above_1_the_uncond_forward_runs_without_gradient_under_the_trained_adapter():
    """C3: the uncond forward runs first, under ``torch.no_grad`` and the same LoRA as the conditional one; with
    ``lora_B`` random, its prediction differs from the adapter-off one."""
    module = tiny_h3()
    calls = _record_dit_calls(module)
    engine = make_sft_engine(module)
    row = sft_row((0, -1), seed=1)
    seen: list = []
    engine.forward_backward_batch(_engine_batch([row], 4.0), _recording_loss(seen))
    uncond_call, cond_call = calls
    assert not uncond_call["grad"] and cond_call["grad"]
    assert uncond_call["adapter"] == cond_call["adapter"] == "default"
    torch.testing.assert_close(uncond_call["text"][0], row["negative_prompt_embeds"], rtol=0, atol=0)
    torch.testing.assert_close(cond_call["text"][0], row["prompt_embeds"], rtol=0, atol=0)

    uncond = seen[0]["model_output"]["uncond_prediction"]
    assert all(not value.requires_grad for value in uncond.values())
    from verl_omni.pipelines.model_base import DiffusionModelBase

    adapter: Any = DiffusionModelBase.peek_class("MiniMaxH3Pipeline", "sft_flow")
    keys = engine.draw_keys(0, (0,))
    inputs = adapter.sft_inputs(micro_batch([row]), keys.generators("sft", "cpu"), guidance_scale=4.0)
    with torch.no_grad(), engine.disable_adapter():
        adapter_off = adapter.sft_predict(module, inputs, negative=True)
    with torch.no_grad():
        adapter_on = adapter.sft_predict(module, inputs, negative=True)
    torch.testing.assert_close(uncond["video"], adapter_on["video"], rtol=0, atol=0)
    assert not torch.allclose(uncond["video"], adapter_off["video"])


def test_microbatches_of_one_give_the_gradient_of_one_microbatch_of_two():
    """The engine divides each microbatch's loss by the number of microbatches, so the split does not scale the
    gradient: equal draws (same ``sft_update`` and ``global_sample``) give equal LoRA gradients."""
    rows = [sft_row((0,), seed=1), sft_row(seed=2)]
    gradients = []
    for micro_batch_size in (1, 2):
        module = tiny_h3()
        engine = make_sft_engine(module)
        batch = _engine_batch(rows, 4.0)
        tu.assign_non_tensor(batch, micro_batch_size_per_gpu=micro_batch_size)
        engine.forward_backward_batch(batch, _recording_loss([]))
        gradients.append(
            {name: param.grad.clone() for name, param in module.named_parameters() if param.grad is not None}
        )
    split, whole = gradients
    assert split.keys() == whole.keys() and len(split) > 0
    for name in split:
        torch.testing.assert_close(split[name], whole[name], rtol=1e-5, atol=1e-7)
