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
"""Diffusers FSDP engine for flow-matching SFT on cached latents, with an optional guidance-aware uncond forward."""

from typing import Any, Callable

import torch
from tensordict import TensorDict
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.utils.metric import Metric
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine import EngineRegistry

from verl_omni.pipelines.dmd2.program import DrawKeys
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionModelConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine

__all__ = ["SFT_MODEL_TYPE", "SFTDiffusersFSDPEngine"]

SFT_MODEL_TYPE = "diffusion_sft_model"  # the engine registry key of the SFT engine


@EngineRegistry.register(model_type=SFT_MODEL_TYPE, backend=["fsdp", "fsdp2"])  # the registry's default device
class SFTDiffusersFSDPEngine(DiffusersFSDPEngine):
    """Train the ``default`` adapter, or the full DiT, to predict the flow target of noised cached latents.

    The ``(architecture, algorithm)`` adapter registered for the model config supplies
    ``sft_inputs(micro_batch, generators, guidance_scale)``, which draws each sample's time and noise and builds its
    noised inputs, ``targets`` and ``time_weight``, and ``sft_predict(module, inputs, negative)``, which returns one
    prediction per modality. At guidance scale ``s > 1`` an uncond prediction runs first, without gradient, under
    the trained adapter, as DiffSynth-Studio's CFG-aware SFT does.

    Every random draw is keyed by the batch's ``sft_update`` and each row's ``global_sample``
    (:class:`~verl_omni.pipelines.dmd2.program.DrawKeys`, stream ``"sft"``), so a run draws the same noise and time
    on any number of ranks and after a resume.
    """

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        if engine_config.forward_only:
            raise ValueError(f"{type(self).__name__} trains; forward_only engines have no optimizer.")
        if engine_config.ulysses_sequence_parallel_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__} runs the DiT without sequence parallelism; "
                "set ulysses_sequence_parallel_size=1."
            )
        self._model_adapter: Any = DiffusionModelBase.get_class(model_config)  # an sft_inputs/sft_predict adapter
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

    def draw_keys(self, update: int, samples: tuple[int, ...]) -> DrawKeys:
        """The draw keys of global ``samples`` in 0-based ``update``."""
        return DrawKeys(seed=self.engine_config.seed, update=update, samples=samples)

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False) -> dict:
        """Accumulate gradients over ``data``'s microbatches of ``micro_batch_size_per_gpu`` rows.

        Raises:
            ValueError: ``forward_only`` is set, ``data`` is empty, asks for dynamic batch sizes, does not split into
                whole microbatches, or lacks ``sft_update``, ``sft_guidance_scale`` or ``global_sample``.
        """
        if forward_only:
            raise ValueError(f"{type(self).__name__} has no forward-only path.")
        if len(data) == 0:
            raise ValueError("The SFT batch is empty; each update trains at least one microbatch.")
        if tu.get_non_tensor_data(data, "use_dynamic_bsz", default=True):  # verl's default when unset
            raise ValueError(
                f"{type(self).__name__} splits batches by micro_batch_size_per_gpu; set use_dynamic_bsz=False."
            )
        micro_batch_size = tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None)
        if not isinstance(micro_batch_size, int) or micro_batch_size <= 0 or len(data) % micro_batch_size:
            raise ValueError(f"An SFT batch of {len(data)} does not split into microbatches of {micro_batch_size}.")
        update = tu.get_non_tensor_data(data, "sft_update", default=None)
        if isinstance(update, bool) or not isinstance(update, int) or update < 0:
            raise ValueError(f"An SFT batch needs its 0-based update as sft_update; got {update!r}.")
        guidance_scale = tu.get_non_tensor_data(data, "sft_guidance_scale", default=None)
        if guidance_scale is None:
            raise ValueError("An SFT batch needs sft_guidance_scale, the scale its loss trains at.")
        guidance_scale = float(guidance_scale)
        if "global_sample" not in data.keys():
            raise ValueError("An SFT batch needs global_sample, each row's index in the global batch.")

        slots = len(data) // micro_batch_size
        chunks = tu.chunk_tensordict(data, slots)
        losses, metrics = [], {}
        for chunk in chunks:
            samples = tuple(chunk["global_sample"].tolist())  # on the host, before the move
            micro_batch = chunk.to(get_device_id())
            generators = self.draw_keys(update, samples).generators("sft", micro_batch.device)
            inputs = self._model_adapter.sft_inputs(micro_batch, generators, guidance_scale)
            model_output = {}
            if guidance_scale > 1:
                with torch.no_grad():
                    uncond = self._model_adapter.sft_predict(self.module, inputs, negative=True)
                model_output["uncond_prediction"] = {name: value.detach() for name, value in uncond.items()}
            model_output["prediction"] = self._model_adapter.sft_predict(self.module, inputs, negative=False)
            loss_data = TensorDict(
                {
                    "video_target": inputs.targets["video"],
                    "audio_target": inputs.targets["audio"],
                    "time_weight": inputs.time_weight,
                },
                batch_size=[len(micro_batch)],
            )
            tu.assign_non_tensor(
                loss_data,
                sft_guidance_scale=guidance_scale,
                gradient_accumulation_steps=slots,
                sp_size=self.ulysses_sequence_parallel_size,
            )
            loss, micro_metrics = loss_function(
                model_output=model_output, data=loss_data, dp_group=self.get_data_parallel_group()
            )
            loss.backward()
            losses.append(loss.detach().item())
            for key, value in micro_metrics.items():
                value = value.aggregate() if isinstance(value, Metric) else value
                metrics.setdefault(key, []).append(float(value))  # one value per microbatch, as verl's engines
        return {"loss": losses, "metrics": metrics, "model_output": {}}

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        raise NotImplementedError(f"{type(self).__name__} runs whole updates in forward_backward_batch.")

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        raise NotImplementedError(f"{type(self).__name__} runs whole updates in forward_backward_batch.")

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        raise NotImplementedError(f"{type(self).__name__} runs whole updates in forward_backward_batch.")
