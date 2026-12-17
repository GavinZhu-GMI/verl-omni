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
"""The v1 ``supervised`` trainer: one SFT update per global step on offline batches of cached latents."""

from typing import Any

from verl.single_controller.ray import RayWorkerGroup
from verl.utils import tensordict_utils as tu
from verl.utils.metric import reduce_metrics
from verl.utils.tracking import Tracking

from verl_omni.trainer.diffusion.v1.trainer_base import (
    build_actor_worker_group,
    build_tracking,
    endless_batches,
    nonfinite_metrics,
    register_diffusion_trainer,
    resolve_resume_folder,
    resume_point,
    save_actor_checkpoint,
)
from verl_omni.utils.dataset.sft_latent_cache_dataset import SFTBatchLoader, SFTLatentCacheDataset
from verl_omni.workers.engine_workers import SFT_MODEL_TYPE

_SFT_LOSS_MODE = "sft_flow"


def check_sft_update_config(config) -> None:
    """Refuse a config under which the worker would not run one SFT update per global batch on the SFT engine.

    Raises:
        ValueError: ``actor_rollout_ref.model.model_type`` is not the SFT engine's, the actor's loss is not
            ``sft_flow``, ``actor.ppo_epochs`` is not 1, or ``actor.ppo_mini_batch_size`` differs from
            ``data.train_batch_size``.
    """
    model_type = config.actor_rollout_ref.model.get("model_type")
    if model_type != SFT_MODEL_TYPE:
        raise ValueError(
            f"supervised trains the SFT engine; set actor_rollout_ref.model.model_type={SFT_MODEL_TYPE}, "
            f"got {model_type!r}."
        )
    actor = config.actor_rollout_ref.actor
    loss_mode = actor.diffusion_loss.loss_mode
    if loss_mode != _SFT_LOSS_MODE:
        raise ValueError(
            f"supervised trains the {_SFT_LOSS_MODE} loss; set actor.diffusion_loss.loss_mode={_SFT_LOSS_MODE}, "
            f"got {loss_mode!r}."
        )
    if actor.ppo_epochs != 1:
        raise ValueError(f"actor.ppo_epochs={actor.ppo_epochs}: each SFT update is one epoch; set it to 1.")
    if actor.ppo_mini_batch_size != config.data.train_batch_size:
        raise ValueError(
            f"actor.ppo_mini_batch_size={actor.ppo_mini_batch_size} differs from data.train_batch_size="
            f"{config.data.train_batch_size}: each SFT update is one mini-batch; set them equal."
        )


@register_diffusion_trainer("supervised")
class SupervisedDiffusionTrainerV1:
    """Run ``total_training_steps`` SFT updates, one global batch of cached rows each, through the actor workers.

    A nonfinite number in an update's metrics stops training with ``FloatingPointError``.
    """

    needs_agent_loop = False  # offline batches: no rollout server and no agent loop

    actor_rollout_wg: Any  # the worker group of the SFT engine, built by init()
    train_dataloader: Any  # the global batches, one per update, built by init()
    logger: Any  # the per-step metric log, built by init()

    def __init__(self, config):
        self.config = config
        self.total_training_steps = config.trainer.total_training_steps
        self.guidance_scale = float(config.actor_rollout_ref.actor.diffusion_loss.sft_guidance_scale)
        self.global_steps = 0

    def init(self):
        """Check the config, build the dataloader, the worker group and the metric log, then resume if
        ``trainer.resume_mode`` finds a checkpoint."""
        check_sft_update_config(self.config)
        self.train_dataloader = self._build_dataloader()
        self.actor_rollout_wg = self._build_worker_group()
        self.logger = self._build_logger()
        self._load_checkpoint()

    def _save_checkpoint(self) -> None:
        """Save the engine's model and optimizer under ``global_step_<n>/actor`` and mark them the latest.

        The step is the whole trainer state: the batch order and every random draw are keyed by update.
        """
        save_actor_checkpoint(self.actor_rollout_wg, self.config.trainer, self.global_steps)

    def _load_checkpoint(self) -> None:
        """Resume at the step of the checkpoint ``trainer.resume_mode`` names, if any; the batches restart there."""
        trainer = self.config.trainer
        folder = resolve_resume_folder(trainer)
        if folder is None:
            return
        self.global_steps, actor_folder = resume_point(folder)
        self.actor_rollout_wg.load_checkpoint(actor_folder, del_local_after_load=trainer.del_local_ckpt_after_load)
        self.train_dataloader.first_update = self.global_steps

    def _build_dataloader(self) -> SFTBatchLoader:
        """Global batches of ``data.train_batch_size`` cached rows, shuffled per epoch by ``data.seed``.

        Raises:
            ValueError: ``data.train_files`` is not one cache directory, or ``data.seed`` is unset.
        """
        data = self.config.data
        if not isinstance(data.train_files, str):
            raise ValueError(f"data.train_files must be one SFT cache directory, got {data.train_files!r}.")
        if data.seed is None:
            raise ValueError("Set data.seed: it seeds the batch order.")
        return SFTBatchLoader(SFTLatentCacheDataset(data.train_files), data.train_batch_size, data.seed)

    def _build_worker_group(self) -> RayWorkerGroup:
        """One actor worker per GPU, each holding the SFT engine; no rollout or reference worker."""
        return build_actor_worker_group(self.config)

    def _build_logger(self) -> Tracking:
        return build_tracking(self.config)

    def fit(self):
        """Train until ``total_training_steps`` updates have run."""
        actor = self.config.actor_rollout_ref.actor
        batches = endless_batches(self.train_dataloader)  # SFTBatchLoader never stops; a finite one restarts
        while self.global_steps < self.total_training_steps:
            batch = next(batches)
            self.global_steps += 1
            tu.assign_non_tensor(
                batch,
                sft_update=self.global_steps - 1,  # 0-based; keys the engine's noise and time draws
                sft_guidance_scale=self.guidance_scale,
                mini_batch_size=actor.ppo_mini_batch_size,
                epochs=actor.ppo_epochs,
                dataloader_kwargs={"shuffle": False},
                use_dynamic_bsz=False,
            )
            output = self.actor_rollout_wg.update_actor(batch)
            metrics = tu.get(output, "metrics")
            nonfinite = nonfinite_metrics(metrics)
            self.logger.log(data=reduce_metrics(metrics), step=self.global_steps)
            if nonfinite:
                raise FloatingPointError(f"Nonfinite metrics {nonfinite} at global_step={self.global_steps}")
            save_freq = self.config.trainer.save_freq
            if save_freq > 0 and (self.global_steps % save_freq == 0 or self.global_steps == self.total_training_steps):
                self._save_checkpoint()
