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
"""The v1 ``distribution_matching`` trainer: DMD2 critic and student updates, one update per global step."""

from collections.abc import Iterator
from typing import Any

from omegaconf import OmegaConf
from tensordict import TensorDict
from verl.single_controller.ray import RayWorkerGroup
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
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
from verl_omni.utils.dataset.prompt_cache_dataset import PromptCacheDataset, PromptCacheLoader
from verl_omni.utils.dataset.prompt_stream import PromptStream
from verl_omni.workers.config import DiffusionDMDConfig
from verl_omni.workers.engine_workers import DMD_MODEL_TYPE


def check_dmd_update_config(config) -> None:
    """Refuse a config under which the worker would split one DMD update, send other microbatches, or build a non-DMD
    engine; the trainer sends ``actor.ppo_mini_batch_size`` and ``actor.ppo_epochs`` with each update.

    A fake_score update keeps one rollout per microbatch for the next student update, so it must reach the engine
    whole: one mini-batch, one epoch.

    Raises:
        ValueError: ``actor_rollout_ref.model.model_type`` is not the DMD engine's, ``actor.ppo_epochs`` is not 1,
            ``actor.ppo_mini_batch_size`` differs from ``data.train_batch_size``, or
            ``actor.ppo_micro_batch_size_per_gpu`` differs from ``dmd.student_micro_batch_size_per_gpu``.
    """
    model_type = config.actor_rollout_ref.model.get("model_type")
    if model_type != DMD_MODEL_TYPE:
        raise ValueError(
            f"distribution_matching trains the DMD engine; set actor_rollout_ref.model.model_type="
            f"{DMD_MODEL_TYPE}, got {model_type!r}."
        )
    actor = config.actor_rollout_ref.actor
    if actor.ppo_epochs != 1:
        raise ValueError(f"actor.ppo_epochs={actor.ppo_epochs}: each DMD update is one epoch; set it to 1.")
    if actor.ppo_mini_batch_size != config.data.train_batch_size:
        raise ValueError(
            f"actor.ppo_mini_batch_size={actor.ppo_mini_batch_size} differs from data.train_batch_size="
            f"{config.data.train_batch_size}: each DMD update is one mini-batch; set them equal."
        )
    if actor.ppo_micro_batch_size_per_gpu != config.dmd.student_micro_batch_size_per_gpu:
        raise ValueError(
            f"actor.ppo_micro_batch_size_per_gpu={actor.ppo_micro_batch_size_per_gpu} differs from "
            f"dmd.student_micro_batch_size_per_gpu={config.dmd.student_micro_batch_size_per_gpu}: the DMD engine "
            "trains on DMD microbatches; set them equal."
        )


@register_diffusion_trainer("distribution_matching")
class DistributionMatchingDiffusionTrainerV1:
    """Run ``fake_update_ratio`` critic updates, then one student update on the last critic update's prompts.

    A nonfinite number in an update's metrics stops training with ``FloatingPointError``, as the reference
    implementation does (https://github.com/ZeamoxWang/pdmd, ``training/train.py``). On a nonfinite gradient norm
    the engine has skipped that optimizer step, so counting it would break the critic-to-student ratio.
    """

    needs_agent_loop = False  # the DMD engine samples the student itself: no rollout server, no agent loop

    actor_rollout_wg: Any  # the worker group of the DMD engine, built by init()
    train_dataloader: PromptCacheLoader  # prompt batches, one per critic update, built by init()
    logger: Any  # the per-step metric log, built by init()

    def __init__(self, config):
        self.config = config
        self.dmd_config = omega_conf_to_dataclass(config.dmd, DiffusionDMDConfig)
        self.total_training_steps = config.trainer.total_training_steps
        self.global_steps = 0

    def init(self):
        """Check the config, build the dataloader, the worker group and the metric log, then resume if
        ``trainer.resume_mode`` finds a checkpoint."""
        check_dmd_update_config(self.config)
        self.train_dataloader = self._build_dataloader()
        self.actor_rollout_wg = self._build_worker_group()
        self.logger = self._build_logger()
        self._load_checkpoint()

    def _save_checkpoint(self) -> None:
        """Save the engine's adapters and optimizers under ``global_step_<n>/actor`` and mark them the latest.

        The step is the whole trainer state: the prompt stream and every random draw are keyed by update.
        """
        save_actor_checkpoint(self.actor_rollout_wg, self.config.trainer, self.global_steps)

    def _load_checkpoint(self) -> None:
        """Resume at the step of the checkpoint ``trainer.resume_mode`` names, if any.

        The prompt stream restarts at that update; when it is a student update, at the critic update before it,
        whose prompts the engine rebuilds the student's rollouts from.

        Raises:
            ValueError: ``trainer.resume_mode`` is unknown, or ``resume_path`` comes without one
                ``trainer.resume_from_path``.
        """
        trainer = self.config.trainer
        folder = resolve_resume_folder(trainer)
        if folder is None:
            return
        self.global_steps, actor_folder = resume_point(folder)
        self.actor_rollout_wg.load_checkpoint(actor_folder, del_local_after_load=trainer.del_local_ckpt_after_load)
        stages = self.dmd_config.training_stages()
        student_next = stages[self.global_steps % len(stages)] == "student"
        self.train_dataloader.first_update = self.global_steps - 1 if student_next else self.global_steps

    def _build_dataloader(self) -> PromptCacheLoader:
        """Global batches of ``data.train_batch_size`` precomputed prompts, one per critic update, from the PDMD prompt
        stream seeded by ``data.seed``; the trainer loads no text encoder. The loader reads in the trainer process.

        Raises:
            ValueError: ``data.shuffle`` is false or ``data.sampler.class_path`` is set, ``data.train_files`` is not
                one cache directory, ``data.latent_meta_buckets`` or ``data.seed`` is unset or ``data.seed`` differs
                from the engine's seed, or a microbatch could hold two latent geometries.
        """
        data = self.config.data
        if not data.shuffle:
            raise ValueError("data.shuffle=false: the PDMD prompt stream owns the prompt order; set it true.")
        if data.sampler.class_path is not None:
            raise ValueError(
                f"data.sampler.class_path={data.sampler.class_path!r}: the PDMD prompt stream owns the prompt order; "
                "unset it."
            )
        if not isinstance(data.train_files, str):
            raise ValueError(f"data.train_files must be one prompt-cache directory, got {data.train_files!r}.")
        if data.latent_meta_buckets is None:
            raise ValueError("Set data.latent_meta_buckets: the latent geometries a prompt slot draws from.")
        if data.seed is None:
            raise ValueError("Set data.seed: it seeds the prompt stream, its order and its latent geometries.")
        if len(data.latent_meta_buckets) > 1 and self.dmd_config.student_micro_batch_size_per_gpu > 1:
            raise ValueError(
                "Several data.latent_meta_buckets need dmd.student_micro_batch_size_per_gpu=1: a microbatch shares one "
                "latent geometry, and each prompt draws its own."
            )
        engine_seed = self.config.actor_rollout_ref.actor.fsdp_config.seed
        if data.seed != engine_seed:
            raise ValueError(
                f"data.seed={data.seed} differs from actor_rollout_ref.actor.fsdp_config.seed={engine_seed}: the PDMD "
                "reference keys the prompt stream and every random draw by one seed; set them equal."
            )
        dataset = PromptCacheDataset(data.train_files)
        stream = PromptStream(
            len(dataset),
            data.train_batch_size,
            self.dmd_config.fake_update_ratio,
            [tuple(bucket) for bucket in OmegaConf.to_container(data.latent_meta_buckets)],
            data.seed,
        )
        return PromptCacheLoader(dataset, stream)

    def _build_worker_group(self) -> RayWorkerGroup:
        """One actor worker per GPU, each holding the DMD engine; no rollout or reference worker."""
        return build_actor_worker_group(self.config, dmd_config=self.config.dmd)

    def _build_logger(self) -> Tracking:
        return build_tracking(self.config)

    def _prompt_batches(self) -> Iterator[TensorDict]:
        """Yield prompt batches without end; ``PromptCacheLoader`` crosses epochs itself, a finite loader restarts."""
        return endless_batches(self.train_dataloader)

    def fit(self):
        """Train until ``total_training_steps`` updates have run."""
        stages = self.dmd_config.training_stages()
        actor = self.config.actor_rollout_ref.actor
        batches = self._prompt_batches()
        batch = None
        while self.global_steps < self.total_training_steps:
            position = self.global_steps % len(stages)
            stage = stages[position]
            self.global_steps += 1
            if stage == "fake_score" or batch is None:  # a run resumed at a student update has no batch yet
                batch = next(batches)
            # one mini-batch and one epoch (check_dmd_update_config): a fake_score update keeps a rollout per
            # microbatch for the student update; the DMD engine splits by its own microbatch size, never dynamically
            tu.assign_non_tensor(
                batch,
                dmd_stage=stage,
                dmd_update=self.global_steps - 1,  # 0-based over critic and student updates, as pdmd's iteration
                mini_batch_size=actor.ppo_mini_batch_size,
                epochs=actor.ppo_epochs,
                dataloader_kwargs={"shuffle": False},
                use_dynamic_bsz=False,
            )
            output = self.actor_rollout_wg.update_actor(batch)
            metrics = tu.get(output, "metrics")
            nonfinite = nonfinite_metrics(metrics)
            self.logger.log(
                data={**reduce_metrics(metrics), "dmd/student_step": float(stage == "student")}, step=self.global_steps
            )
            if nonfinite:
                label = (
                    f"fake_score {position + 1}/{self.dmd_config.fake_update_ratio}" if stage == "fake_score" else stage
                )
                raise FloatingPointError(
                    f"Nonfinite metrics {nonfinite} at global_step={self.global_steps}, stage={label}"
                )
            save_freq = self.config.trainer.save_freq
            if save_freq > 0 and (self.global_steps % save_freq == 0 or self.global_steps == self.total_training_steps):
                self._save_checkpoint()
