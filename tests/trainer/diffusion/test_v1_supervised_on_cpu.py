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
"""CPU tests for the v1 ``supervised`` trainer, driven through a fake worker group, and for the v1 runner's choice
of an agent loop, which the trainer class declares."""

import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from verl.utils import tensordict_utils as tu

import verl_omni

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")
GUIDANCE_SCALE = 4.0


class FakeWorkerGroup:
    """Record each update's batch and non-tensor settings, and each checkpoint save."""

    def __init__(self, metrics: dict[int, dict[str, list[float]]] | None = None):
        self.metrics = metrics or {}
        self.updates: list[dict] = []
        self.saves: list[tuple] = []

    def update_actor(self, data):
        self.updates.append(
            {
                key: tu.get(data, key)
                for key in ("sft_update", "sft_guidance_scale", "mini_batch_size", "epochs", "use_dynamic_bsz")
            }
            | {"batch_id": int(data["batch_id"][0])}
        )
        metrics = {"grad_norm": [1.0], "loss": [0.5]} | self.metrics.get(len(self.updates), {})
        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": metrics})

    def save_checkpoint(self, local_path, hdfs_path, global_step, max_ckpt_to_keep=None):
        self.saves.append((local_path, global_step))


def compose_config(tmp_path, total_steps: int = 5, save_freq: int = 2, extra: tuple[str, ...] = ()):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            config_name="diffusion_trainer",
            overrides=[
                "trainer.v1.trainer_mode=supervised",
                f"trainer.total_training_steps={total_steps}",
                f"trainer.save_freq={save_freq}",
                f"trainer.default_local_dir={tmp_path}",
                "actor_rollout_ref.model.algorithm=sft_flow",
                "actor_rollout_ref.model.model_type=diffusion_sft_model",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=sft_flow",
                f"actor_rollout_ref.actor.diffusion_loss.sft_guidance_scale={GUIDANCE_SCALE}",
                "data.train_batch_size=2",
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                *extra,
            ],
        )


def make_trainer(tmp_path, num_batches: int = 3, metrics=None, **kwargs):
    from verl_omni.trainer.diffusion.v1 import get_diffusion_trainer_cls

    config = compose_config(tmp_path, **kwargs)
    trainer = get_diffusion_trainer_cls("supervised")(config=config)
    trainer._build_worker_group = lambda: FakeWorkerGroup(metrics)
    trainer._build_dataloader = lambda: [
        tu.get_tensordict({"batch_id": torch.full((2,), i)}) for i in range(num_batches)
    ]
    trainer._build_logger = lambda: SimpleNamespace(log=lambda data, step: None)
    trainer.init()
    return trainer


def test_supervised_is_a_registered_v1_trainer_mode():
    from verl_omni.trainer.diffusion.v1 import get_diffusion_trainer_cls

    assert get_diffusion_trainer_cls("supervised").__name__ == "SupervisedDiffusionTrainerV1"


def test_fit_runs_total_training_steps_updates_through_the_actor_worker_group(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.fit()
    updates = trainer.actor_rollout_wg.updates
    assert [update["sft_update"] for update in updates] == [0, 1, 2, 3, 4]
    assert [update["batch_id"] for update in updates] == [0, 1, 2, 0, 1], "a new epoch starts when batches run out"
    assert all(update["sft_guidance_scale"] == GUIDANCE_SCALE for update in updates)
    assert all(update["mini_batch_size"] == 2 and update["epochs"] == 1 for update in updates)
    assert all(update["use_dynamic_bsz"] is False for update in updates)


def test_fit_saves_a_checkpoint_at_save_freq_and_at_the_last_step(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.fit()
    saves = trainer.actor_rollout_wg.saves
    assert [step for _, step in saves] == [2, 4, 5]
    assert saves[0][0] == os.path.join(str(tmp_path), "global_step_2", "actor")
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "5"


def test_a_nonfinite_metric_stops_training(tmp_path):
    trainer = make_trainer(tmp_path, metrics={3: {"grad_norm": [math.nan]}})
    with pytest.raises(FloatingPointError, match="global_step=3"):
        trainer.fit()


@pytest.mark.parametrize(
    "override, match",
    [
        ("actor_rollout_ref.model.model_type=diffusion_model", "model_type"),
        ("actor_rollout_ref.actor.ppo_epochs=2", "ppo_epochs"),
        ("actor_rollout_ref.actor.ppo_mini_batch_size=1", "ppo_mini_batch_size"),
        ("actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo", "loss_mode"),
    ],
)
def test_a_config_the_supervised_trainer_cannot_honour_is_refused(tmp_path, override, match):
    with pytest.raises(ValueError, match=match):
        make_trainer(tmp_path, extra=(override,))


def test_each_trainer_class_declares_whether_it_needs_an_agent_loop():
    from verl_omni.trainer.diffusion.v1 import DIFFUSION_TRAINER_REGISTRY

    declared = {name: cls.needs_agent_loop for name, cls in DIFFUSION_TRAINER_REGISTRY.items()}
    assert declared["supervised"] is False
    assert declared["distribution_matching"] is False
    assert all(value is True for name, value in declared.items() if name not in ("supervised", "distribution_matching"))


@pytest.mark.parametrize("needs_agent_loop", [False, True])
def test_the_runner_builds_an_agent_loop_only_when_the_trainer_class_needs_one(tmp_path, monkeypatch, needs_agent_loop):
    """The runner reads the trainer class's declaration, not the mode's name: ``supervised`` gets no agent loop."""
    from verl_omni.trainer import main_diffusion_v1 as main_v1
    from verl_omni.trainer.diffusion import v1

    calls = []

    class RecordingTrainer:
        def __init__(self, config):
            calls.append("init_class")

        def init(self):
            calls.append("init")

        def fit(self, *args):
            calls.append(("fit", args))

    RecordingTrainer.needs_agent_loop = needs_agent_loop
    monkeypatch.setattr(v1, "get_diffusion_trainer_cls", lambda name: RecordingTrainer)
    queue = SimpleNamespace(init=lambda config: None, close=lambda: calls.append("close"))
    monkeypatch.setitem(sys.modules, "transfer_queue", queue)

    runner_cls = main_v1.DiffusionTaskRunnerV1.__ray_actor_class__
    runner = runner_cls.__new__(runner_cls)
    runner.config, runner.trainer, runner.agent_loop_manager = None, None, None
    manager = object()

    def init_agent_loop_manager():
        calls.append("agent_loop")
        runner.agent_loop_manager = manager

    runner.init_agent_loop_manager = init_agent_loop_manager
    runner.run(compose_config(tmp_path))
    if needs_agent_loop:
        assert calls == ["init_class", "init", "agent_loop", ("fit", (manager,)), "close"]
    else:
        assert calls == ["init_class", "init", ("fit", ()), "close"]
