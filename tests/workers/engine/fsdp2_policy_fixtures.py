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
"""A bare diffusers FSDP engine and the FSDP2 ``MixedPrecisionPolicy`` its ``_build_fsdp_module`` builds."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine


def fsdp_engine(strategy: str = "fsdp2") -> PPODiffusersFSDPEngine:
    """A bare engine for ``_build_fsdp_module`` with ``mixed_precision`` unset, the ``FSDPEngineConfig`` default."""
    engine = object.__new__(PPODiffusersFSDPEngine)
    engine.device_mesh = None
    engine.model_config = SimpleNamespace(lora_rank=0)
    engine.engine_config = SimpleNamespace(
        strategy=strategy,
        mixed_precision=None,
        offload_policy=False,
        forward_only=False,
        reshard_after_forward=True,
        forward_prefetch=False,
        use_orig_params=True,
        wrap_policy={},
        get=lambda key, default=None: {},
    )
    return engine


def captured_fsdp2_policy(adapter_cls, module: torch.nn.Module):
    """The ``MixedPrecisionPolicy`` the engine passes to ``apply_fsdp2`` for ``module`` under ``adapter_cls``."""
    captured = {}

    def fake_apply_fsdp2(model, fsdp_kwargs, config, ignored_names=()):
        captured["mp_policy"] = fsdp_kwargs["mp_policy"]

    with (
        patch.object(diffusers_impl.DiffusionModelBase, "get_class", return_value=adapter_cls),
        patch.object(diffusers_impl, "apply_fsdp2", fake_apply_fsdp2),
        patch.object(diffusers_impl, "get_fsdp_wrap_policy", lambda **kwargs: None),
        patch.object(diffusers_impl, "get_sharding_strategy", lambda mesh: None),
        patch.object(diffusers_impl, "fsdp2_load_full_state_dict", lambda *args, **kwargs: None),
        patch.object(torch.distributed, "get_world_size", lambda: 1),
    ):
        fsdp_engine()._build_fsdp_module(module)
    return captured["mp_policy"]
