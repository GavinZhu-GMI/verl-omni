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
"""CPU tests for the adapter precision hooks on the diffusers engine's load and FSDP2 build.

The H3 DMD adapter loads the DiT all in ``model_dtype`` with fp32 buffers and gives FSDP2 no forward-input cast;
every other adapter keeps the engine's behaviour from before the hooks.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel

import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from tests.model_merger.model_fixtures import tiny_transformer
from tests.workers.engine.fsdp2_policy_fixtures import captured_fsdp2_policy, fsdp_engine
from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.minimax_h3_dmd2.diffusers_training_adapter import MiniMaxH3DMD2
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.wan22_dance_grpo.diffusers_training_adapter import Wan22DanceGRPO
from verl_omni.workers.config.diffusion import DiffusionModelConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine


class _DefaultAdapter(DiffusionModelBase):
    """An adapter that overrides no precision hook."""


class _IslandModelWithBuffer(torch.nn.Module):
    """A declared fp32 island next to a regular layer, and a floating buffer."""

    _keep_in_fp32_modules = ["sensitive"]

    def __init__(self) -> None:
        super().__init__()
        self.regular = torch.nn.Linear(4, 4)
        self.sensitive = torch.nn.Linear(4, 4)
        self.register_buffer("frequencies", torch.linspace(0.0, 1.0, 4), persistent=False)
        self.config = SimpleNamespace()

    def set_attention_backend(self, backend):
        pass


def _load_engine(local_path: str) -> PPODiffusersFSDPEngine:
    """A bare engine with the S1 launcher's ``model_dtype=bfloat16`` and no other precision override."""
    engine = object.__new__(PPODiffusersFSDPEngine)
    model_config = object.__new__(DiffusionModelConfig)
    for key, value in {
        "config_path": None,
        "local_path": local_path,
        "trust_remote_code": False,
        "transformer_subfolder": "",
        "attn_backend": "native",
        "enable_gradient_checkpointing": False,
    }.items():
        object.__setattr__(model_config, key, value)
    engine.model_config = model_config
    engine.engine_config = MagicMock(model_dtype="bfloat16", forward_only=False)
    engine.device_mesh = None
    return engine


def _build(engine, adapter_cls, *, meta: bool, from_pretrained, from_config):
    """Run the engine's default load path on rank 0 (``meta=False``) or a meta rank under ``adapter_cls``."""
    with (
        patch.object(engine, "_build_module_from_registry", return_value=None),
        patch.object(
            diffusers_impl,
            "get_init_weight_context_manager",
            return_value=init_empty_weights if meta else nullcontext,
        ),
        patch.object(diffusers_impl.DiffusionModelBase, "get_class", return_value=adapter_cls),
        patch("diffusers.AutoModel.from_pretrained", side_effect=from_pretrained),
        patch("diffusers.AutoModel.from_config", side_effect=from_config),
    ):
        return engine._build_module()


@pytest.fixture(scope="module")
def tiny_h3_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-h3")
    tiny_transformer("MiniMaxH3Pipeline").save_pretrained(path)
    return path


def _h3_loaders(path):
    def from_pretrained(load_path, *, torch_dtype, **kwargs):
        return MiniMaxH3Transformer3DModel.from_pretrained(path, torch_dtype=torch_dtype)

    def from_config(load_path, **kwargs):
        return MiniMaxH3Transformer3DModel.from_config(MiniMaxH3Transformer3DModel.load_config(path))

    return from_pretrained, from_config


def _layout(module) -> dict[str, torch.dtype]:
    return {name: tensor.dtype for name, tensor in [*module.named_parameters(), *module.named_buffers()]}


def _build_h3(path, adapter_cls, *, meta: bool):
    from_pretrained, from_config = _h3_loaders(path)
    return _build(
        _load_engine(str(path)), adapter_cls, meta=meta, from_pretrained=from_pretrained, from_config=from_config
    )


@pytest.mark.parametrize("meta", [False, True], ids=["rank0_from_pretrained", "meta_rank_from_config"])
def test_h3_dmd_loads_every_base_parameter_in_model_dtype_and_keeps_buffers_fp32(tiny_h3_path, meta):
    module = _build_h3(tiny_h3_path, MiniMaxH3DMD2, meta=meta)

    parameters = {name: tensor.dtype for name, tensor in module.named_parameters() if tensor.is_floating_point()}
    buffers = {name: tensor.dtype for name, tensor in module.named_buffers() if tensor.is_floating_point()}
    assert parameters and buffers
    assert {name for name, dtype in parameters.items() if dtype != torch.bfloat16} == set()
    assert parameters["proj_in.weight"] == torch.bfloat16  # an fp32 island before the hooks
    assert buffers == {name: torch.float32 for name in buffers}
    assert buffers["rope.inv_freq"] == torch.float32


def test_h3_dmd_rank0_and_meta_ranks_share_one_dtype_layout(tiny_h3_path):
    rank0 = _build_h3(tiny_h3_path, MiniMaxH3DMD2, meta=False)
    meta = _build_h3(tiny_h3_path, MiniMaxH3DMD2, meta=True)

    assert _layout(meta) == _layout(rank0)


@pytest.mark.parametrize("meta", [False, True], ids=["rank0_from_pretrained", "meta_rank_from_config"])
def test_h3_nft_adapter_on_the_same_dit_keeps_its_fp32_islands(tiny_h3_path, meta):
    module = _build_h3(tiny_h3_path, MiniMaxH3DiffusionNFT, meta=meta)

    layout = _layout(module)
    assert layout["proj_in.weight"] == torch.float32
    assert layout["rope.inv_freq"] == torch.float32
    assert layout["transformer_blocks.0.attn.to_q.weight"] == torch.bfloat16


def test_wan_still_casts_parameters_and_buffers_to_model_dtype():
    def from_pretrained(load_path, *, torch_dtype, **kwargs):
        return _IslandModelWithBuffer()

    module = _build(
        _load_engine("/fake/wan"), Wan22DanceGRPO, meta=False, from_pretrained=from_pretrained, from_config=None
    )

    assert set(_layout(module).values()) == {torch.bfloat16}


def test_h3_dmd_gives_fsdp2_bf16_params_fp32_reduce_and_no_input_cast(tiny_h3_path):
    module = _build_h3(tiny_h3_path, MiniMaxH3DMD2, meta=False)

    policy = captured_fsdp2_policy(MiniMaxH3DMD2, module)

    assert policy.param_dtype == torch.bfloat16
    assert policy.reduce_dtype == torch.float32
    assert policy.cast_forward_inputs is False


def test_h3_nft_adapter_keeps_fsdp2_param_dtype_none(tiny_h3_path):
    module = _build_h3(tiny_h3_path, MiniMaxH3DiffusionNFT, meta=False)

    policy = captured_fsdp2_policy(MiniMaxH3DiffusionNFT, module)

    assert policy.param_dtype is None


def test_default_adapter_casts_forward_inputs_when_fsdp2_casts_params():
    module = torch.nn.Sequential(torch.nn.Linear(4, 4)).to(torch.bfloat16)

    policy = captured_fsdp2_policy(_DefaultAdapter, module)

    assert policy.param_dtype == torch.bfloat16
    assert policy.cast_forward_inputs is True


def test_wan_keeps_the_fsdp2_forward_input_cast():
    module = _IslandModelWithBuffer().to(torch.bfloat16)

    policy = captured_fsdp2_policy(Wan22DanceGRPO, module)

    assert policy.param_dtype == torch.bfloat16
    assert policy.cast_forward_inputs is True


def test_h3_dmd_refuses_fsdp1_whose_mixed_precision_casts_root_inputs(monkeypatch, tiny_h3_path):
    module = _build_h3(tiny_h3_path, MiniMaxH3DMD2, meta=False)
    monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", staticmethod(lambda cfg: MiniMaxH3DMD2))
    monkeypatch.setattr(diffusers_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)

    with pytest.raises(NotImplementedError, match="strategy=fsdp2"):
        fsdp_engine(strategy="fsdp")._build_fsdp_module(module)
