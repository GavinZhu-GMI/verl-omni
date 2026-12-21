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
"""Two-rank CPU FSDP2 run of one SFT step on fp32 LoRA masters; rank 0 writes the evidence as JSON.

Each rank builds the tiny H3 in the engine's order for the ``(MiniMaxH3Pipeline, sft_flow)`` adapter: the bf16 load
cast under the adapter's flags, the engine's LoRA build at ``lora_dtype=fp32``, every ``lora_B`` randomized, FSDP2
under the ``MixedPrecisionPolicy`` the engine passes, then the engine's optimizer. The evidence holds the dtypes after
the LoRA build, each LoRA linear called directly on a bf16 input, and the dtypes and LoRA changes after one step.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from verl.utils import tensordict_utils as tu

import verl_omni.pipelines  # noqa: F401  (registers the adapters)
import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from tests.model_merger.model_fixtures import tiny_transformer
from tests.pipelines.minimax_h3_sft.h3_sft_fixtures import ARCHITECTURE, make_sft_engine, micro_batch, sft_row
from tests.workers.engine.fsdp2_policy_fixtures import captured_fsdp2_policy
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import H3_LORA_TARGETS
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp.sft_impl import SFTDiffusersFSDPEngine
from verl_omni.workers.utils.losses import diffusion_loss

# AdamW's first step moves an element by at most lr; below half a bf16 ulp of every |w| >= 2**-8
LEARNING_RATE = 1e-5


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach().clone()


def _model_config() -> SimpleNamespace:
    """The LoRA fields the engine's ``_build_lora_module`` reads, at ``lora_dtype=fp32``."""
    return SimpleNamespace(
        architecture=ARCHITECTURE,
        algorithm="sft_flow",
        lora_rank=4,
        lora_alpha=4,
        lora_init_weights="gaussian",
        target_modules=sorted(H3_LORA_TARGETS),
        target_parameters=None,
        exclude_modules=None,
        lora_adapter_path=None,
        lora={},
        policy_state_adapters=("default",),
        lora_dtype="fp32",
        use_shm=False,
    )


def _build_lora_module(adapter) -> torch.nn.Module:
    """The tiny H3 after the engine's bf16 load cast and LoRA build."""
    module = tiny_transformer(ARCHITECTURE)
    module.set_attention_backend("native")
    diffusers_impl._cast_loaded_diffusers_module(
        module,
        torch.bfloat16,
        preserve_fp32_modules=adapter.preserve_fp32_modules(),
        cast_buffers=not adapter.keep_input_and_buffer_dtypes(),
    )
    model_config = _model_config()
    adapter.validate_lora_config(model_config)
    engine = object.__new__(SFTDiffusersFSDPEngine)
    engine.model_config = model_config
    return engine._build_lora_module(module)


def _randomize_lora_b(module) -> None:
    """Every ``lora_B`` to nonzero fp32 values, the same on every rank: the module is not sharded yet."""
    generator = torch.Generator().manual_seed(1000)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if ".lora_B." in name:
                param.copy_(torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.1)


def _lora_linears(module) -> dict[str, torch.nn.Module]:
    return {
        name: submodule
        for name, submodule in module.named_modules()
        if name.endswith((".lora_A.default", ".lora_B.default"))
    }


def _direct_calls(module) -> dict[str, dict[str, bool]]:
    """Each LoRA linear on a bf16 input against ``F.linear(x, W.to(x.dtype))`` and the fp32 compute path."""
    generator = torch.Generator().manual_seed(7)
    calls = {}
    with torch.no_grad():
        for name, linear in _lora_linears(module).items():
            inputs = torch.randn(16, linear.in_features, generator=generator).to(torch.bfloat16)
            output = linear(inputs)
            calls[name] = {
                "equals_activation_dtype": bool(torch.equal(output, F.linear(inputs, linear.weight.to(inputs.dtype)))),
                "differs_from_fp32_compute": not torch.equal(
                    output, F.linear(inputs.float(), linear.weight.float()).to(inputs.dtype)
                ),
            }
    return calls


def _sub_half_ulp_changes(before: torch.Tensor, after: torch.Tensor) -> int:
    """Elements whose nonzero change is below half a bf16 ulp of their value before the step."""
    _, exponent = torch.frexp(before)  # before = m * 2**exponent, 0.5 <= |m| < 1; bf16 keeps 8 significant bits
    half_ulp = torch.ldexp(torch.ones_like(before), exponent - 9)
    change = (after - before).abs()
    return int(((change > 0) & (change < half_ulp) & (before != 0)).sum())


def main() -> None:
    """Build the module in the engine's order, run one SFT step and write the evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    dist.init_process_group("gloo")
    try:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
        adapter = DiffusionModelBase.peek_class(ARCHITECTURE, "sft_flow")
        model = _build_lora_module(adapter)
        _randomize_lora_b(model)
        built = {
            "lora_dtypes": sorted({str(param.dtype) for name, param in model.named_parameters() if ".lora_" in name}),
            "base_dtypes": sorted(
                {str(param.dtype) for name, param in model.named_parameters() if ".lora_" not in name}
            ),
            "direct_calls": _direct_calls(model),
        }

        policy = captured_fsdp2_policy(adapter, model)
        for block in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
            fully_shard(block, mesh=mesh, mp_policy=policy)
        fully_shard(model, mesh=mesh, mp_policy=policy)
        model.train()
        engine = make_sft_engine(model, lr=LEARNING_RATE)
        rank = dist.get_rank()
        batch = micro_batch([sft_row((0, -1), seed=10 + rank), sft_row(seed=20 + rank)], first_sample=2 * rank)
        tu.assign_non_tensor(
            batch, sft_update=0, sft_guidance_scale=4.0, micro_batch_size_per_gpu=1, use_dynamic_bsz=False
        )
        actor = DiffusionActorConfig(
            strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="sft_flow")
        )

        def loss_function(model_output, data, dp_group=None):
            return diffusion_loss(config=actor, model_output=model_output, data=data, dp_group=dp_group)

        lora = {name: param for name, param in model.named_parameters() if ".lora_" in name}
        before = {name: _full(param) for name, param in lora.items()}
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(batch, loss_function)
        grad_norm = engine.optimizer_step()
        moments = {
            key: sorted({str(engine.optimizer.state[param][key].dtype) for param in lora.values()})
            for key in ("exp_avg", "exp_avg_sq")
        }
        evidence = {
            "built": built,
            "grad_norm": grad_norm,
            "stepped_lora_dtypes": sorted({str(param.dtype) for param in lora.values()}),
            "adamw_moment_dtypes": moments,
            "lora_elements_changed": sum(int((_full(param) != before[name]).sum()) for name, param in lora.items()),
            "lora_sub_half_ulp_changes": sum(
                _sub_half_ulp_changes(before[name], _full(param)) for name, param in lora.items()
            ),
        }
        if rank == 0:
            args.evidence.write_text(json.dumps(evidence, indent=2, sort_keys=True))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
