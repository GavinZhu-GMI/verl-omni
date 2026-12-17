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
"""Two-rank CPU FSDP2 run of the SFT engine on a tiny MiniMax H3; rank 0 writes the evidence as JSON.

One SFT step at guidance scale 4 on keyframed rows, with every ``lora_B`` randomized to nonzero values and weight
decay 0: which tensors the step changed, LoRA and other.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from verl.utils import tensordict_utils as tu

import verl_omni.pipelines  # noqa: F401  (registers the adapters)
from tests.model_merger.model_fixtures import tiny_transformer
from tests.pipelines.minimax_h3_sft.h3_sft_fixtures import ARCHITECTURE, make_sft_engine, micro_batch, sft_row
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import H3_LORA_TARGETS
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor).detach().clone()


def _build_model(mesh):
    model = tiny_transformer(ARCHITECTURE)
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=sorted(H3_LORA_TARGETS)))
    model.set_adapter("default")
    model.set_attention_backend("native")
    for block in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _randomize_lora_b(module) -> None:
    """As ``tests/workers/engine/dmd_engine_fsdp2_contracts.py`` does: each rank fills its local shard."""
    generator = torch.Generator().manual_seed(1000 + dist.get_rank())
    with torch.no_grad():
        for name, param in module.named_parameters():
            if ".lora_B." in name:
                local = param.to_local() if isinstance(param, DTensor) else param
                local.copy_(torch.randn(local.shape, generator=generator, dtype=local.dtype) * 0.1)


def main() -> None:
    """Run one SFT step and write which parameters it changed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    dist.init_process_group("gloo")
    try:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
        model = _build_model(mesh)
        model.train()
        _randomize_lora_b(model)
        engine = make_sft_engine(model)
        rank = dist.get_rank()
        rows = [sft_row((0, -1), seed=10 + rank), sft_row(seed=20 + rank)]
        batch = micro_batch(rows, first_sample=2 * rank)
        tu.assign_non_tensor(
            batch, sft_update=0, sft_guidance_scale=4.0, micro_batch_size_per_gpu=1, use_dynamic_bsz=False
        )
        actor = DiffusionActorConfig(
            strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="sft_flow")
        )

        def loss_function(model_output, data, dp_group=None):
            return diffusion_loss(config=actor, model_output=model_output, data=data, dp_group=dp_group)

        before = {name: _full(param) for name, param in model.named_parameters()}
        engine.optimizer_zero_grad()
        output = engine.forward_backward_batch(batch, loss_function)
        grad_norm = engine.optimizer_step()
        lora_total = lora_changed = other_changed = 0
        unchanged_lora = []
        for name, param in model.named_parameters():
            changed = not torch.equal(_full(param), before[name])
            if ".lora_" in name:
                lora_total += 1
                lora_changed += changed
                if not changed:
                    unchanged_lora.append(name)
            else:
                other_changed += changed
        evidence = {
            "losses": output["loss"],
            "grad_norm": grad_norm,
            "lora_total": lora_total,
            "lora_changed": lora_changed,
            "unchanged_lora": unchanged_lora,
            "other_changed": other_changed,
        }
        if rank == 0:
            args.evidence.write_text(json.dumps(evidence, indent=2, sort_keys=True))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
