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
"""Two-rank CPU FSDP2 run of the H3 DMD adapter's forward under the policy the engine builds for it.

Each rank loads the tiny H3 through the engine's load cast, takes the ``MixedPrecisionPolicy`` that
``_build_fsdp_module`` passes to FSDP2 under ``MiniMaxH3DMD2``, shards the DiT with it, and runs
``MiniMaxH3DMD2.dmd_predict``. Rank 0 writes, per root input, the tensor the adapter passed (recorded before every
forward pre-hook) and the tensor the root forward body received (recorded at the body's entry, after every hook).
"""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from tests.pipelines.minimax_h3_dmd2.h3_dmd2_fixtures import TEXT_DIM, tiny_h3, tiny_row_widths
from tests.workers.engine.fsdp2_policy_fixtures import captured_fsdp2_policy
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import TEXT_TAG
from verl_omni.pipelines.minimax_h3_dmd2.diffusers_training_adapter import MiniMaxH3DMD2

ROOT_INPUTS = ("position_ids", "hidden_states", "audio_hidden_states", "timestep")
# Two latent frames: the second sits 5/3 after the first in rotary time, off the bf16 grid.
LATENT_META = (8, 6, 2, 4, 4, 3)


def _load_tiny_h3() -> torch.nn.Module:
    """The tiny H3 after the engine's load cast under ``MiniMaxH3DMD2`` at ``model_dtype=bfloat16``."""
    module = tiny_h3()
    diffusers_impl._cast_loaded_diffusers_module(
        module,
        torch.bfloat16,
        preserve_fp32_modules=MiniMaxH3DMD2.preserve_fp32_modules(),
        cast_buffers=not MiniMaxH3DMD2.keep_input_and_buffer_dtypes(),
    )
    return module


def _install_recorders(module) -> tuple[dict, dict]:
    """Record the root inputs as passed (before every pre-hook) and as the forward body receives them."""
    passed, received = {}, {}

    def record_passed(_module, args, kwargs):
        passed.update({name: kwargs[name].detach().clone() for name in ROOT_INPUTS})

    module.register_forward_pre_hook(record_passed, prepend=True, with_kwargs=True)
    body = module.forward

    def record_received(*args, **kwargs):
        received.update({name: kwargs[name].detach().clone() for name in ROOT_INPUTS})
        return body(*args, **kwargs)

    module.forward = record_received
    return passed, received


def _condition_and_latents():
    generator = torch.Generator().manual_seed(0)
    micro_batch_size, text_length = 1, 3
    micro_batch = TensorDict(
        {
            "prompt_embeds": torch.randn(micro_batch_size, text_length, TEXT_DIM, generator=generator),
            "prompt_embeds_mask": torch.ones(micro_batch_size, text_length, dtype=torch.bool),
            "prompt_token_tags": torch.full((micro_batch_size, text_length), TEXT_TAG, dtype=torch.long),
            "latent_meta": torch.tensor(LATENT_META).repeat(micro_batch_size, 1),
        },
        batch_size=[micro_batch_size],
    )
    condition = MiniMaxH3DMD2.dmd_condition(micro_batch)
    latents = MiniMaxH3DMD2.dmd_initial_noise(micro_batch, [torch.Generator().manual_seed(1)])
    return condition, latents


def main() -> None:
    """Run one ``dmd_predict`` under the engine's policy and write rank 0's evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    dist.init_process_group("gloo")
    try:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
        module = _load_tiny_h3()
        policy = captured_fsdp2_policy(MiniMaxH3DMD2, module)
        for block in (*module.token_refiner.refiner_blocks, *module.transformer_blocks):
            fully_shard(block, mesh=mesh, mp_policy=policy)
        fully_shard(module, mesh=mesh, mp_policy=policy)
        passed, received = _install_recorders(module)
        with tiny_row_widths(), torch.no_grad():
            condition, latents = _condition_and_latents()
            sigmas = {"video": torch.tensor([0.7]), "audio": torch.tensor([0.4])}
            MiniMaxH3DMD2.dmd_predict(module, latents, sigmas, condition, negative=False)
        positions = passed["position_ids"]
        evidence = {
            "policy": {
                "param_dtype": str(policy.param_dtype),
                "reduce_dtype": str(policy.reduce_dtype),
                "cast_forward_inputs": policy.cast_forward_inputs,
            },
            "positions_off_bf16_grid": bool((positions.to(torch.bfloat16).to(positions.dtype) != positions).any()),
            "inputs": {
                name: {
                    "passed_dtype": str(passed[name].dtype),
                    "received_dtype": str(received[name].dtype),
                    "equal": bool(torch.equal(passed[name], received[name])),
                }
                for name in ROOT_INPUTS
            },
        }
        if dist.get_rank() == 0:
            args.evidence.write_text(json.dumps(evidence, indent=2, sort_keys=True))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
