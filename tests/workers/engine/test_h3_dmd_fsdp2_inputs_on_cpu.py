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
"""Under the FSDP2 policy the engine builds for the H3 DMD adapter, the root DiT forward receives its inputs as the
adapter built them: float64 ``position_ids`` that bf16 cannot hold, fp32 latents and timestep."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    """Run the two-rank script once and load rank 0's evidence."""
    path = tmp_path_factory.mktemp("h3-dmd-fsdp2-inputs") / "evidence.json"
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(REPO_ROOT), env.get("PYTHONPATH")))),
        TORCH_COMPILE_DISABLE="1",
        TORCHINDUCTOR_DISABLE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).with_name("h3_dmd_fsdp2_inputs.py")),
            str(path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(path.read_text())


def test_the_engine_policy_for_h3_dmd_is_bf16_params_fp32_reduce_no_input_cast(evidence):
    assert evidence["policy"] == {
        "param_dtype": "torch.bfloat16",
        "reduce_dtype": "torch.float32",
        "cast_forward_inputs": False,
    }


def test_the_positions_hold_a_value_bf16_cannot(evidence):
    assert evidence["positions_off_bf16_grid"] is True


@pytest.mark.parametrize("name", ["position_ids", "hidden_states", "audio_hidden_states", "timestep"])
def test_the_root_forward_receives_each_input_as_the_adapter_built_it(evidence, name):
    record = evidence["inputs"][name]
    assert record["received_dtype"] == record["passed_dtype"]
    assert record["equal"] is True


def test_position_ids_reach_the_root_forward_as_float64(evidence):
    assert evidence["inputs"]["position_ids"]["received_dtype"] == "torch.float64"


@pytest.mark.parametrize("name", ["hidden_states", "audio_hidden_states", "timestep"])
def test_the_adapter_passes_the_latents_and_timestep_in_fp32(evidence, name):
    assert evidence["inputs"][name]["passed_dtype"] == "torch.float32"
