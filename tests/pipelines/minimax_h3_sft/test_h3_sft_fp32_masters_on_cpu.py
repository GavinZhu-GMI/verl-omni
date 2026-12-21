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
"""The SFT engine trains fp32 LoRA masters with bf16 compute on a tiny H3 under two-rank CPU FSDP2, as pdmd's adapters
do (https://github.com/ZeamoxWang/pdmd at 6b6e106, ``src/pdmd/adapters.py:16-27``; see h3_sft_fp32_masters_run.py)."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    """Run the two-rank script once and load rank 0's evidence."""
    path = tmp_path_factory.mktemp("sft-fp32-masters") / "evidence.json"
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
            str(Path(__file__).with_name("h3_sft_fp32_masters_run.py")),
            str(path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(path.read_text())


def test_the_lora_build_gives_fp32_lora_weights_on_a_bf16_base(evidence):
    assert evidence["built"]["lora_dtypes"] == ["torch.float32"]
    assert evidence["built"]["base_dtypes"] == ["torch.bfloat16"]


def test_each_lora_linear_computes_in_its_bf16_input_dtype(evidence):
    calls = evidence["built"]["direct_calls"]
    lora_b = {name: call for name, call in calls.items() if name.endswith(".lora_B.default")}
    assert lora_b and len(lora_b) < len(calls)
    assert {name for name, call in calls.items() if not call["equals_activation_dtype"]} == set()
    # each lora_A starts on the bf16 grid (peft builds it in the base's bf16), where both compute paths can agree
    assert {name for name, call in lora_b.items() if not call["differs_from_fp32_compute"]} == set()


def test_after_one_step_the_lora_parameters_and_adamw_moments_are_fp32(evidence):
    assert math.isfinite(evidence["grad_norm"]) and evidence["grad_norm"] > 0
    assert evidence["stepped_lora_dtypes"] == ["torch.float32"]
    assert evidence["adamw_moment_dtypes"] == {"exp_avg": ["torch.float32"], "exp_avg_sq": ["torch.float32"]}


def test_one_step_keeps_a_lora_change_that_bf16_masters_round_away(evidence):
    assert evidence["lora_elements_changed"] > 0
    assert evidence["lora_sub_half_ulp_changes"] > 0
