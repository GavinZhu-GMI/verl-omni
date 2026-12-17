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
"""The SFT engine trains the ``(MiniMaxH3Pipeline, sft_flow)`` adapter on a tiny H3 under two-rank CPU FSDP2
(see h3_sft_engine_fsdp2_run.py)."""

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
    path = tmp_path_factory.mktemp("sft-engine-fsdp2") / "evidence.json"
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
            str(Path(__file__).with_name("h3_sft_engine_fsdp2_run.py")),
            str(path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(path.read_text())


def test_one_step_changes_every_lora_tensor(evidence):
    assert evidence["lora_total"] > 0
    assert evidence["unchanged_lora"] == []
    assert evidence["lora_changed"] == evidence["lora_total"]


def test_one_step_changes_no_other_tensor(evidence):
    assert evidence["other_changed"] == 0


def test_the_step_ran_on_finite_losses_and_gradient_norm(evidence):
    assert len(evidence["losses"]) == 2  # two microbatches of one row
    assert all(math.isfinite(loss) for loss in evidence["losses"])
    # a sample at index 0 (sigma = 1) has time weight 0 in DiffSynth's grid, so one loss may be 0
    assert any(loss > 0 for loss in evidence["losses"])
    assert math.isfinite(evidence["grad_norm"]) and evidence["grad_norm"] > 0
