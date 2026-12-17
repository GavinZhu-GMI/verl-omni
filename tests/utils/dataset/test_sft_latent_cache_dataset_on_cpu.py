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
"""The offline SFT latent cache: its rows, its refusals, its collation and its batch order."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tests.pipelines.minimax_h3_sft.h3_sft_fixtures import ROWS_PER_FRAME, sft_row
from verl_omni.utils.dataset.sft_latent_cache_dataset import (
    SFTBatchLoader,
    SFTLatentCacheDataset,
    collate_sft_rows,
)


def write_cache(root, rows, shard="shard-0.safetensors"):
    """Write ``rows`` as one shard and one rank manifest; a row's tensors sit under ``<key>/<field>``."""
    tensors, manifest = {}, []
    for index, row in enumerate(rows):
        key = f"row{index}"
        tensors.update({f"{key}/{field}": value.contiguous() for field, value in row.items()})
        manifest.append({"source_row": index, "shard": shard, "key": key})
    save_file(tensors, root / shard)
    (root / "rank-0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in manifest))


def test_a_row_yields_its_latents_embeddings_and_keyframes(tmp_path):
    rows = [sft_row(seed=1), sft_row((0, -1), seed=2)]
    write_cache(tmp_path, rows)
    dataset = SFTLatentCacheDataset(tmp_path)
    assert len(dataset) == 2
    for index, row in enumerate(rows):
        loaded = dataset[index]
        assert loaded.keys() == row.keys()
        for field, value in row.items():
            torch.testing.assert_close(loaded[field], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "field",
    [
        "video_latents",
        "audio_latents",
        "latent_meta",
        "prompt_embeds",
        "prompt_token_tags",
        "negative_prompt_embeds",
        "negative_prompt_token_tags",
    ],
)
def test_a_row_missing_a_field_is_refused_with_its_name(tmp_path, field):
    row = sft_row(seed=1)
    del row[field]
    write_cache(tmp_path, [row])
    with pytest.raises(KeyError, match=field):
        SFTLatentCacheDataset(tmp_path)[0]


@pytest.mark.parametrize("field", ["keyframe_latents", "keyframe_indices"])
def test_a_keyframe_row_missing_half_its_keyframes_is_refused_with_the_missing_name(tmp_path, field):
    row = sft_row((0,), seed=1)
    del row[field]
    write_cache(tmp_path, [row])
    with pytest.raises(KeyError, match=field):
        SFTLatentCacheDataset(tmp_path)[0]


def test_a_keyframe_row_whose_uncond_tags_miss_its_images_is_refused(tmp_path):
    """``presentation_fl2va`` puts the keyframe images into the uncond prompt too (O6)."""
    write_cache(tmp_path, [sft_row((0, -1), seed=1, uncond_keyframes=1)])
    with pytest.raises(ValueError, match="negative_prompt_token_tags"):
        SFTLatentCacheDataset(tmp_path)[0]


def test_a_keyframe_row_whose_prompt_tags_miss_its_images_is_refused(tmp_path):
    row = sft_row((0,), seed=1)
    row["prompt_token_tags"] = torch.ones_like(row["prompt_token_tags"])
    write_cache(tmp_path, [row])
    with pytest.raises(ValueError, match="prompt_token_tags"):
        SFTLatentCacheDataset(tmp_path)[0]


def test_keyframe_rows_must_match_their_indices(tmp_path):
    row = sft_row((0, -1), seed=1)
    row["keyframe_latents"] = row["keyframe_latents"][:ROWS_PER_FRAME]
    write_cache(tmp_path, [row])
    with pytest.raises(ValueError, match="keyframe_latents"):
        SFTLatentCacheDataset(tmp_path)[0]


def test_collation_pads_prompts_and_keyframes_and_marks_them(tmp_path):
    rows = [sft_row((0, -1), text_tokens=5, seed=1), sft_row(text_tokens=2, seed=2), sft_row((-1,), seed=3)]
    batch = collate_sft_rows(rows)
    assert batch.batch_size == torch.Size([3])
    for index, row in enumerate(rows):
        length = row["prompt_embeds"].shape[0]
        assert batch["prompt_embeds_mask"][index].sum() == length
        torch.testing.assert_close(batch["prompt_embeds"][index, :length], row["prompt_embeds"])
        negative = row["negative_prompt_embeds"].shape[0]
        assert batch["negative_prompt_embeds_mask"][index].sum() == negative
        torch.testing.assert_close(batch["video_latents"][index], row["video_latents"])
    assert batch["keyframe_mask"].tolist() == [[True, True], [False, False], [False, True]]
    torch.testing.assert_close(batch["keyframe_latents"][0], rows[0]["keyframe_latents"])
    torch.testing.assert_close(batch["keyframe_latents"][2, :ROWS_PER_FRAME], rows[2]["keyframe_latents"])


def test_the_loader_shuffles_each_epoch_by_seed_and_resumes_at_an_update(tmp_path):
    write_cache(tmp_path, [sft_row(seed=index) for index in range(5)])
    dataset = SFTLatentCacheDataset(tmp_path)
    loader = SFTBatchLoader(dataset, batch_size=2, seed=7)
    batches = [loader.batch(update) for update in range(6)]
    for batch in batches:
        assert batch["global_sample"].tolist() == [0, 1]
    first_epoch = [index for batch in batches[:2] for index in batch["row_index"].tolist()]
    assert len(set(first_epoch)) == 4, "an epoch draws each row at most once; the last odd row is dropped"
    assert loader.batches_per_epoch == 2
    again = SFTBatchLoader(dataset, batch_size=2, seed=7)
    assert again.batch(3)["row_index"].tolist() == batches[3]["row_index"].tolist()
    other = SFTBatchLoader(dataset, batch_size=2, seed=8)
    assert [other.batch(update)["row_index"].tolist() for update in range(2)] != [
        batch["row_index"].tolist() for batch in batches[:2]
    ]
    resumed = iter(SFTBatchLoader(dataset, batch_size=2, seed=7, first_update=3))
    assert next(resumed)["row_index"].tolist() == batches[3]["row_index"].tolist()
