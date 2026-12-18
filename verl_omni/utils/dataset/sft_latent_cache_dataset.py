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
"""Cached SFT rows for a trainer that loads no VAE and no text encoder: clean latents, prompt and uncond prompt
embeddings, and the clean latent rows of a row's keyframes.

The on-disk layout follows the prompt cache's (``prompt_cache_dataset.py``): rank manifests ``rank-*.jsonl`` whose
rows name a safetensors ``shard`` and a ``key``; the shard holds the row's tensors under ``<key>/<field>``:

- ``video_latents`` ``(video rows, video width)`` and ``audio_latents`` ``(audio rows, audio width)``, packed into
  the DiT's rows, and ``latent_meta`` ``(6,)``, the pipeline's latent geometry ``[video rows, audio rows, latent
  frames, latent height, latent width, audio latents]``;
- ``prompt_embeds`` ``(tokens, features)`` and ``prompt_token_tags`` ``(tokens,)``; ``negative_prompt_embeds`` and
  ``negative_prompt_token_tags`` for the uncond prompt;
- for a row with keyframes, ``keyframe_latents`` ``(keyframes * rows per frame, video width)``, in the order of
  ``keyframe_indices`` ``(keyframes,)``: ``[0]``, ``[-1]`` or ``[0, -1]``, the first and last frame.

A row with keyframes shows their images in both prompts: the text token tags hold one block of image tokens per
keyframe, tagged ``IMAGE_TOKEN_TAG``, as MiniMax H3's ``presentation_fl2va`` builds them for the prompt and, through
CFG preprocessing, for the uncond prompt (https://github.com/modelscope/DiffSynth-Studio at 974cfa37,
``diffsynth/pipelines/minimax_h3_audio_video.py``). Building the cache is not part of this module.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from tensordict import TensorDict
from torch.utils.data import Dataset

__all__ = ["IMAGE_TOKEN_TAG", "SFTBatchLoader", "SFTLatentCacheDataset", "collate_sft_rows", "image_token_blocks"]

IMAGE_TOKEN_TAG = 0  # MiniMax H3 tags image tokens of the prompt as video
_REQUIRED_FIELDS = (
    "video_latents",
    "audio_latents",
    "latent_meta",
    "prompt_embeds",
    "prompt_token_tags",
    "negative_prompt_embeds",
    "negative_prompt_token_tags",
)
_KEYFRAME_FIELDS = ("keyframe_latents", "keyframe_indices")
_KEYFRAME_SLOTS = {0: 0, -1: 1}  # keyframe index -> slot of keyframe_mask: first, last
_KEYFRAME_SIGNATURES = ((0,), (-1,), (0, -1))


def image_token_blocks(token_tags: torch.Tensor) -> int:
    """The number of contiguous runs of ``IMAGE_TOKEN_TAG`` in ``(tokens,)`` text token tags."""
    is_image = (token_tags.reshape(-1) == IMAGE_TOKEN_TAG).long()
    starts = is_image[:1].sum() + (is_image[1:] - is_image[:-1]).clamp(min=0).sum()
    return int(starts)


def _check_keyframes(row: dict[str, torch.Tensor], key: str) -> None:
    present = [field for field in _KEYFRAME_FIELDS if field in row]
    if not present:
        return
    if len(present) != len(_KEYFRAME_FIELDS):
        missing = [field for field in _KEYFRAME_FIELDS if field not in row]
        raise KeyError(f"Cached SFT row {key} has {present} but lacks {missing}")
    signature = tuple(row["keyframe_indices"].tolist())
    if signature not in _KEYFRAME_SIGNATURES:
        raise ValueError(f"Cached SFT row {key} has keyframe_indices {list(signature)}; expected [0], [-1] or [0, -1]")
    rows_per_frame = row["video_latents"].shape[0] // int(row["latent_meta"][2])
    expected = len(signature) * rows_per_frame
    if row["keyframe_latents"].shape != (expected, row["video_latents"].shape[1]):
        raise ValueError(
            f"Cached SFT row {key} has keyframe_latents {tuple(row['keyframe_latents'].shape)}; "
            f"{len(signature)} keyframes of {rows_per_frame} rows need ({expected}, {row['video_latents'].shape[1]})"
        )
    for field in ("prompt_token_tags", "negative_prompt_token_tags"):
        blocks = image_token_blocks(row[field])
        if blocks != len(signature):
            raise ValueError(
                f"Cached SFT row {key} has {len(signature)} keyframes, but its {field} show {blocks} image blocks"
            )


class SFTLatentCacheDataset(Dataset):
    """One row per cached sample, ordered by source row.

    Args:
        root: The cache directory.

    Raises:
        ValueError: The cache holds no row or a duplicate source row.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        rows = []
        for manifest in sorted(self.root.glob("rank-*.jsonl")):
            rows.extend(json.loads(line) for line in manifest.read_text().splitlines() if line)
        if not rows:
            raise ValueError(f"No cached SFT rows under {self.root}")
        rows.sort(key=lambda row: row["source_row"])
        if len({row["source_row"] for row in rows}) != len(rows):
            raise ValueError(f"The SFT cache under {self.root} holds a source row twice")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return the row's tensors by field name.

        Raises:
            KeyError: A required field is missing, or one of the two keyframe fields.
            ValueError: The keyframes do not match their indices, or a prompt's token tags do not show them.
        """
        entry = self.rows[index]
        key = entry["key"]
        with safe_open(self.root / entry["shard"], framework="pt", device="cpu") as shard:
            prefix = f"{key}/"
            row = {name[len(prefix) :]: shard.get_tensor(name) for name in shard.keys() if name.startswith(prefix)}
        missing = [field for field in _REQUIRED_FIELDS if field not in row]
        if missing:
            raise KeyError(f"Cached SFT row {key} lacks {missing}")
        _check_keyframes(row, key)
        return row


def _pad_tokens(rows: list[dict[str, torch.Tensor]], embeds: str, tags: str) -> dict[str, torch.Tensor]:
    lengths = [row[embeds].shape[0] for row in rows]
    longest, features = max(lengths), rows[0][embeds].shape[1]
    padded = rows[0][embeds].new_zeros(len(rows), longest, features)
    mask = torch.zeros(len(rows), longest, dtype=torch.long)
    padded_tags = rows[0][tags].new_zeros(len(rows), longest)
    for index, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        padded[index, :length] = row[embeds]
        mask[index, :length] = 1
        padded_tags[index, :length] = row[tags]
    return {embeds: padded, f"{embeds}_mask": mask, tags: padded_tags}


def collate_sft_rows(rows: list[dict[str, torch.Tensor]]) -> TensorDict:
    """Batch SFT rows of one latent geometry.

    Prompts are padded to the longest one; ``prompt_embeds_mask`` and ``negative_prompt_embeds_mask`` mark the real
    tokens. ``keyframe_mask`` ``(B, 2)`` marks a first and a last keyframe; ``keyframe_latents``
    ``(B, 2 * rows per frame, width)`` holds a row's keyframe rows first, in index order, then zeros. A batch with
    no keyframes carries neither. If any row lacks uncond embeddings, the batch carries none.
    """
    batch = {
        "video_latents": torch.stack([row["video_latents"] for row in rows]),
        "audio_latents": torch.stack([row["audio_latents"] for row in rows]),
        "latent_meta": torch.stack([row["latent_meta"] for row in rows]),
        **_pad_tokens(rows, "prompt_embeds", "prompt_token_tags"),
    }
    if all("negative_prompt_embeds" in row for row in rows):
        batch.update(_pad_tokens(rows, "negative_prompt_embeds", "negative_prompt_token_tags"))
    if any("keyframe_indices" in row for row in rows):
        video = batch["video_latents"]
        rows_per_frame = video.shape[1] // int(rows[0]["latent_meta"][2])
        mask = torch.zeros(len(rows), len(_KEYFRAME_SLOTS), dtype=torch.bool)
        latents = video.new_zeros(len(rows), len(_KEYFRAME_SLOTS) * rows_per_frame, video.shape[2])
        for index, row in enumerate(rows):
            if "keyframe_indices" not in row:
                continue
            for keyframe in row["keyframe_indices"].tolist():
                mask[index, _KEYFRAME_SLOTS[keyframe]] = True
            latents[index, : row["keyframe_latents"].shape[0]] = row["keyframe_latents"]
        batch.update(keyframe_mask=mask, keyframe_latents=latents)
    return TensorDict(batch, batch_size=[len(rows)])


class SFTBatchLoader:
    """Global batches of ``batch_size`` rows, one per update, from ``first_update`` on, without end.

    Each epoch draws a permutation of the rows from ``seed`` and the epoch, and drops the rows past its last whole
    batch. A batch holds :func:`collate_sft_rows`'s fields plus ``row_index`` ``(B,)``, each slot's dataset index, and
    ``global_sample`` ``(B,)``, each slot's index in the global batch.

    Raises:
        ValueError: The dataset holds fewer rows than one batch.
    """

    def __init__(self, dataset: SFTLatentCacheDataset, batch_size: int, seed: int, first_update: int = 0):
        if len(dataset) < batch_size:
            raise ValueError(f"The SFT cache holds {len(dataset)} rows, fewer than one batch of {batch_size}")
        self.dataset, self.batch_size, self.seed, self.first_update = dataset, batch_size, seed, first_update
        self.batches_per_epoch = len(dataset) // batch_size

    def _order(self, epoch: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed + epoch)
        return torch.randperm(len(self.dataset), generator=generator)

    def batch(self, update: int) -> TensorDict:
        """The global batch of ``update``."""
        epoch, position = divmod(update, self.batches_per_epoch)
        start = position * self.batch_size
        indices = self._order(epoch)[start : start + self.batch_size].tolist()
        batch = collate_sft_rows([self.dataset[index] for index in indices])
        batch["row_index"] = torch.tensor(indices)
        batch["global_sample"] = torch.arange(self.batch_size)
        return batch

    def __iter__(self) -> Iterator[TensorDict]:
        update = self.first_update
        while True:
            yield self.batch(update)
            update += 1
