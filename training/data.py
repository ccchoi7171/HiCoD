"""Match cached targets with dynamically cropped RGB observations."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset, get_worker_info

from models.ltx import project_path
from training.masking import sample_mask
from training.observation import (
    CLIP_LATENTS,
    STRIDE,
    encode_observations,
    read_observation_crop,
)
from training.stage2.sampling import Stage2Layout

__all__ = [
    "CLIP_LATENTS",
    "STRIDE",
    "CachedDataset",
    "collate_samples",
    "encode_observations",
    "sample_mask",
]


def read_conditions(path: Path, sample_id: str) -> dict[str, Tensor]:
    """Load unbatched, pre-connector text features from a matched PT."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(record, dict):
        raise TypeError(f"{sample_id}: expected a text cache record")
    result = {key: value for key, value in record.items() if isinstance(value, Tensor)}
    if "video_prompt_embeds" not in result or "prompt_attention_mask" not in result:
        raise ValueError(f"{sample_id}: missing cached video text features or attention mask")
    video = result["video_prompt_embeds"]
    mask = result["prompt_attention_mask"]
    if video.ndim != 2 or mask.ndim != 1 or video.shape[0] != mask.shape[0]:
        raise ValueError(f"{sample_id}: text embedding and attention mask shapes do not match")
    if "audio_prompt_embeds" in result and result["audio_prompt_embeds"].shape[0] != mask.shape[0]:
        raise ValueError(f"{sample_id}: audio text embedding and attention mask shapes do not match")
    return result


class CachedDataset(Dataset[dict[str, Any]]):
    """Workers read GT, text and only the observed RGB crop. The main process owns the VAE."""

    def __init__(
        self,
        dataset: str,
        *,
        seed: int = 1729,
        long_window: int = CLIP_LATENTS,
        root: str | Path = ".",
        mask_config: dict | None = None,
    ) -> None:
        if dataset not in ("121f", "longvideos"):
            raise ValueError("dataset must be 121f or longvideos")
        if type(long_window) is not int or long_window < 1:
            raise ValueError("long_window must be a positive number of latent frames")
        self.dataset = dataset
        self.seed = seed
        self.mask_config = mask_config
        self._draw = 0
        self._rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.window = CLIP_LATENTS if dataset == "121f" else long_window
        root = Path(root)
        sources: list[tuple[Path, str]] = []
        if root.is_relative_to("cache/caption768-v1"):
            # The separate caption verifier builds a temporary three-file view,
            # then rebinds self.root and self.videos to its staging directories.
            self.root = project_path(root / "cache" / dataset)
            self.videos = project_path(root / "dataset" / dataset)
            self._latents = Path("latents")
            self._conditions = Path("conditions")
        else:
            self.root = project_path(root / "cache")
            self.videos = project_path(root / "dataset/videos" / dataset)
            self._latents = Path("videos") / dataset
            self._conditions = Path("captions") / dataset
            sources.append((project_path(root / "dataset/captions" / dataset), "*.json"))
        sources.extend(((self.root / self._latents, "*.pt"), (self.root / self._conditions, "*.pt")))
        ids = {p.stem for p in self.videos.glob("*.mp4")}
        for directory, pattern in sources:
            found = {p.stem for p in directory.glob(pattern)}
            if found != ids:
                raise ValueError(
                    f"{directory}: unmatched IDs relative to {self.videos}, "
                    f"missing {sorted(ids - found)[:3]}, extra {sorted(found - ids)[:3]}"
                )
        if not ids:
            raise ValueError(f"No matched RGB, GT and text samples for {dataset}")
        self.sample_ids = sorted(ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def conditions(self, sample_id: str) -> dict[str, Tensor]:
        return read_conditions(self.root / self._conditions / f"{sample_id}.pt", sample_id)

    def __getitem__(self, key: int | tuple[int, int] | tuple[int, int, int]) -> dict[str, Any]:
        # Passing the epoch with the index works even with prefetched or persistent workers.
        if isinstance(key, int):
            return self.load_clip(0, key)
        return self.load_clip(*key)

    def load_clip(
        self, epoch: int, index: int, draw: int | None = None, *, layout: Stage2Layout | None = None
    ) -> dict[str, Any]:
        """Read a baseline window or the original-time prefix required by a joint layout."""
        sample_id = self.sample_ids[index]
        record = torch.load(
            self.root / self._latents / f"{sample_id}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=self.dataset == "longvideos",
        )
        gt = record.get("latents") if isinstance(record, dict) else None
        if not isinstance(gt, Tensor) or gt.ndim != 4 or not gt.is_floating_point():
            raise ValueError(f"{sample_id}: expected floating GT [C,T,H,W]")
        conditions = self.conditions(sample_id)
        seed = f"{self.seed}/{self.dataset}/{epoch}/{sample_id}"
        # The training sampler supplies a replayable global draw. Direct/worker
        # calls also advance when the same item is read twice within one epoch.
        if epoch == -1:
            mask_seed = f"validation/{seed}"
        elif draw is not None:
            mask_seed = f"mask/{seed}/{draw}"
        else:
            worker = get_worker_info()
            mask_seed = f"direct/{seed}/{self._rank}/{worker.seed if worker else 0}/{self._draw}"
            self._draw += 1
        metadata = sample_mask(random.Random(mask_seed), self.mask_config)
        generation_mask = metadata.pop("generation_mask")
        height, width = generation_mask.shape
        if gt.shape != (128, record.get("num_frames"), height, width) or (
            record.get("height"),
            record.get("width"),
            record.get("fps"),
        ) != (height, width, 24):
            raise ValueError(
                f"{sample_id}: expected GT [128,T,{height},{width}] with matching latent metadata at 24 fps, "
                f"got {tuple(gt.shape)}"
            )
        metadata.update(sample_id=sample_id, seed=self.seed, epoch=epoch)
        crop, start, length = read_observation_crop(
            self.videos / f"{sample_id}.mp4",
            metadata,
            gt.shape[1],
            self.window,
            random.Random("time/" + seed),
            fixed_length=self.dataset == "121f",
            layout=layout,
        )
        x, y, right, bottom = metadata["bbox_latent"]
        return {
            "id": sample_id,
            "gt": gt[:, start : start + length],
            "conditions": conditions,
            "crop": crop,
            "box": (y, x, bottom, right),
            "frame_ids": torch.arange(start, start + length),
            "fps": metadata["fps"],
            "rgb_frames": (length - 1) * STRIDE + 1,
            "generation_mask": generation_mask,
            "mask_metadata": metadata,
        }


def collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack targets and text, keeping variable-size RGB crops separate."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    keys = samples[0]["conditions"].keys()
    if any(sample["conditions"].keys() != keys for sample in samples):
        raise ValueError("Condition tensor keys must match across a batch")
    # A clip shorter than the configured window limits the batch. Never pad training targets.
    length = min(s["gt"].shape[1] for s in samples)
    crops, metadata = [], []
    for sample in samples:
        meta = sample["mask_metadata"].copy()
        start, _ = meta["latent_range"]
        first, _ = meta["rgb_range"]
        stop = (start + length - 1) * STRIDE + 1
        meta.update(latent_range=(start, start + length), rgb_range=(first, stop))
        metadata.append(meta)
        crops.append(sample["crop"][: stop - first])
    return {
        "gt": torch.stack([s["gt"][:, :length] for s in samples]),
        "conditions": {k: torch.stack([s["conditions"][k] for s in samples]) for k in keys},
        "crops": crops,
        "boxes": [s["box"] for s in samples],
        "generation_mask": torch.stack([s["generation_mask"] for s in samples]),
        "fps": torch.full((len(samples),), 24.0),
        "ids": [s["id"] for s in samples],
        "frame_ids": torch.stack([s["frame_ids"][:length] for s in samples]),
        "mask_metadata": metadata,
    }
