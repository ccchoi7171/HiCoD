"""Dataset adapter for HiCoD's matched precomputed training cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from models.ltx import LatentBox, project_path


class CachedDataset(Dataset[dict[str, Any]]):
    """Load matched GT, observation, text and mask-metadata records by sample ID."""

    _FILES = {
        "latents": ".pt",
        "conditions": ".pt",
        "observations": ".pt",
        "mask_metadata": ".json",
    }

    def __init__(self, root: str | Path) -> None:
        self.root = project_path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Cache directory does not exist: {self.root}")

        id_sets: dict[str, set[str]] = {}
        for directory, suffix in self._FILES.items():
            path = self.root / directory
            if not path.is_dir():
                raise FileNotFoundError(f"Missing cache directory: {path}")
            id_sets[directory] = {item.stem for item in path.glob(f"*{suffix}")}

        expected = id_sets["latents"]
        if not expected:
            raise ValueError(f"No cached samples found in {self.root / 'latents'}")
        mismatches = {
            name: (sorted(expected - ids)[:3], sorted(ids - expected)[:3])
            for name, ids in id_sets.items()
            if ids != expected
        }
        if mismatches:
            raise ValueError(f"Cache Sample IDs do not match: {mismatches}")
        self.sample_ids = sorted(expected)

    def __len__(self) -> int:
        return len(self.sample_ids)

    @staticmethod
    def _load_tensor_record(path: Path) -> dict[str, Any]:
        record = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(record, dict):
            raise TypeError(f"Expected a tensor record dictionary: {path}")
        return record

    @staticmethod
    def _validate_latent(record: dict[str, Any], sample_id: str, kind: str) -> Tensor:
        latent = record.get("latents")
        if not isinstance(latent, Tensor) or latent.ndim != 4 or not latent.is_floating_point():
            raise ValueError(f"{sample_id}: {kind} latents must be floating [C,T,H,W]")
        expected = (record.get("num_frames"), record.get("height"), record.get("width"))
        if latent.shape[1:] != expected:
            raise ValueError(f"{sample_id}: inconsistent {kind} latent dimensions")
        return latent

    @staticmethod
    def _validate_box(values: Any, canvas: tuple[int, int], sample_id: str) -> LatentBox:
        if (
            not isinstance(values, list)
            or len(values) != 4
            or any(type(value) is not int for value in values)
        ):
            raise ValueError(f"{sample_id}: bbox_latent must be integer xyxy")
        x1, y1, x2, y2 = values
        height, width = canvas
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{sample_id}: bbox_latent is outside the GT canvas")
        return y1, x1, y2, x2

    @staticmethod
    def _validate_conditions(conditions: dict[str, Any], sample_id: str) -> dict[str, Tensor]:
        required = ("video_prompt_embeds", "prompt_attention_mask")
        if any(not isinstance(conditions.get(key), Tensor) for key in required):
            raise ValueError(f"{sample_id}: missing cached video text features or attention mask")
        result = {key: value for key, value in conditions.items() if isinstance(value, Tensor)}
        video = result["video_prompt_embeds"]
        mask = result["prompt_attention_mask"]
        if video.ndim != 2 or mask.ndim != 1 or video.shape[0] != mask.shape[0]:
            raise ValueError(f"{sample_id}: text embedding and attention mask shapes do not match")
        if "audio_prompt_embeds" in result and result["audio_prompt_embeds"].shape[0] != mask.shape[0]:
            raise ValueError(f"{sample_id}: audio text embedding and attention mask shapes do not match")
        return result

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id = self.sample_ids[index]
        gt_record = self._load_tensor_record(self.root / "latents" / f"{sample_id}.pt")
        observation_record = self._load_tensor_record(self.root / "observations" / f"{sample_id}.pt")
        conditions = self._load_tensor_record(self.root / "conditions" / f"{sample_id}.pt")
        metadata = json.loads((self.root / "mask_metadata" / f"{sample_id}.json").read_text())

        if metadata.get("sample_id") != sample_id or metadata.get("bbox_format") != "xyxy_exclusive":
            raise ValueError(f"{sample_id}: inconsistent ID or unsupported bounding box format")
        gt = self._validate_latent(gt_record, sample_id, "GT")
        observation = self._validate_latent(observation_record, sample_id, "observation")
        box = self._validate_box(metadata.get("bbox_latent"), (gt.shape[-2], gt.shape[-1]), sample_id)
        y1, x1, y2, x2 = box
        if observation.shape != (gt.shape[0], gt.shape[1], y2 - y1, x2 - x1):
            raise ValueError(f"{sample_id}: observation shape does not match its latent bounding box")
        if list(observation.shape) != metadata.get("latent_shape"):
            raise ValueError(f"{sample_id}: observation shape does not match mask metadata")

        fps_value = metadata.get("fps")
        record_rates = [record.get("fps") for record in (gt_record, observation_record)]
        if (
            isinstance(fps_value, bool)
            or not isinstance(fps_value, (int, float))
            or any(isinstance(rate, bool) or not isinstance(rate, (int, float)) for rate in record_rates)
        ):
            raise ValueError(f"{sample_id}: invalid frame rate")
        fps = float(fps_value)
        rates = cast(list[int | float], record_rates)
        if fps <= 0 or any(float(rate) != fps for rate in rates):
            raise ValueError(f"{sample_id}: inconsistent frame rate")
        pixel_box = metadata.get("bbox_pixel")
        canvas_size = metadata.get("canvas_size")
        if (
            not isinstance(pixel_box, list)
            or len(pixel_box) != 4
            or any(type(value) is not int for value in pixel_box)
            or not isinstance(canvas_size, list)
            or len(canvas_size) != 2
        ):
            raise ValueError(f"{sample_id}: invalid pixel bounding box or canvas size")
        px1, py1, px2, py2 = pixel_box
        canvas_height, canvas_width = canvas_size
        if not (0 <= px1 < px2 <= canvas_width and 0 <= py1 < py2 <= canvas_height):
            raise ValueError(f"{sample_id}: bbox_pixel is outside the pixel canvas")
        latent_height, latent_width = gt.shape[-2:]
        if canvas_height % latent_height or canvas_width % latent_width:
            raise ValueError(f"{sample_id}: pixel and latent canvas sizes are not aligned")
        scale_y, scale_x = canvas_height // latent_height, canvas_width // latent_width
        expected_pixel_box = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
        if pixel_box != expected_pixel_box:
            raise ValueError(f"{sample_id}: pixel and latent bounding boxes are not aligned")

        return {
            "id": sample_id,
            "gt": gt,
            "observation": observation,
            "rgb_frames": metadata.get("frames"),
            "box": box,
            "fps": fps,
            "conditions": self._validate_conditions(conditions, sample_id),
        }


def collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-size fields while preserving variable observation shapes."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    condition_keys = set(samples[0]["conditions"])
    if any(set(sample["conditions"]) != condition_keys for sample in samples):
        raise ValueError("Condition tensor keys must match across a batch")
    try:
        gt = torch.stack([sample["gt"] for sample in samples])
        conditions = {
            key: torch.stack([sample["conditions"][key] for sample in samples]) for key in condition_keys
        }
    except RuntimeError as error:
        raise ValueError("GT and condition tensor shapes must match across a batch") from error
    return {
        "gt": gt,
        "observations": [sample["observation"] for sample in samples],
        "boxes": [sample["box"] for sample in samples],
        "fps": torch.tensor([sample["fps"] for sample in samples], dtype=torch.float32),
        "conditions": conditions,
        "ids": [sample["id"] for sample in samples],
    }
