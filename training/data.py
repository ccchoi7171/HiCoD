"""Match cached targets with dynamically cropped RGB observations."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import Dataset, get_worker_info

from models.ltx import LTXVideo, project_path
from models.observation_memory import ObservationMemoryBank
from training.sampling import Stage2Layout

SCALE = 32
STRIDE = 8
CLIP_LATENTS = 16  # 121 RGB frames
# LTX-2.5 encoder: 23/9/5/5 causal 3-tap convolutions at temporal strides
# 1/2/4/8, plus 7 frames from the three space-to-depth reductions.
HISTORY = (2 * (23 + 9 * 2 + 5 * 4 + 5 * 8) + 7 + STRIDE - 1) // STRIDE
DIRECTIONS = (
    "Left",
    "Right",
    "Top",
    "Bottom",
    "Top-Left",
    "Top-Right",
    "Bottom-Left",
    "Bottom-Right",
    "Left-Right",
    "Top-Bottom",
    "All Directions",
)


@lru_cache(maxsize=1)
def _default_mask_config() -> dict:
    return yaml.safe_load(project_path("configs/train.yaml").read_text())["spatial_mask"]


def _axis_margins(grid: int, before: bool, after: bool, minimum: int) -> list[tuple[int, int]]:
    """Keep at least one observed cell, extending only the selected sides."""
    return [
        (a, b)
        for a in (range(minimum, grid) if before else (0,))
        for b in (range(minimum, grid - a) if after else (0,))
    ]


@lru_cache(maxsize=32)
def _areas(
    grid: int,
    direction: str,
    symmetric: bool | None,
    ratio: tuple[float, float],
    split: tuple[float, float],
    minimum: int = 1,
) -> dict[int, list[tuple[int, int, int, int]]]:
    """Index every feasible combination of left, right, top and bottom margins by generated area."""
    sides = DIRECTIONS[:4] if direction == "All Directions" else direction.split("-")
    horizontal = _axis_margins(grid, "Left" in sides, "Right" in sides, minimum)
    vertical = _axis_margins(grid, "Top" in sides, "Bottom" in sides, minimum)
    grouped: dict[int, list[tuple[int, int, int, int]]] = {}
    cells = grid**2
    for left, right in horizontal:
        dx = left + right
        for top, bottom in vertical:
            dy = top + bottom
            area = cells - (grid - dx) * (grid - dy)
            if not ratio[0] <= area / cells <= ratio[1]:
                continue
            if symmetric is not None and symmetric != (abs(left - right) <= 1 and abs(top - bottom) <= 1):
                continue
            if symmetric is False and any(
                not split[0] <= margin / total <= split[1] for margin, total in ((left, dx), (top, dy)) if total
            ):
                continue
            grouped.setdefault(area, []).append((left, right, top, bottom))
    if not grouped:
        raise ValueError(f"No feasible mask for {direction}, symmetric={symmetric}")
    return grouped


def sample_mask(rng: random.Random, config: dict | None = None) -> dict[str, Any]:
    """Sample one time-invariant mask. True cells are generated, and boxes are observed xyxy."""
    cfg = _default_mask_config() if config is None else config
    size = cfg["canvas_size"]
    if type(size) is not int or size <= 0 or size % SCALE:
        raise ValueError(f"Training canvas_size must be a positive multiple of {SCALE} pixels")
    grid = size // SCALE
    probabilities = cfg["probabilities"]
    if (
        probabilities.keys() != set(DIRECTIONS)
        or math.fsum(probabilities.values()) != 1
        or min(probabilities.values()) < 0
    ):
        raise ValueError("Expected 11 nonnegative mask probabilities summing to 1")
    direction = rng.choices(DIRECTIONS, weights=[probabilities[name] for name in DIRECTIONS])[0]
    rules = cfg["all_directions"] if direction == "All Directions" else cfg
    ratio = tuple(rules["generation_ratio"])
    margin_px = rules.get("min_margin_px", SCALE)
    if type(margin_px) is not int or margin_px <= 0 or margin_px % SCALE:
        raise ValueError(f"min_margin_px must be a positive multiple of {SCALE} pixels")
    split = tuple(cfg["asymmetric_split"])
    target = rng.uniform(*ratio)
    symmetric = None
    if direction in ("Left-Right", "Top-Bottom", "All Directions"):
        key = "all" if direction == "All Directions" else "opposite"
        symmetric = rng.random() < cfg["symmetry_probability"][key]

    def axis_target(paired: bool) -> float | None:
        if not paired:
            return None
        return 0.5 if symmetric else rng.uniform(*split)

    tx = axis_target(direction in ("Left-Right", "All Directions"))
    ty = axis_target(direction in ("Top-Bottom", "All Directions"))
    options = _areas(grid, direction, symmetric, ratio, split, margin_px // SCALE)
    area = min(options, key=lambda n: abs(n - target * grid**2))
    placements = options[area]
    if symmetric is not None:
        # Compare every aspect ratio at this area before breaking ties randomly.
        errors = [
            (abs(left / (left + right) - tx) if tx is not None else 0)
            + (abs(top / (top + bottom) - ty) if ty is not None else 0)
            for left, right, top, bottom in placements
        ]
        best = min(errors)
        placements = [p for p, error in zip(placements, errors, strict=True) if error <= best + 1e-12]
    x, pad_right, y, pad_bottom = rng.choice(placements)
    right, bottom = grid - pad_right, grid - pad_bottom
    box = [x, y, right, bottom]
    actual = (grid**2 - (right - x) * (bottom - y)) / grid**2
    if not ratio[0] <= actual <= ratio[1]:
        raise ValueError("Generated area outside the configured interval")
    mask = torch.ones((grid, grid), dtype=torch.bool)
    mask[y:bottom, x:right] = False
    return {
        "mask_type": direction,
        "symmetric": symmetric,
        "target_split": [tx, ty],
        "target_generation_ratio": target,
        "actual_generation_ratio": actual,
        "canvas_size": [size, size],
        "bbox_format": "xyxy_exclusive",
        "bbox_latent": box,
        "bbox_pixel": [v * SCALE for v in box],
        "generation_mask": mask,
    }


def _read_crop(
    path: Path,
    metadata: dict,
    latent_count: int,
    window: int,
    rng: random.Random,
    *,
    fixed_length: bool,
    layout: Stage2Layout | None,
) -> tuple[Tensor, int, int]:
    """Seek to a keyframe, then decode and crop the exact causal interval on CPU."""
    x, y, right, bottom = metadata["bbox_pixel"]
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        frames = stream.frames
        height, width = metadata["canvas_size"]
        if (codec.width, codec.height) != (width, height) or stream.average_rate != 24 or frames < 1:
            raise ValueError(
                f"{path.name}: expected {width}x{height} at 24 fps with a known frame count, "
                f"got {codec.width}x{codec.height} at {stream.average_rate} fps ({frames} frames)"
            )
        if fixed_length and frames != 121:
            raise ValueError(f"{path.name}: expected 121 RGB frames")
        # Exclude a final partially padded causal group from both targets and observations.
        valid = 1 + (frames - 1) // STRIDE
        padded = 1 + (frames - 1 + STRIDE - 1) // STRIDE
        if latent_count not in (valid, padded):
            raise ValueError(f"{path.name}: {frames} RGB frames do not match {latent_count} GT latents")
        if layout is None:
            length = min(valid, window)
            start = rng.randrange(valid - length + 1)
        else:
            # The joint bank indexes from real L0. Stop after the requested right memory flank.
            start = 0
            length = layout.indices[-1] + layout.radius + 1
            if fixed_length or length > valid or (not layout.clip_start and layout.first_index <= layout.radius):
                raise ValueError(f"{path.name}: invalid longvideos layout or memory flanks")
        first = max(0, start - HISTORY) * STRIDE
        stop = (start + length - 1) * STRIDE + 1
        codec.thread_count = 2
        origin = stream.start_time or 0
        if first:
            container.seek(origin + int(first / (24 * stream.time_base)), stream=stream, backward=True)
        crop = np.empty((stop - first, bottom - y, right - x, 3), dtype=np.uint8)
        next_frame = first
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError(f"{path.name}: missing frame timestamp")
            index = (frame.pts - origin) * stream.time_base * 24
            if index < first:
                continue
            if index != next_frame:
                raise ValueError(f"{path.name}: expected RGB frame {next_frame}, got {index}")
            crop[next_frame - first] = frame.to_ndarray(format="rgb24")[y:bottom, x:right]
            next_frame += 1
            if next_frame == stop:
                break
        if next_frame != stop:
            raise ValueError(f"{path.name}: truncated RGB interval")
    metadata.update(frames=frames, fps=24, rgb_range=(first, stop), latent_range=(start, start + length))
    return torch.from_numpy(crop).permute(0, 3, 1, 2), start, length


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
        self.root = project_path(Path(root) / "cache" / dataset)
        self.videos = project_path(Path(root) / "dataset" / dataset)
        ids = {p.stem for p in self.videos.glob("*.mp4")}
        for field in ("latents", "conditions"):
            cached = {p.stem for p in (self.root / field).glob("*.pt")}
            if cached != ids:
                raise ValueError(
                    f"{dataset}/{field}: unmatched IDs, missing {sorted(ids - cached)[:3]}, "
                    f"extra {sorted(cached - ids)[:3]}"
                )
        if not ids:
            raise ValueError(f"No matched RGB, GT and text samples for {dataset}")
        self.sample_ids = sorted(ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def conditions(self, sample_id: str) -> dict[str, Tensor]:
        record = torch.load(self.root / "conditions" / f"{sample_id}.pt", map_location="cpu", weights_only=True)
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
            self.root / "latents" / f"{sample_id}.pt",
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
        crop, start, length = _read_crop(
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


@torch.no_grad()
def encode_observations(model: LTXVideo, batch: dict) -> list[Tensor]:
    """Encode just the independent RGB crops and drop any causal warm-up latents."""
    device = model._target.device
    length = batch["gt"].shape[2]
    observations = []
    for crop, box, metadata in zip(batch["crops"], batch["boxes"], batch["mask_metadata"], strict=True):
        # Bound VAE activations even for a long joint prefix. Retain only outputs
        # with their full causal context, without blending or changing the time grid.
        chunks = []
        end = 0
        start, limit = metadata["latent_range"]
        first_rgb, stop_rgb = metadata["rgb_range"]
        history = start - first_rgb // STRIDE
        if (
            history < 0
            or limit - start != length
            or first_rgb % STRIDE
            or stop_rgb != (limit - 1) * STRIDE + 1
            or len(crop) != stop_rgb - first_rgb
        ):
            raise ValueError(f"{metadata['sample_id']}: RGB crop and latent time range do not match")
        while end < length:
            first = max(0, history + end - HISTORY)
            stop = min(history + length, first + HISTORY + CLIP_LATENTS)
            pixels = crop[first * STRIDE : (stop - 1) * STRIDE + 1]
            bank = ObservationMemoryBank.from_video(
                model,
                pixels.to(device, non_blocking=True),
                fps=metadata["fps"],
                canvas_size=tuple(batch["gt"].shape[-2:]),
                box=box,
                storage_device=device,
            )
            chunks.append(bank.latent[:, history + end - first :].contiguous())
            end = stop - history
        observed = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
        if observed.shape[:2] != (batch["gt"].shape[1], length) or not torch.isfinite(observed).all():
            raise ValueError(f"{metadata['sample_id']}: invalid observation latent")
        metadata["latent_shape"] = list(observed.shape)
        observations.append(observed)
    return observations
