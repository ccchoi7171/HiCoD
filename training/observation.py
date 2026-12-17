"""Decode observed RGB crops and encode independent observation latents."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from torch import Tensor

from hicod.memory import ObservationMemoryBank
from models.ltx import LatentBox, LTXVideo
from training.stage2.sampling import Stage2Layout

STRIDE = 8
CLIP_LATENTS = 16  # 121 RGB frames
# LTX-2.5 encoder: 23/9/5/5 causal 3-tap convolutions at temporal strides
# 1/2/4/8, plus 7 frames from the three space-to-depth reductions.
HISTORY = (2 * (23 + 9 * 2 + 5 * 4 + 5 * 8) + 7 + STRIDE - 1) // STRIDE


def read_observation_crop(
    path: Path,
    metadata: dict[str, Any],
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
        valid = 1 + (frames - 1) // STRIDE
        padded = 1 + (frames - 1 + STRIDE - 1) // STRIDE
        if latent_count not in (valid, padded):
            raise ValueError(f"{path.name}: {frames} RGB frames do not match {latent_count} GT latents")
        if layout is None:
            length = min(valid, window)
            start = rng.randrange(valid - length + 1)
        else:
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


@torch.no_grad()
def _encode_crop(
    model: LTXVideo, crop: Tensor, box: LatentBox, metadata: dict[str, Any], canvas_shape: torch.Size
) -> Tensor:
    """Encode only observed RGB. The full canvas contributes its shape, never pixel or GT values."""
    device = model.device
    channels, length, height, width = canvas_shape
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
    # Keep causal overlap on the original stride grid and discard warm-up outputs.
    while end < length:
        first = max(0, history + end - HISTORY)
        stop = min(history + length, first + HISTORY + CLIP_LATENTS)
        pixels = crop[first * STRIDE : (stop - 1) * STRIDE + 1]
        bank = ObservationMemoryBank.from_video(
            model,
            pixels.to(device, non_blocking=True),
            fps=metadata["fps"],
            canvas_size=(height, width),
            box=box,
            storage_device=device,
        )
        chunks.append(bank.latent[:, history + end - first :].contiguous())
        end = stop - history
    observed = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
    if observed.shape[:2] != (channels, length) or not torch.isfinite(observed).all():
        raise ValueError(f"{metadata['sample_id']}: invalid observation latent")
    metadata["latent_shape"] = list(observed.shape)
    return observed


def encode_observations(model: LTXVideo, batch: dict[str, Any]) -> list[Tensor]:
    """Encode variable-size RGB crops in batch order."""
    return [
        _encode_crop(model, crop, box, metadata, batch["gt"].shape[1:])
        for crop, box, metadata in zip(batch["crops"], batch["boxes"], batch["mask_metadata"], strict=True)
    ]


def encode_bank(model: LTXVideo, item: dict[str, Any]) -> ObservationMemoryBank:
    """Encode one joint training clip on its original timeline, starting at L0."""
    if item["mask_metadata"]["latent_range"][0] != 0:
        raise ValueError("A joint observation bank must start at the original L0")
    crop = _encode_crop(model, item["crop"], item["box"], item["mask_metadata"].copy(), item["gt"].shape)
    return ObservationMemoryBank(
        crop,
        item["rgb_frames"],
        item["fps"],
        tuple(item["gt"].shape[-2:]),
        item["box"],
        scale_factors=model.scale_factors,
        storage_device=crop.device,
    )
