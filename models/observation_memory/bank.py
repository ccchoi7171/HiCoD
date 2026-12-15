"""One unpooled observation per video. Spatial metadata uses half-open yxyx."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from ltx_core.types import VIDEO_SCALE_FACTORS, SpatioTemporalScaleFactors, VideoPixelShape
from torch import Tensor

from models.ltx import LatentBox, LTXVideo, align_frames

if TYPE_CHECKING:
    from ltx_core.tiling import TilingConfig


@dataclass(frozen=True, eq=False)
class ObservationMemoryBank:
    """Store a cached [C,T,H,W] RGB-crop latent or prepare it once with from_video.

    canvas_size and box use the full latent grid. Time starts at the original
    frame zero. Same-device cache tensors and frame views share storage and
    must be treated as read-only by callers.
    """

    latent: Tensor
    rgb_frames: int
    fps: float
    canvas_size: tuple[int, int]
    box: LatentBox
    scale_factors: SpatioTemporalScaleFactors = VIDEO_SCALE_FACTORS
    storage_device: torch.device | str = "cpu"

    def __post_init__(self) -> None:
        x = self.latent
        if x.ndim != 4 or not x.is_floating_point() or not x.numel():
            raise ValueError("Expected a nonempty floating [C,T,H,W] observation latent")
        if type(self.rgb_frames) is not int or self.rgb_frames < 1:
            raise ValueError("Expected a positive number of original RGB frames")
        if isinstance(self.fps, bool) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Expected a positive finite FPS")
        if any(type(v) is not int or v <= 0 for v in self.scale_factors):
            raise ValueError("Invalid VAE scale factors")
        if self.num_frames > x.shape[1]:
            raise ValueError("The observation latent does not cover all original RGB frames")
        h, w = self.canvas_size
        y1, x1, y2, x2 = self.box
        if any(type(v) is not int for v in (*self.canvas_size, *self.box)) or not (
            0 <= y1 < y2 <= h and 0 <= x1 < x2 <= w
        ):
            raise ValueError("Expected an integer yxyx box inside the latent canvas")
        if x.shape[-2:] != (y2 - y1, x2 - x1):
            raise ValueError("Observation shape does not match the latent box")
        stored = x.detach().to(self.storage_device)
        object.__setattr__(self, "latent", stored)
        object.__setattr__(self, "storage_device", stored.device)

    @property
    def num_frames(self) -> int:
        """Count a partially valid final causal group, but no padding-only group."""
        stride = self.scale_factors.time
        return 1 + (self.rgb_frames - 1 + stride - 1) // stride

    @property
    def padding_frames(self) -> int:
        return 1 + (self.latent.shape[1] - 1) * self.scale_factors.time - self.rgb_frames

    @property
    def canvas_pixels(self) -> tuple[int, int]:
        h, w = self.canvas_size
        return h * self.scale_factors.height, w * self.scale_factors.width

    @property
    def box_pixels(self) -> LatentBox:
        _, h, w = self.scale_factors
        y1, x1, y2, x2 = self.box
        return y1 * h, x1 * w, y2 * h, x2 * w

    def frame(self, index: int) -> Tensor:
        """Return a [C,H,W] view indexed by the original latent time."""
        if type(index) is not int or not 0 <= index < self.num_frames:
            raise IndexError("Observation index is outside valid latent time")
        return self.latent[:, index]

    @classmethod
    @torch.no_grad()
    def from_video(
        cls,
        model: LTXVideo,
        observation: Tensor,
        *,
        fps: float,
        canvas_size: tuple[int, int],
        box: LatentBox,
        storage_device: torch.device | str = "cpu",
        tiling_config: TilingConfig | None = None,
    ) -> ObservationMemoryBank:
        """Encode an observed [F,3,H,W] RGB crop, uint8 or floating in [0,1]."""
        if observation.ndim != 4 or observation.shape[1] != 3:
            raise ValueError("Expected an RGB crop [F,3,H,W]")
        if not (observation.dtype == torch.uint8 or observation.is_floating_point()):
            raise ValueError("Expected uint8 or floating RGB values")
        scale = model.scale_factors
        y1, x1, y2, x2 = box
        if observation.shape[-2:] != ((y2 - y1) * scale.height, (x2 - x1) * scale.width):
            raise ValueError("RGB crop does not match the latent box")
        aligned, _ = align_frames(observation, scale.time, "pad")
        if tiling_config is not None:
            tiling_config.validate(scale, VideoPixelShape(1, len(aligned), *aligned.shape[-2:], fps))
        # The BF16 cache was normalized from byte values with CUDA FP32
        # reciprocal multiplication. CPU read_video divides by 255 instead,
        # which rounds differently at gray level 127. Keep fractional RGB.
        pixels = aligned.float() if aligned.dtype == torch.uint8 else aligned.float().mul(255.0)
        pixels.mul_(1.0 / 255.0).sub_(0.5).div_(0.5)
        video = pixels.permute(1, 0, 2, 3).unsqueeze(0)
        latent = model.encode_video(video, tiling_config=tiling_config)[0]
        if latent.shape[1] != 1 + (len(aligned) - 1) // scale.time:
            raise ValueError("VAE temporal output does not match the aligned input")
        return cls(latent, len(observation), fps, canvas_size, box, scale, storage_device)
