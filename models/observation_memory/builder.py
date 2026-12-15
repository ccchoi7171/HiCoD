"""Pack one video's sparse observation references for a window of active frames."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from ltx_core.components.patchifiers import VideoLatentPatchifier
from ltx_core.types import VideoLatentShape
from torch import Tensor

from models.ltx import positions_from_bounds

from .bank import ObservationMemoryBank
from .compression import compress_spatial, spatial_kernel
from .selection import select_memory

TokenRange = tuple[int, int]


@dataclass(frozen=True, eq=False)
class MemoryInput:
    """Ranges are half-open offsets into this memory sequence only.

    Frame indices, distances and kernels share the same chronological order.
    Positions are absolute (seconds, y pixels, x pixels), as for active latents.
    """

    tokens: Tensor  # [1,N,C]
    positions: Tensor  # [1,3,N,2]
    frame_indices: tuple[int, ...]
    frame_token_ranges: dict[int, TokenRange]
    reference_map: dict[int, tuple[TokenRange, ...]]
    distances: tuple[int, ...]
    kernel_sizes: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return self.tokens.shape[1]

    @property
    def spatial_bounds(self) -> Tensor:
        return self.positions[:, 1:]


def _group_bounds(bank: ObservationMemoryBank, ids: list[int], kernel: int) -> Tensor:
    """Expand the official patch grid to absolute, clipped [T,3,HW,2] bounds."""
    c, _, h, w = bank.latent.shape
    shape = VideoLatentShape(1, c, len(ids), h, w)
    grid = VideoLatentPatchifier(kernel).get_patch_grid_bounds(shape, device=torch.device("cpu"))
    bounds = grid.view(3, len(ids), -1, 2).transpose(0, 1)
    times = torch.tensor(ids, dtype=torch.long, device="cpu")
    bounds[:, 0] = torch.stack((times, times + 1), dim=-1)[:, None]
    y1, x1, y2, x2 = bank.box
    bounds[:, 1].add_(y1).clamp_max_(y2)
    bounds[:, 2].add_(x1).clamp_max_(x2)
    return bounds


def build_observation_memory(
    memory_bank: ObservationMemoryBank,
    depth: int | None,
    global_active_indices: Iterable[int],
    window_active_indices: Iterable[int],
    device: torch.device | str,
    *,
    clip_radius: int | None = None,
) -> MemoryInput:
    """Compress on the bank device, then transfer only packed data to the target.

    Depth labels the layout. Its nominal stride 2**depth never overrides the
    supplied global indices, including after nonuniform active insertions.
    """
    if depth is None and clip_radius is None:
        raise ValueError("Only sampled training clips can omit depth")
    if depth is not None and (type(depth) is not int or depth < 0):
        raise ValueError("Depth must be a nonnegative integer")
    refs = select_memory(
        global_active_indices,
        window_active_indices,
        num_frames=memory_bank.num_frames,
        clip_radius=clip_radius,
    )
    # Each owner is globally nearest. Shared midpoints have the same distance.
    distance = {j: abs(j - i) for i, frames in refs.items() for j in frames}
    indices = tuple(sorted(distance))
    distances = tuple(distance[j] for j in indices)
    kernels = tuple(map(spatial_kernel, distances))
    groups: dict[int, list[int]] = defaultdict(list)
    for j, k in zip(indices, kernels, strict=True):
        groups[k].append(j)

    # Batch frames with identical pooling geometry, never pool across time.
    latent = memory_bank.latent
    patchifier = VideoLatentPatchifier(1)
    tokens: dict[int, Tensor] = {}
    bounds: dict[int, Tensor] = {}
    for kernel, ids in groups.items():
        take = torch.tensor(ids, dtype=torch.long, device=latent.device)
        frames = latent.transpose(0, 1).index_select(0, take)
        pooled = compress_spatial(frames, kernel)
        packed = patchifier.patchify(pooled.unsqueeze(2))
        tokens.update(zip(ids, packed.unbind(), strict=True))
        bounds.update(zip(ids, _group_bounds(memory_bank, ids, kernel).unbind(), strict=True))

    ranges: dict[int, TokenRange] = {}
    offset = 0
    for j in indices:
        end = offset + tokens[j].shape[0]
        ranges[j] = (offset, end)
        offset = end
    reference_map = {i: tuple(ranges[j] for j in frames) for i, frames in refs.items()}
    if indices:
        sequence = torch.cat([tokens[j] for j in indices]).unsqueeze(0).to(device)
        grid = torch.cat([bounds[j] for j in indices], dim=1).unsqueeze(0).to(device)
        positions = positions_from_bounds(grid, memory_bank.scale_factors, memory_bank.fps)
    else:
        sequence = latent.new_empty((1, 0, latent.shape[0]), device=device)
        positions = torch.empty((1, 3, 0, 2), dtype=torch.float32, device=device)
    return MemoryInput(sequence, positions, indices, ranges, reference_map, distances, kernels)
