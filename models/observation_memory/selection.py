"""Sparse references in original latent time, independent of spatial pooling."""

from collections.abc import Iterable
from itertools import pairwise

from torch import Tensor


def _indices(values: Iterable[int], num_frames: int) -> list[int]:
    indices = values.tolist() if isinstance(values, Tensor) else list(values)
    if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < num_frames for i in indices):
        raise ValueError("Expected a sequence of valid latent frame indices")
    if len(set(indices)) != len(indices):
        raise ValueError("Active indices must be unique")
    return sorted(indices)


def select_memory(
    global_active_indices: Iterable[int],
    window_active_indices: Iterable[int],
    *,
    num_frames: int,
    clip_radius: int | None = None,
) -> dict[int, tuple[int, ...]]:
    """Map each window active to its nearest inactive frames between global actives.

    Only the actual global layout defines ownership. A midpoint belongs to both
    neighbors. No interval is synthesized outside the first or last active by
    default. ``clip_radius`` explicitly enables the real flanks of a Stage 2
    training clip whose evenly spaced active indices are the complete window.
    """
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("Expected a positive number of valid latent frames")
    active = _indices(global_active_indices, num_frames)
    window = _indices(window_active_indices, num_frames)
    if not set(window).issubset(active):
        raise ValueError("Window actives must be a subset of global actives")
    if clip_radius is not None:
        if type(clip_radius) is not int or clip_radius < 1:
            raise ValueError("clip_radius must be a positive integer")
        if len(active) < 2 or active != window:
            raise ValueError("Training clip flanks require at least two global actives as the complete window")
        if any(right - left != 2 * clip_radius for left, right in pairwise(active)):
            raise ValueError("Training clip actives must be evenly spaced at twice clip_radius")
        if active[0] != 0 and active[0] <= clip_radius:
            raise ValueError("The first active does not have its requested left Memory radius")
        if active[-1] + clip_radius >= num_frames:
            raise ValueError("The last active does not have its requested right Memory radius")
    refs: dict[int, list[int]] = {i: [] for i in window}
    for left, right in pairwise(active):
        if left in refs:
            refs[left].extend(range(left + 1, (left + right) // 2 + 1))
        if right in refs:
            refs[right].extend(range((left + right + 1) // 2, right))
    if clip_radius is not None:
        if active[0] != 0:
            refs[active[0]][:0] = range(active[0] - clip_radius, active[0])
        refs[active[-1]].extend(range(active[-1] + 1, active[-1] + clip_radius + 1))
    return {i: tuple(frames) for i, frames in refs.items()}
