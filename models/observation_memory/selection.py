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
    global_active_indices: Iterable[int], window_active_indices: Iterable[int], *, num_frames: int
) -> dict[int, tuple[int, ...]]:
    """Map each window active to its nearest inactive frames between global actives.

    Only the actual global layout defines ownership. A midpoint belongs to both
    neighbors. No interval is synthesized outside the first or last active.
    """
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("Expected a positive number of valid latent frames")
    active = _indices(global_active_indices, num_frames)
    window = _indices(window_active_indices, num_frames)
    if not set(window).issubset(active):
        raise ValueError("Window actives must be a subset of global actives")
    refs: dict[int, list[int]] = {i: [] for i in window}
    for left, right in pairwise(active):
        if left in refs:
            refs[left].extend(range(left + 1, (left + right) // 2 + 1))
        if right in refs:
            refs[right].extend(range((left + right + 1) // 2, right))
    return {i: tuple(frames) for i, frames in refs.items()}
