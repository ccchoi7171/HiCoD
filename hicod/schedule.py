"""Pure temporal schedule shared by hierarchical inference and Stage 2 training."""

from __future__ import annotations

from dataclasses import dataclass


def initial_depth(num_frames: int, max_active: int) -> int:
    """Smallest depth whose active set has at most ``max_active`` entries."""
    if type(num_frames) is not int or type(max_active) is not int or num_frames < 1 or max_active < 1:
        raise ValueError("Frame counts must be positive integers")
    return ((num_frames - 1) // max_active).bit_length()


def window_ranges(count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Half-open offsets in the ordered active set, including a short tail."""
    if (
        type(count) is not int
        or type(size) is not int
        or type(overlap) is not int
        or count < 1
        or size < 1
        or not 0 <= 2 * overlap <= size
        or size == overlap
    ):
        raise ValueError("Expected positive integer count/size and 0 <= 2*overlap <= size")
    windows: list[tuple[int, int]] = []
    for start in range(0, count, size - overlap):
        end = min(start + size, count)
        windows.append((start, end))
        if end == count:
            break
    return windows


def birth_depth(frame_id: int, first_depth: int) -> int:
    """Depth at which a global latent ID first appears in the inference loop."""
    if type(frame_id) is not int or frame_id < 0 or type(first_depth) is not int or first_depth < 0:
        raise ValueError("frame_id and first_depth must be nonnegative integers")
    if frame_id == 0:
        return first_depth
    return min(first_depth, (frame_id & -frame_id).bit_length() - 1)


def active_ids(num_frames: int, depth: int) -> tuple[int, ...]:
    if type(num_frames) is not int or num_frames < 1 or type(depth) is not int or depth < 0:
        raise ValueError("num_frames must be positive and depth nonnegative")
    return tuple(range(0, num_frames, 1 << depth))


def sigma_at(step: int, end_step: int, birth: int, insertion_interval: int, denoising_steps: int) -> float:
    """Remaining fraction of one active's lifetime at an existing global step."""
    if any(type(value) is not int for value in (step, end_step, birth, insertion_interval, denoising_steps)):
        raise TypeError("Schedule values must be integers")
    if not 0 <= step <= end_step or birth < 0 or insertion_interval < 1 or denoising_steps < 1:
        raise ValueError("Invalid sigma schedule values")
    return (end_step - step) / (birth * insertion_interval + denoising_steps)


def schedule_end(first_depth: int, insertion_interval: int, denoising_steps: int) -> int:
    if any(type(value) is not int for value in (first_depth, insertion_interval, denoising_steps)):
        raise TypeError("Schedule values must be integers")
    if first_depth < 0 or insertion_interval < 1 or denoising_steps < 1:
        raise ValueError("Invalid schedule values")
    return first_depth * insertion_interval + denoising_steps


def depth_bounds(first_depth: int, depth: int, insertion_interval: int, denoising_steps: int) -> tuple[int, int]:
    """Global step bounds for a depth, matching the inference loop."""
    end = schedule_end(first_depth, insertion_interval, denoising_steps)
    if type(depth) is not int or not 0 <= depth <= first_depth:
        raise ValueError("depth must be between zero and first_depth")
    start = (first_depth - depth) * insertion_interval
    return start, start + insertion_interval if depth else end


def linear_sigma_values(
    step: int,
    end_step: int,
    births: tuple[int, ...],
    insertion_interval: int,
    denoising_steps: int,
) -> tuple[float, ...]:
    return tuple(sigma_at(step, end_step, birth, insertion_interval, denoising_steps) for birth in births)


@dataclass(frozen=True)
class TimelinePoint:
    """The complete global inference state before one Euler update."""

    total: int
    depth: int
    step: int
    end_step: int
    ids: tuple[int, ...]
    birth: tuple[int, ...]
    sigmas: tuple[float, ...]
    entry: bool


def timeline_point(
    total: int,
    step: int,
    *,
    max_active: int,
    insertion_interval: int,
    denoising_steps: int,
) -> TimelinePoint:
    """Reconstruct exactly the active set used by hierarchical inference."""
    first = initial_depth(total, max_active)
    end_step = schedule_end(first, insertion_interval, denoising_steps)
    if type(step) is not int or not 0 <= step < end_step:
        raise ValueError(f"step must be in [0, {end_step})")
    depth = max(0, first - step // insertion_interval)
    start, _ = depth_bounds(first, depth, insertion_interval, denoising_steps)
    ids = active_ids(total, depth)
    births = tuple(birth_depth(i, first) for i in ids)
    sigmas = linear_sigma_values(step, end_step, births, insertion_interval, denoising_steps)
    if not all(0 < sigma <= 1 for sigma in sigmas):
        raise RuntimeError("Timeline produced a nonexistent or converged active")
    return TimelinePoint(total, depth, step, end_step, ids, births, sigmas, step == start)
