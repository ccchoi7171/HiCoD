"""Stage 2 temporal layouts for a long video with a single observation crop."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage2Layout:
    """A real latent-time training layout with an explicit Memory radius."""

    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.indices) < 2 or any(type(i) is not int or i < 0 for i in self.indices):
            raise ValueError("Expected at least two nonnegative latent indices")
        if (
            self.interval < 2
            or self.interval % 2
            or any(i != self.first_index + j * self.interval for j, i in enumerate(self.indices))
        ):
            raise ValueError("Stage 2 indices must increase by a constant even interval")

    @property
    def interval(self) -> int:
        return self.indices[1] - self.indices[0]

    @property
    def clip_start(self) -> bool:
        return self.first_index == 0

    @property
    def radius(self) -> int:
        return self.interval // 2

    @property
    def active_count(self) -> int:
        return len(self.indices)

    @property
    def first_index(self) -> int:
        return self.indices[0]


def valid_stage2_layouts(
    num_frames: int,
    *,
    clip_start: bool | None = None,
    active_count: int | None = None,
    interval: int | None = None,
    first_index: int | None = None,
) -> tuple[Stage2Layout, ...]:
    """Enumerate every valid Stage 2 layout from the sampling inequalities.

    ``clip_start=True`` fixes the first active at L0 and has no left flank.
    ``False`` uses only ordinary L1..L(T-1) positions with both flanks.
    ``None`` includes both policies. Optional fields filter, rather than alter,
    the same generated layout set.
    """
    if type(num_frames) is not int or num_frames < 2:
        raise ValueError("num_frames must be an integer of at least two")
    if clip_start is not None and type(clip_start) is not bool:
        raise ValueError("clip_start must be true, false or None")
    if active_count is not None and (type(active_count) is not int or active_count < 2):
        raise ValueError("active_count must be an integer of at least two")
    if interval is not None and (type(interval) is not int or interval < 2 or interval % 2):
        raise ValueError("interval must be a positive even integer")
    if first_index is not None and (type(first_index) is not int or first_index < 0):
        raise ValueError("first_index must be a nonnegative integer")

    last_index = num_frames - 1
    counts = range(2, num_frames + 1) if active_count is None else (active_count,)
    policies = (False, True) if clip_start is None else (clip_start,)
    layouts: list[Stage2Layout] = []
    for starts_at_zero in policies:
        for count in counts:
            intervals = range(2, 2 * num_frames, 2) if interval is None else (interval,)
            for stride in intervals:
                radius = stride // 2
                starts: range | tuple[int, ...]
                if starts_at_zero:
                    starts = (0,) if (count - 1) * stride + radius <= last_index else ()
                else:
                    low = 1 + radius
                    high = last_index - radius - (count - 1) * stride
                    starts = range(low, high + 1) if low <= high else ()
                for start in starts:
                    if first_index is not None and start != first_index:
                        continue
                    indices = tuple(start + j * stride for j in range(count))
                    layouts.append(Stage2Layout(indices))
    return tuple(layouts)


def sample_stage2(
    num_frames: int,
    rng: random.Random,
    *,
    clip_start: bool | None = None,
    active_count: int | None = None,
    interval: int | None = None,
    first_index: int | None = None,
) -> Stage2Layout:
    """Sample in policy, active-count, interval, then first-index order.

    Passing a seeded ``random.Random`` gives a reproducible sequence. Fixed
    keyword values select any of K, s, b or the start policy without defining
    training probabilities in this architecture module.
    """
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random")
    candidates = valid_stage2_layouts(
        num_frames,
        clip_start=clip_start,
        active_count=active_count,
        interval=interval,
        first_index=first_index,
    )
    if not candidates:
        raise ValueError("No Stage 2 layout satisfies the requested constraints")

    policies = sorted({layout.clip_start for layout in candidates})
    policy = rng.choice(policies)
    candidates = tuple(layout for layout in candidates if layout.clip_start == policy)
    counts = sorted({layout.active_count for layout in candidates})
    count = rng.choice(counts)
    candidates = tuple(layout for layout in candidates if layout.active_count == count)
    intervals = sorted({layout.interval for layout in candidates})
    stride = rng.choice(intervals)
    candidates = tuple(layout for layout in candidates if layout.interval == stride)
    return rng.choice(candidates)
