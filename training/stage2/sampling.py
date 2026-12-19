"""Stage 2 temporal layouts for a long video with a single observation crop."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from hicod.schedule import TimelinePoint, initial_depth, timeline_point, window_ranges


@dataclass(frozen=True)
class Stage2Plan:
    """One real inference state, optionally cropped within one inference window."""

    ids: tuple[int, ...]
    global_ids: tuple[int, ...]
    sigmas: tuple[float, ...]
    birth: tuple[int, ...]
    depth: int
    step: int
    total: int
    entry: bool
    state: str
    window: tuple[int, int]
    sample_key: str = ""
    source: str = "long"

    def __post_init__(self) -> None:
        if not self.ids or len(self.ids) != len(self.sigmas) or len(self.ids) != len(self.birth):
            raise ValueError("Plan IDs, sigmas and births must be nonempty and aligned")
        if any(i not in self.global_ids for i in self.ids):
            raise ValueError("Selected IDs must be a subset of the global active set")
        if tuple(sorted(self.ids)) != self.ids or tuple(sorted(self.global_ids)) != self.global_ids:
            raise ValueError("Plan IDs must remain in chronological order")
        if not all(0 < sigma <= 1 and math.isfinite(sigma) for sigma in self.sigmas):
            raise ValueError("Plan sigmas must be finite and in (0, 1]")


def _state(point: TimelinePoint, late_steps: int) -> str:
    if point.depth:
        return f"depth_{point.depth}"
    if point.entry:
        return "depth_0_entry"
    if point.step >= point.end_step - late_steps:
        return "depth_0_late"
    return "depth_0_progress"


def plan_case(
    total: int,
    step: int,
    *,
    max_active: int = 16,
    window_size: int = 16,
    window_overlap: int = 4,
    insertion_interval: int = 8,
    denoising_steps: int = 30,
    late_steps: int = 8,
    k: int | str = "full",
    window_index: int = 0,
    partial_start: int = 0,
    sample_key: str = "",
    source: str = "long",
) -> Stage2Plan:
    """Build a forced, inspectable training plan from one inference step.

    ``window`` is the half-open range in the global active array. ``ids`` can
    be the full window or a chronological K-sized subrange within it.
    """
    if type(late_steps) is not int or not 1 <= late_steps < denoising_steps:
        raise ValueError("late_steps must be in [1, denoising_steps)")
    point = timeline_point(
        total,
        step,
        max_active=max_active,
        insertion_interval=insertion_interval,
        denoising_steps=denoising_steps,
    )
    windows = window_ranges(len(point.ids), window_size, window_overlap)
    if type(window_index) is not int or not 0 <= window_index < len(windows):
        raise ValueError(f"window_index must be in [0, {len(windows)})")
    window = windows[window_index]
    start, stop = window
    available = stop - start
    if k == "full":
        size = available
    elif type(k) is int and k > 0:
        size = k
    else:
        raise ValueError("k must be a positive integer or 'full'")
    if type(partial_start) is not int or not 0 <= partial_start <= available - size:
        raise ValueError(f"K={size} cannot start at {partial_start} inside a window of {available}")
    selected_start = start + partial_start
    selected_stop = selected_start + size
    ids = point.ids[selected_start:selected_stop]
    births = point.birth[selected_start:selected_stop]
    sigmas = point.sigmas[selected_start:selected_stop]
    return Stage2Plan(
        ids,
        point.ids,
        sigmas,
        births,
        point.depth,
        point.step,
        total,
        point.entry,
        _state(point, late_steps),
        window,
        sample_key,
        source,
    )


def _weights(name: str, values: dict, valid_keys: set[str] | None = None) -> dict[str, float]:
    if type(values) is not dict or not values:
        raise ValueError(f"{name} must be a nonempty mapping")
    result: dict[str, float] = {}
    for key, value in values.items():
        if type(key) is not str or type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} has an invalid weight for {key!r}")
        if valid_keys is not None and key not in valid_keys:
            raise ValueError(f"{name} has unknown key {key!r}")
        result[key] = float(value)
    if not any(result.values()):
        raise ValueError(f"{name} must contain a positive weight")
    if not math.isclose(math.fsum(result.values()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{name} weights must sum to one; impossible choices are renormalized at draw time")
    return result


@dataclass(frozen=True)
class SamplerConfig:
    """Strict Stage 2 sampler settings. Values remain experiment choices."""

    max_active: int
    window_size: int
    window_overlap: int
    insertion_interval: int
    denoising_steps: int
    late_steps: int
    draws_per_epoch: int
    source_weights: dict[str, float]
    state_weights: dict[str, float]
    k_weights: dict[str, float]
    entry_probability: float

    @classmethod
    def from_dict(cls, values: dict) -> SamplerConfig:
        expected = {
            "max_active",
            "window_size",
            "window_overlap",
            "insertion_interval",
            "denoising_steps",
            "late_steps",
            "draws_per_epoch",
            "source_weights",
            "state_weights",
            "k_weights",
            "entry_probability",
        }
        if type(values) is not dict or values.keys() != expected:
            missing = sorted(expected - set(values)) if isinstance(values, dict) else sorted(expected)
            extra = sorted(set(values) - expected) if isinstance(values, dict) else []
            raise ValueError(f"Stage 2 sampling keys mismatch; missing={missing}, extra={extra}")
        integers = (
            "max_active",
            "window_size",
            "window_overlap",
            "insertion_interval",
            "denoising_steps",
            "late_steps",
            "draws_per_epoch",
        )
        if any(type(values[key]) is not int for key in integers):
            raise ValueError("Stage 2 schedule and budget values must be integers")
        source = _weights("source_weights", values["source_weights"], {"short", "long"})
        states = _weights("state_weights", values["state_weights"])
        for state in states:
            if state not in {"depth_0_entry", "depth_0_progress", "depth_0_late"} and not (
                state.startswith("depth_") and state[6:].isdigit() and int(state[6:]) > 0
            ):
                raise ValueError(f"Unknown state weight {state!r}")
        k_weights = _weights("k_weights", values["k_weights"])
        if any(key != "full" and (not key.isdigit() or int(key) < 1) for key in k_weights):
            raise ValueError("k_weights keys must be positive integer strings or 'full'")
        probability = values["entry_probability"]
        if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("entry_probability must be in [0, 1]")
        config = cls(
            **{key: values[key] for key in integers},
            source_weights=source,
            state_weights=states,
            k_weights=k_weights,
            entry_probability=float(probability),
        )
        if config.max_active < 1 or config.window_size != config.max_active:
            raise ValueError("window_size must equal positive max_active")
        window_ranges(1, config.window_size, config.window_overlap)
        if config.insertion_interval < 1 or config.denoising_steps < 2:
            raise ValueError("insertion_interval and denoising_steps must be positive")
        if not 1 <= config.late_steps < config.denoising_steps:
            raise ValueError("late_steps must be in [1, denoising_steps)")
        if config.draws_per_epoch < 1:
            raise ValueError("draws_per_epoch must be positive")
        return config


def _choice(rng: random.Random, weights: dict[str, float], allowed: Iterable[str]) -> str:
    choices = tuple(key for key in weights if key in set(allowed) and weights[key] > 0)
    if not choices:
        raise ValueError("No positive requested weight has an eligible candidate")
    return rng.choices(choices, weights=[weights[key] for key in choices], k=1)[0]


@lru_cache(maxsize=512)
def _eligible_steps_cached(
    total: int,
    source: str,
    max_active: int,
    insertion_interval: int,
    denoising_steps: int,
    late_steps: int,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    first = initial_depth(total, max_active)
    end = first * insertion_interval + denoising_steps
    result: dict[str, list[int]] = {}
    for step in range(end):
        point = timeline_point(
            total,
            step,
            max_active=max_active,
            insertion_interval=insertion_interval,
            denoising_steps=denoising_steps,
        )
        state = _state(point, late_steps)
        # Short samples are deliberately allocated only to the depth-zero tail.
        if source == "short" and (first != 0 or state != "depth_0_late"):
            continue
        result.setdefault(state, []).append(step)
    return tuple((state, tuple(steps)) for state, steps in result.items())


def _eligible_steps(total: int, source: str, cfg: SamplerConfig) -> dict[str, tuple[int, ...]]:
    return dict(
        _eligible_steps_cached(
            total,
            source,
            cfg.max_active,
            cfg.insertion_interval,
            cfg.denoising_steps,
            cfg.late_steps,
        )
    )


def _count(stats: dict | None, group: str, key: str | int, amount: int = 1) -> None:
    if stats is None:
        return
    values = stats.setdefault(group, {})
    values[key] = values.get(key, 0) + amount


@lru_cache(maxsize=512)
def _feasible_k_cached(
    total: int,
    step: int,
    max_active: int,
    window_size: int,
    window_overlap: int,
    insertion_interval: int,
    denoising_steps: int,
    positive_k: tuple[str, ...],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    point = timeline_point(
        total,
        step,
        max_active=max_active,
        insertion_interval=insertion_interval,
        denoising_steps=denoising_steps,
    )
    windows = window_ranges(len(point.ids), window_size, window_overlap)
    feasible: list[tuple[str, tuple[int, ...]]] = []
    for name in positive_k:
        indices = tuple(
            index for index, (start, stop) in enumerate(windows) if name == "full" or int(name) <= stop - start
        )
        if indices:
            feasible.append((name, indices))
    return tuple(feasible)


@dataclass(frozen=True)
class _EligibleSample:
    key: str
    total: int
    source: str
    steps: tuple[int, ...]
    feasible_k: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class PreparedSampler:
    """Population index built once per epoch, before any draw is selected."""

    cfg: SamplerConfig
    by_source_state: dict[tuple[str, str], tuple[_EligibleSample, ...]]
    sources: tuple[str, ...]
    states_by_source: dict[str, tuple[str, ...]]
    diagnostics: dict[str, object]


def prepare_sampler(samples: Sequence[tuple[str, int, str]], cfg: SamplerConfig) -> PreparedSampler:
    """Index eligible originals per source/state in O(number of originals)."""
    if not samples:
        raise ValueError("Expected nonempty Stage 2 samples")
    positive_k = tuple(name for name, weight in cfg.k_weights.items() if weight > 0)
    indexed: dict[tuple[str, str], list[_EligibleSample]] = {}
    seen: set[str] = set()
    excluded_pairs: Counter[str] = Counter()
    excluded_k: Counter[str] = Counter()
    for descriptor in samples:
        if len(descriptor) != 3:
            raise ValueError(f"Invalid Stage 2 sample descriptor {descriptor!r}")
        key, total, source = descriptor
        if type(key) is not str or not key or type(total) is not int or total < 1 or source not in ("short", "long"):
            raise ValueError(f"Invalid Stage 2 sample descriptor {descriptor!r}")
        if key in seen:
            raise ValueError(f"Duplicate Stage 2 sample key {key!r}")
        seen.add(key)
        steps_by_state = _eligible_steps(total, source, cfg)
        for state, steps in steps_by_state.items():
            if not steps or cfg.state_weights.get(state, 0) <= 0 or cfg.source_weights.get(source, 0) <= 0:
                continue
            feasible = _feasible_k_cached(
                total,
                steps[0],
                cfg.max_active,
                cfg.window_size,
                cfg.window_overlap,
                cfg.insertion_interval,
                cfg.denoising_steps,
                positive_k,
            )
            if not feasible:
                excluded_pairs[f"{source}/{state}"] += 1
                continue
            names = {name for name, _ in feasible}
            for name in positive_k:
                if name not in names:
                    excluded_k[name] += 1
            indexed.setdefault((source, state), []).append(_EligibleSample(key, total, source, steps, feasible))
    frozen = {pair: tuple(rows) for pair, rows in indexed.items()}
    sources = tuple(source for source in cfg.source_weights if any(pair[0] == source for pair in frozen))
    states_by_source = {
        source: tuple(state for state in cfg.state_weights if (source, state) in frozen) for source in sources
    }
    if not sources:
        raise ValueError("No original has a source/state/K combination with positive weight")
    impossible_sources = tuple(
        source for source, weight in cfg.source_weights.items() if weight > 0 and source not in sources
    )
    impossible_states = {
        source: tuple(
            state for state, weight in cfg.state_weights.items() if weight > 0 and (source, state) not in frozen
        )
        for source in cfg.source_weights
    }
    diagnostics: dict[str, object] = {
        "originals": len(samples),
        "eligible_pairs": sum(len(rows) for rows in frozen.values()),
        "excluded_pairs": dict(excluded_pairs),
        "excluded_k_pairs": dict(excluded_k),
        "impossible_sources": impossible_sources,
        "impossible_states": impossible_states,
    }
    return PreparedSampler(cfg, frozen, sources, states_by_source, diagnostics)


def sample_plan(
    samples: Sequence[tuple[str, int, str]] | PreparedSampler,
    rng: random.Random,
    cfg: SamplerConfig,
    *,
    stats: dict | None = None,
) -> Stage2Plan:
    """Choose source, state, original, step, feasible K, window and subrange in that order."""
    if not isinstance(rng, random.Random):
        raise TypeError("Expected a seeded random.Random")
    prepared = samples if isinstance(samples, PreparedSampler) else prepare_sampler(samples, cfg)
    if prepared.cfg != cfg:
        raise ValueError("Prepared sampler and requested configuration differ")
    if stats is not None:
        stats.setdefault("index", prepared.diagnostics)
    source = _choice(rng, cfg.source_weights, prepared.sources)
    state = _choice(rng, cfg.state_weights, prepared.states_by_source[source])
    row = rng.choice(prepared.by_source_state[(source, state)])
    key, total, candidates = row.key, row.total, row.steps
    if state.startswith("depth_") and state not in {"depth_0_entry", "depth_0_progress", "depth_0_late"}:
        entry = candidates[0]
        progress = candidates[1:]
        if progress and rng.random() >= cfg.entry_probability:
            step = rng.choice(progress)
        else:
            step = entry
    else:
        step = rng.choice(candidates)
    feasible = dict(row.feasible_k)
    for requested, weight in cfg.k_weights.items():
        if weight > 0 and requested not in feasible:
            _count(stats, "excluded_k", requested)
    k_name = _choice(rng, cfg.k_weights, feasible)
    window_index = rng.choice(feasible[k_name])
    point = timeline_point(
        total,
        step,
        max_active=cfg.max_active,
        insertion_interval=cfg.insertion_interval,
        denoising_steps=cfg.denoising_steps,
    )
    windows = window_ranges(len(point.ids), cfg.window_size, cfg.window_overlap)
    start, stop = windows[window_index]
    size = stop - start if k_name == "full" else int(k_name)
    partial_start = rng.randrange(stop - start - size + 1)
    plan = plan_case(
        total,
        step,
        max_active=cfg.max_active,
        window_size=cfg.window_size,
        window_overlap=cfg.window_overlap,
        insertion_interval=cfg.insertion_interval,
        denoising_steps=cfg.denoising_steps,
        late_steps=cfg.late_steps,
        k=size,
        window_index=window_index,
        partial_start=partial_start,
        sample_key=key,
        source=source,
    )
    _count(stats, "sources", plan.source)
    _count(stats, "states", plan.state)
    _count(stats, "k_policy", k_name)
    _count(stats, "k", len(plan.ids))
    _count(stats, "window_policy", "full" if k_name == "full" else "partial")
    _count(stats, "depths", plan.depth)
    _count(stats, "entries", plan.depth, int(plan.entry))
    _count(stats, "samples", plan.sample_key)
    return plan


def epoch_plans(
    samples: Sequence[tuple[str, int, str]],
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    stats: dict | None = None,
) -> tuple[Stage2Plan, ...]:
    if type(seed) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("seed and epoch must be nonnegative integers")
    rng = random.Random((seed << 32) ^ epoch)
    prepared = prepare_sampler(samples, cfg)
    plans = tuple(sample_plan(prepared, rng, cfg, stats=stats) for _ in range(cfg.draws_per_epoch))
    if stats is not None:
        stats.update(seed=seed, epoch=epoch, requested_draws=cfg.draws_per_epoch, realized_draws=len(plans))
    return plans


def simulate(
    cfg: SamplerConfig,
    count: int,
    *,
    seed: int,
    lengths: Sequence[int] = (16, 17, 188, 225, 256, 257, 350, 361, 367, 481),
) -> dict:
    """CPU-only distribution and invariant check over real and boundary lengths."""
    if type(count) is not int or count < 1:
        raise ValueError("Simulation count must be positive")
    samples = tuple(
        (f"{'short' if total == 16 else 'long'}-{total}", total, "short" if total == 16 else "long")
        for total in lengths
    )
    rng = random.Random(seed)
    states: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    ks: Counter[int] = Counter()
    depths: Counter[int] = Counter()
    entries: Counter[int] = Counter()
    lengths_seen: Counter[int] = Counter()
    windows: Counter[str] = Counter()
    sampling_stats: dict = {}
    prepared = prepare_sampler(samples, cfg)
    max_sigma_error = 0.0
    spans: Counter[int] = Counter()
    gaps: Counter[int] = Counter()
    sigma_modes: Counter[str] = Counter()
    sigma_min_deciles: Counter[int] = Counter()
    sigma_values: Counter[str] = Counter()
    first_ids: Counter[int] = Counter()
    birth_depths: Counter[int] = Counter()
    new_counts: Counter[int] = Counter()
    tail: Counter[str] = Counter()
    for _ in range(count):
        plan = sample_plan(prepared, rng, cfg, stats=sampling_stats)
        states[plan.state] += 1
        sources[plan.source] += 1
        ks[len(plan.ids)] += 1
        depths[plan.depth] += 1
        entries[plan.depth] += plan.entry
        lengths_seen[plan.total] += 1
        windows["full" if len(plan.ids) == plan.window[1] - plan.window[0] else "partial"] += 1
        spans[plan.ids[-1] - plan.ids[0]] += 1
        if len(plan.ids) > 1:
            unique_gaps = {right - left for left, right in zip(plan.ids[:-1], plan.ids[1:], strict=True)}
            if len(unique_gaps) != 1:
                raise RuntimeError("A selected Stage 2 range is not uniformly spaced")
            gaps[unique_gaps.pop()] += 1
        sigma_modes["same" if len(set(plan.sigmas)) == 1 else "mixed"] += 1
        sigma_min_deciles[min(9, int(min(plan.sigmas) * 10))] += 1
        sigma_values.update(f"{sigma:.8f}" for sigma in plan.sigmas)
        first_ids[plan.ids[0]] += 1
        birth_depths.update(plan.birth)
        new_counts[sum(birth == plan.depth for birth in plan.birth) if plan.entry else 0] += 1
        tail["window_tail" if plan.window[1] == len(plan.global_ids) else "window_interior"] += 1
        tail["selected_tail" if plan.ids[-1] == plan.global_ids[-1] else "selected_interior"] += 1
        end = initial_depth(plan.total, cfg.max_active) * cfg.insertion_interval + cfg.denoising_steps
        for sigma, birth in zip(plan.sigmas, plan.birth, strict=True):
            expected = (end - plan.step) / (birth * cfg.insertion_interval + cfg.denoising_steps)
            max_sigma_error = max(max_sigma_error, abs(sigma - expected))
    return {
        "seed": seed,
        "samples": count,
        "states": dict(states),
        "sources": dict(sources),
        "k": dict(ks),
        "depths": dict(depths),
        "entries": dict(entries),
        "lengths": dict(lengths_seen),
        "windows": dict(windows),
        "spans": dict(spans),
        "gaps": dict(gaps),
        "sigma_modes": dict(sigma_modes),
        "sigma_min_deciles": dict(sigma_min_deciles),
        "sigma_values": dict(sigma_values),
        "first_ids": dict(first_ids),
        "birth_depths": dict(birth_depths),
        "new_counts": dict(new_counts),
        "tail": dict(tail),
        "sampler": sampling_stats,
        "max_sigma_error": max_sigma_error,
    }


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
    """Legacy prefix sampler for CachedDataset callers. Use sample_plan for Stage 2.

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
