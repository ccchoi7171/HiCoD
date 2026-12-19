"""Stage 1 sampling policies, shared by training and the CPU-only distribution check."""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from statistics import fmean

import torch
from torch import Tensor

from training.masking import sample_mask

MODES = ("independent", "same", "pure")


@lru_cache(maxsize=256)
def _stride_cdf(lower: int, upper: int) -> tuple[float, ...]:
    return tuple(accumulate(1 / d for d in range(lower, upper + 1)))


def sample_active(
    rng: random.Random,
    length: int,
    k: int,
    *,
    long: bool,
    minimum: int = 16,
    repeat: int = 0,
    repeats: int = 1,
) -> tuple[int, ...]:
    """Return original IDs in a contiguous valid prefix. Repeats are zero-based."""
    if type(k) is not int or type(length) is not int or not 2 <= k <= length:
        raise ValueError(f"Expected 2 <= active_count={k} <= valid length={length}")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("long_min_stride must be a positive integer")
    if type(repeats) is not int or type(repeat) is not int or not 0 <= repeat < repeats:
        raise ValueError(f"Invalid zero-based repeat {repeat} of {repeats}")
    upper = (length - 1) // (k - 1)
    if long:
        lower = minimum if minimum <= upper else 1
        cdf = _stride_cdf(lower, upper)
        u = (repeat + rng.random()) / repeats
        stride = lower + bisect_right(cdf, u * cdf[-1], hi=len(cdf) - 1)
    else:
        stride = rng.randint(1, upper)
    start = rng.randrange(length - (k - 1) * stride)
    return tuple(start + i * stride for i in range(k))


def sample_sigmas(rng: random.Random, k: int, probabilities: dict, *, mode: str | None = None) -> tuple[str, Tensor]:
    """Choose one mode per sample and reserve the exact upper endpoint for insertion."""
    if type(k) is not int or k < 2:
        raise ValueError("active_count must be an integer >= 2")
    if (
        probabilities.keys() != set(MODES)
        or min(probabilities.values()) < 0
        or not math.isclose(math.fsum(probabilities.values()), 1, rel_tol=1e-9)
    ):
        raise ValueError(f"Expected nonnegative noise probabilities for {MODES} summing to one")
    if mode is None:
        mode = rng.choices(MODES, weights=[probabilities[m] for m in MODES])[0]
    if mode not in MODES:
        raise ValueError(f"Unknown noise mode {mode!r}")
    # Every point on this open grid is exactly FP32. LTX scales it in FP32
    # before AdaLN, casting only the projected sin/cos features to BF16.
    levels = [rng.randrange(1, 1 << 24) / (1 << 24) for _ in range(1 if mode == "same" else k)]
    if mode == "same":
        levels *= k
    elif mode == "pure":
        levels[rng.randrange(k)] = 1.0
    return mode, torch.tensor(levels, dtype=torch.float32, device="cpu")


def sample_noise(shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """Give every [B,C,K,H,W] element an independent draw even in same-sigma mode."""
    return torch.randn(shape, device=generator.device, dtype=torch.float32, generator=generator)


def _record_mask(masks: dict, mask: dict) -> None:
    name = mask["mask_type"]
    row = masks.setdefault(name, {"count": 0, "min": 1.0, "max": 0.0, "max_error": 0.0})
    grid = mask["generation_mask"]
    actual = grid.count_nonzero().item() / grid.numel()
    if actual != mask["actual_generation_ratio"] or not 0.25 <= actual <= 0.75:
        raise ValueError(f"Invalid generated area for {name}: {actual}")
    row["count"] += 1
    row["min"] = min(row["min"], actual)
    row["max"] = max(row["max"], actual)
    row["max_error"] = max(row["max_error"], abs(actual - mask["target_generation_ratio"]))
    if mask["symmetric"] is None:
        return
    x, y, x2, y2 = mask["bbox_latent"]
    dx, dy = x - (grid.shape[1] - x2), y - (grid.shape[0] - y2)
    symmetric = max(abs(dx), abs(dy)) <= 1  # Same one-cell tolerance as training.masking.
    if symmetric != mask["symmetric"]:
        raise ValueError(f"Mask symmetry changed after grid alignment for {name}")
    row["symmetric"] = row.get("symmetric", 0) + symmetric
    row["exact_symmetric"] = row.get("exact_symmetric", 0) + (dx == dy == 0)
    if not symmetric:
        larger = row.setdefault("asymmetric_larger_margin", Counter())
        for delta, first, last in ((dx, "left", "right"), (dy, "top", "bottom")):
            if abs(delta) > 1:
                larger[first if delta > 0 else last] += 1


def simulate(cfg: dict, count: int) -> dict:
    """Alternate Short and Long probes. Cycle real length boundaries once per Long repeat group."""
    if type(count) is not int or count < 1:
        raise ValueError("Simulation requires a positive integer sample count")
    k, repeats, minimum = cfg["active_count"], cfg["long_repeats"], cfg["long_min_stride"]
    if type(repeats) is not int or repeats < 1:
        raise ValueError("long_repeats must be a positive integer")
    rng = random.Random(cfg["seed"])
    generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    modes: Counter[str] = Counter()
    pure_positions = [0] * k
    gaps: dict[str, list[float]] = {mode: [] for mode in MODES}
    temporal: dict[str, dict] = {}
    strides: set[int] = set()
    masks: dict[str, dict] = {}
    targets, actuals, same_noise = [], [], []
    for i in range(count):
        long = bool(i % 2)
        group, repeat = divmod(i // 2, repeats)
        length = (360, 189, 366)[group % 3] if long else 16
        ids = sample_active(rng, length, k, long=long, minimum=minimum, repeat=repeat, repeats=repeats)
        stride = ids[1] - ids[0]
        key = f"long_{length}" if long else "short_16"
        stats = temporal.setdefault(
            key,
            {"strides": Counter(), "fallbacks": 0, "last_hits": 0, "duplicate_strides": 0},
        )
        if ids[0] < 0 or ids[-1] >= length or stride < 1 or ids != tuple(ids[0] + j * stride for j in range(k)):
            raise ValueError(f"Invalid grid or padding in {key}: {ids}")
        stats["strides"][stride] += 1
        stats["fallbacks"] += long and (length - 1) // (k - 1) < minimum
        stats["last_hits"] += ids[-1] == length - 1
        if long:
            if repeat == 0:
                strides.clear()
            stats["duplicate_strides"] += stride in strides
            strides.add(stride)

        mask = sample_mask(rng, cfg["spatial_mask"])
        _record_mask(masks, mask)
        targets.append(mask["target_generation_ratio"])
        actuals.append(mask["actual_generation_ratio"])
        mode, sigmas = sample_sigmas(rng, k, cfg["noise_probabilities"])
        levels = sigmas.tolist()
        modes[mode] += 1
        gaps[mode].append(max(levels) - min(levels))
        if mode == "pure":
            pure_positions[levels.index(1.0)] += 1
        elif mode == "same":
            same_noise.append(sample_noise((1, 8, k, 1, 1), generator).view(8, k))

    correlation = None
    if same_noise:
        corr = torch.corrcoef(torch.cat(same_noise).T)
        correlation = corr.fill_diagonal_(0).abs().max().item()
    return {
        "seed": cfg["seed"],
        "samples": count,
        "active_count": k,
        "long_repeats": repeats,
        "long_min_stride": minimum,
        "temporal": temporal,
        "noise_probabilities": cfg["noise_probabilities"],
        "modes": modes,
        "pure_positions": pure_positions,
        "mean_sigma_gap": {m: fmean(g) for m, g in gaps.items() if g},
        "same_epsilon_max_abs_correlation": correlation,
        "masks": masks,
        "mask_probabilities": cfg["spatial_mask"]["probabilities"],
        "area": {
            "target_mean": fmean(targets),
            "actual_mean": fmean(actuals),
            "mean_absolute_error": fmean(abs(a - t) for a, t in zip(actuals, targets, strict=True)),
            "actual_percent_bins": Counter(int(a * 100) for a in actuals),
        },
    }
