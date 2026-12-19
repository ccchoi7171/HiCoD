"""Validate the Stage 2 experiment before touching data or model weights."""

from __future__ import annotations

import math
import random

import yaml

from inference.hierarchical import JointConfig
from models.ltx import project_path
from training.masking import sample_mask
from training.stage2.sampling import SamplerConfig


def _keys(value: dict, names: str, section: str) -> None:
    expected = set(names.split())
    if not isinstance(value, dict) or set(value) != expected:
        keys = set(value) if isinstance(value, dict) else set()
        raise ValueError(f"Invalid {section} settings, missing {expected - keys}, unexpected {keys - expected}")


def _number(x, low: float, high: float = math.inf) -> bool:
    return type(x) in (float, int) and math.isfinite(x) and low <= x <= high


def checked_config(raw: dict) -> dict:
    """Resolve inference settings once. Never let a training K change the global timeline."""
    from hicod.utility import validate_utility

    _keys(
        raw,
        """stage base_config inference_config device precision seed stage1_adapter resume output_dir
          data caption_dropout memory spatial_mask sampling utility cpu_prefetch
          gradient_checkpointing gradient_accumulation_steps epochs learning_rate utility_learning_rate
          weight_decay max_grad_norm save_every log_every validations_per_epoch validation_limit validation""",
        "Stage 2",
    )
    cfg = dict(raw)
    if cfg["stage"] != "stage2" or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("Expected stage2 with fp32 or bf16")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("Expected a nonnegative 63-bit seed")
    for name in ("base_config", "inference_config", "output_dir", "stage1_adapter", "resume"):
        if name in ("stage1_adapter", "resume") and cfg[name] is None:
            continue
        if not isinstance(cfg[name], str) or not cfg[name]:
            raise ValueError(f"Expected a relative path for {name}")
        project_path(cfg[name])
    for name in ("epochs", "gradient_accumulation_steps", "save_every", "log_every", "validations_per_epoch"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected a positive integer for {name}")
    for name in ("cpu_prefetch", "gradient_checkpointing"):
        if type(cfg[name]) is not bool:
            raise ValueError(f"Expected true/false for {name}")
    for name in ("learning_rate", "utility_learning_rate", "max_grad_norm", "weight_decay"):
        if not _number(cfg[name], 0) or (name != "weight_decay" and cfg[name] == 0):
            raise ValueError(f"Invalid {name}")
    if cfg["memory"] not in ("sparse", "full") or not _number(cfg["caption_dropout"], 0, 1):
        raise ValueError("Use sparse/full memory and caption_dropout in [0,1]")
    data = cfg["data"]
    _keys(
        data,
        """videos captions latents conditions expected manifest staging_root groups validation_fraction
           validation_ids test_ids""",
        "data",
    )
    if data["expected"] is not None:
        _keys(data["expected"], "121f longvideos", "data.expected")
        if any(type(n) is not int or n < 0 for n in data["expected"].values()):
            raise ValueError("Expected nonnegative integer dataset sizes")
    for key in (
        "videos",
        "captions",
        "latents",
        "conditions",
        "staging_root",
        "manifest",
        "groups",
        "validation_ids",
        "test_ids",
    ):
        if data[key] is not None:
            project_path(data[key])
    mask = cfg["spatial_mask"]
    _keys(
        mask,
        "canvas_size probabilities generation_ratio all_directions symmetry_probability asymmetric_split",
        "spatial_mask",
    )
    _keys(mask["all_directions"], "generation_ratio min_margin_px", "all_directions")
    _keys(mask["symmetry_probability"], "opposite all", "symmetry_probability")
    if mask["canvas_size"] != 768 or not all(_number(p, 0, 1) for p in mask["symmetry_probability"].values()):
        raise ValueError("Expected 768px and valid mask probabilities")
    for bounds in (mask["generation_ratio"], mask["all_directions"]["generation_ratio"]):
        if len(bounds) != 2 or not 0.25 <= bounds[0] <= bounds[1] <= 0.75:
            raise ValueError("Generated areas must lie in [0.25,0.75]")
    sample_mask(random.Random(0), mask)
    timeline = yaml.safe_load(project_path(cfg["inference_config"]).read_text())["hierarchical"]
    schedule = JointConfig(**timeline)
    _keys(
        cfg["sampling"],
        "late_steps draws_per_epoch source_weights state_weights k_weights entry_probability",
        "sampling",
    )
    cfg["hierarchical"] = timeline
    cfg["sampling"] = dict(
        cfg["sampling"],
        max_active=schedule.max_active_frames,
        window_size=schedule.window_size,
        window_overlap=schedule.window_overlap,
        insertion_interval=schedule.insertion_interval,
        denoising_steps=schedule.denoising_steps,
    )
    sampler = SamplerConfig.from_dict(cfg["sampling"])
    val = cfg["validation"]
    _keys(val, "k long_states contrast delta probes", "validation")
    allowed = {"first", "entry", "progress", "zero_entry", "late"}
    states = val["long_states"]
    if (
        type(cfg["validation_limit"]) is not int
        or cfg["validation_limit"] < 0
        or not isinstance(states, list)
        or not states
        or len(set(states)) != len(states)
        or set(states) - allowed
        or val["contrast"]
        not in ("zero", "shuffle", "summary", "full", "gradient", "perturb", "new_observed", "new_generated")
        or not _number(val["delta"], 0)
        or val["delta"] == 0
        or type(val["probes"]) is not int
        or val["probes"] < 1
        or (val["k"] != "full" and (type(val["k"]) is not int or not 1 <= val["k"] <= sampler.window_size))
    ):
        raise ValueError("Invalid validation limit, K, long states or contrast")
    validate_utility(cfg["utility"])
    return cfg
