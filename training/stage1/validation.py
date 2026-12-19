"""Fixed, paired validation for sparse joint denoising. No optimizer or training draws."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from itertools import pairwise
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.denoising import step_active
from hicod.dit import predict_joint, prepare_joint_input
from models.ltx import LTXVideo, project_path
from training.objective import joint_loss
from training.observation import STRIDE
from training.stage1.active import Example, prepare, read_draw
from training.stage1.index import Sample
from training.stage1.sampling import MODES


def validation_spec(cfg: dict, samples: list[Sample]) -> dict:
    """Persist the exact held-out keys, quartet snapshots and comparable draw policy."""
    keys = (
        "seed",
        "precision",
        "active_count",
        "long_min_stride",
        "noise_probabilities",
        "spatial_mask",
        "prompt_sigma",
    )
    policy = {key: cfg[key] for key in keys}
    policy["device"] = torch.device(cfg["device"]).type
    policy["version"] = 1
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode())
    digest.update(project_path(cfg["base_config"]).read_bytes())
    members = {}
    for sample in samples:
        data = (sample.group, sample.source, sample.frames, sample.snapshot())
        members[f"{sample.subset}/{sample.id}"] = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return {"policy": digest.hexdigest(), "members": members}


def check_validation(cfg: dict, samples: list[Sample], *, selected: bool) -> dict:
    """Check a portable adapter without loading its potentially large optimizer state."""
    current = validation_spec(cfg, samples)
    identifier = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    saved = None
    if cfg["resume"]:
        with safe_open(project_path(cfg["resume"]), framework="pt") as f:
            saved = (f.metadata() or {}).get("hicod_validation")
    if saved:
        original = json.loads(saved)
        subset = selected or cfg["validation_limit"] > 0
        if (
            original["policy"] != current["policy"]
            or not current["members"].items() <= original["members"].items()
            or (not subset and original["members"] != current["members"])
        ):
            raise ValueError("Validation settings or held-out files differ from this Stage 1 checkpoint")
    return {"validation_signature": identifier, "checkpoint_bound": bool(saved)}


def _rollout(model: LTXVideo, example: Example, prompt: float, steps: int) -> dict:
    """Small conditional joint Euler probe. No insertion, guidance or memory."""
    state = example.noise
    schedule = model.sigmas(steps, state)
    k = len(example.ids)
    for current, following in pairwise(schedule):
        window = prepare_joint_input(model, example.bank, state, example.ids, current.expand(k), active_only=True)
        velocity = predict_joint(model, window, *example.text, prompt_sigma=prompt)
        state = step_active(model, window, velocity, following.expand(k))
    generated = window.generation_mask.reshape(k, -1)
    # Compare endpoint changes per original second. Do not decode disjoint
    # latent cells as if they represented a continuous RGB sequence.
    seconds = example.info["stride"] * STRIDE / example.bank.fps
    error = model.patchify(state - example.gt[None]).reshape(k, generated.shape[1], -1)
    return {
        "elapsed_per_pair_s": seconds,
        "generated_latent_mse": error[generated].square().mean().item(),
        "temporal_derivative_mse": (error.diff(dim=0)[generated[1:]] / seconds).square().mean().item(),
    }


def _groups(info: dict) -> dict:
    stride, gap = info["stride"], info["sigma_gap"]
    width = "1-15" if stride < 16 else "16-63" if stride < 64 else "64-127" if stride < 128 else "128+"
    gap_bin = (
        "0"
        if gap == 0
        else "(0,.25]"
        if gap <= 0.25
        else "(.25,.5]"
        if gap <= 0.5
        else "(.5,.75]"
        if gap <= 0.75
        else "(.75,1)"
    )
    return {
        "subset": info["subset"],
        "source": info["source"],
        "stride": width,
        "subset_stride": f"{info['subset']}/{width}",
        "mode": info["mode"],
        "sigma_gap": gap_bin,
        "mask": info["mask_type"],
        "population": "long_short_control" if info["short_control"] else info["subset"],
    }


@torch.no_grad()
def evaluate(
    model: LTXVideo, samples: list[Sample], cfg: dict, *, diagnose: bool = False, inference_steps: int = 0
) -> dict:
    """Compare all three modes using the same mask, selected frames, caption and epsilon."""
    if not samples or any(s.split != "validation" for s in samples):
        raise ValueError("Validation requires a nonempty held-out split")
    was_training = model.training
    model.eval()
    primary: list[float] = []
    bins: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    probes = []
    devices = [model.device] if model.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.manual_seed(cfg["seed"])
            for sample in samples:
                for control in [False, True] if sample.subset == "longvideos" else [False]:
                    example = prepare(
                        model, read_draw(sample, cfg, epoch=-1, repeat=0, short_stride=control), empty_prompt=None
                    )
                    weighted = 0.0
                    prompt = cfg["prompt_sigma"]
                    for mode in MODES:
                        window, target = example.pair(model, cfg, mode)
                        args = (model, window, *example.text)
                        pred = predict_joint(*args, prompt_sigma=prompt)
                        loss = joint_loss(window, pred, target).item()
                        values = {"loss": loss}
                        weighted += loss * cfg["noise_probabilities"][mode]
                        if diagnose:
                            isolated = predict_joint(*args, prompt_sigma=prompt, isolate_actives=True)
                            blocked = joint_loss(window, isolated, target).item()
                            change = joint_loss(window, isolated, pred).item()
                            values.update(
                                isolated_loss=blocked, prediction_change_mse=change, error_reduction=blocked - loss
                            )
                        if not all(map(math.isfinite, values.values())):
                            raise FloatingPointError(f"Non-finite validation metrics for {sample.id}/{mode}")
                        for axis, group in _groups(example.info).items():
                            bins[axis][group].append(values)
                    if not control:
                        primary.append(weighted)
                    if inference_steps:
                        metrics = _rollout(model, example, prompt, inference_steps)
                        if not all(map(math.isfinite, metrics.values())):
                            raise FloatingPointError(f"Non-finite inference metrics for {sample.id}")
                        probes.append(
                            dict(subset=sample.subset, id=sample.id, ids=example.ids, control=control, **metrics)
                        )
    finally:
        model.train(was_training)

    def summarize(rows: list[dict]) -> dict:
        return {"count": len(rows), **{key: fmean(row[key] for row in rows) for key in rows[0]}}

    return {
        "loss": fmean(primary),
        "originals": len(primary),
        "groups": {axis: {name: summarize(rows) for name, rows in groups.items()} for axis, groups in bins.items()},
        "inference_steps": inference_steps,
        "inference": probes,
    }
