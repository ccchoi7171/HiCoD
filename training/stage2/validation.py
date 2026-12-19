"""One supervised prediction per draw, and reproducible held-out checks without training side effects."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
from hicod.schedule import initial_depth
from models.ltx import project_path
from training.objective import joint_loss
from training.observation import STRIDE
from training.stage1.active import _frame_count, timestamp
from training.stage1.index import Sample
from training.stage2.active import Example, prepare, read_draw
from training.stage2.matching import MatchLabels, build_matches
from training.stage2.objective import stage2_loss
from training.stage2.sampling import Stage2Plan, plan_case


def descriptor(sample: Sample) -> tuple[str, int, str]:
    sample.assert_unchanged()
    return (
        f"{sample.subset}/{sample.id}",
        1 + (_frame_count(sample) - 1) // STRIDE,
        ("short" if sample.subset == "121f" else "long"),
    )


def cases_for(sample: Sample, cfg: dict, cases: list[str] | None = None, *, validation=False) -> list[Stage2Plan]:
    """Explicit probes always name a real step. The validation set is independent of training draws."""
    key, total, source = descriptor(sample)
    settings = cfg["sampling"]
    keys = ("max_active", "window_size", "window_overlap", "insertion_interval", "denoising_steps", "late_steps")
    args = {k: settings[k] for k in keys}
    first = initial_depth(total, args["max_active"])
    interval = args["insertion_interval"]
    zero = first * interval
    end = zero + args["denoising_steps"]
    entry = interval if first > 1 else 0
    if cases is None:
        k = cfg["validation"]["k"]
        steps = {"first": 0, "entry": entry, "progress": entry + 1, "zero_entry": zero, "late": end - 1}
        names = cfg["validation"]["long_states"] if validation else ["entry"]
        if source == "short":
            names = ["late"]
        cases = [f"{step}:{k}" for step in dict.fromkeys(steps[name] for name in names)]
    result = []
    for spec in cases:
        parts = spec.split(":")
        if len(parts) not in (2, 4):
            raise ValueError("Expected STEP:K or STEP:K:WINDOW_INDEX:OFFSET")
        step = int(parts[0])
        size = "full" if parts[1] == "full" else int(parts[1])
        window, offset = map(int, parts[2:]) if len(parts) == 4 else (0, 0)
        plan = plan_case(
            total, step, k=size, window_index=window, partial_start=offset, sample_key=key, source=source, **args
        )
        if source == "short" and (first or plan.state != "depth_0_late"):
            raise ValueError("Short examples are restricted to the final Depth 0 steps")
        result.append(plan)
    return result


def validation_spec(cfg: dict, held_out: list[Sample]) -> dict:
    """Bind the validation policy and each original to the portable inference adapter."""
    fields = ("seed", "precision", "spatial_mask", "hierarchical", "memory", "matching", "loss")
    policy = {key: cfg[key] for key in fields}
    policy.update(
        version=1,
        k=cfg["validation"]["k"],
        long_states=cfg["validation"]["long_states"],
        late_steps=cfg["sampling"]["late_steps"],
    )

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    spec = {
        "policy": digest(policy),
        "members": {f"{s.subset}/{s.id}": digest((s.group, s.source, s.frames, s.snapshot())) for s in held_out},
    }
    if cfg["resume"]:
        with safe_open(project_path(cfg["resume"]), framework="pt") as stream:
            saved = json.loads((stream.metadata() or {}).get("hicod_validation", "{}"))
        if spec["policy"] != saved.get("policy") or not spec["members"].items() <= saved.get("members", {}).items():
            raise ValueError("Different validation settings, split or source files from this Stage 2 adapter")
    return spec


def _metrics(example: Example, velocity: torch.Tensor) -> dict:
    mask = example.window.generation_mask[:, : velocity.size(1)]
    error = (velocity.detach().float() - example.target.float()).square().mean(-1)
    plan = example.plan
    k = len(plan.ids)
    per_frame = ((error * mask).reshape(k, -1).sum(1) / mask.reshape(k, -1).sum(1)).tolist()
    new = [b == plan.depth for b in plan.birth]
    stats: dict = {"frame_fm": per_frame, "active_tokens": velocity.size(1), "span": plan.ids[-1] - plan.ids[0]}
    for name, wanted in (("new", True), ("existing", False)):
        values = [e for e, born in zip(per_frame, new, strict=True) if born == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = fmean(values) if values else None
    return stats


@torch.no_grad()
def _examples(labels, aux):
    """One reproducible candidate per relation, with the pre-correction hard negative held fixed."""
    result = {}
    for relation, name in enumerate(("am", "aa")):
        valid = (labels.relation == relation) & (labels.confidence > 0)
        valid &= aux.valid[0, :, 0] & aux.valid[0, :, 1:].any(-1)
        if not valid.any():
            continue
        preferred = valid & (labels.directions == 0)
        row = int(torch.where(preferred if preferred.any() else valid)[0][0])
        before = aux.before[0, row]
        after = aux.after[0, row]
        index = int(before[1:].masked_fill(~aux.valid[0, row, 1:], -torch.inf).argmax()) + 1
        result[name] = {
            "block": int(aux.block_indices[0]),
            "query_positive_negative": labels.pairs[row, [0, 1, index + 1]].tolist(),
            "margin_before": float(before[0] - before[index]),
            "margin_after": float(after[0] - after[index]),
            "confidence": float(labels.confidence[row]),
        }
    return result


def predict_loss(model, example: Example, cfg: dict, *, profile: bool):
    """Return the single combined scalar, prediction and detached counters for the current draw."""
    window = example.window
    info = example.info
    use_correction = bool(cfg["correction"]["enabled"] and window.memory and window.memory.token_count)
    start = timestamp(model.device, profile)
    supervised = cfg["loss"]["lambda_am"] or cfg["loss"]["lambda_aa"]
    labels = (
        build_matches(example, cfg)
        if use_correction and (supervised or not model.training)
        else MatchLabels.empty(cfg["matching"]["negatives"], reason="no_supervision")
    )
    info["matches"] = labels.stats
    labels = labels.to(model.device)
    matched = timestamp(model.device, profile)
    result = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        score_pairs=labels.pairs if use_correction else None,
        score_relations=labels.relation if use_correction else None,
        return_aux=use_correction,
        profile=profile,
    )
    velocity, aux = result if isinstance(result, tuple) else (result, None)
    if use_correction and aux is None:
        raise RuntimeError("Missing Stage 2 correction scores")
    predicted = timestamp(model.device, profile)
    fm = joint_loss(window, velocity, example.target)
    losses = stage2_loss(fm, aux, labels, cfg["loss"])
    total, info["losses"] = losses.total, losses.stats
    if profile and aux is not None:
        info["correction"] = {
            "examples": _examples(labels, aux),
            "timings": aux.timings,
            "blocks": aux.block_indices.tolist(),
            "valid_queries": aux.valid_queries.tolist(),
            "gate_mean": aux.gate_mean.detach().tolist(),
            "gate_histogram": aux.gate_histogram.tolist() if aux.gate_histogram is not None else [],
            "gate_min": aux.gate_min.detach().tolist(),
            "gate_max": aux.gate_max.detach().tolist(),
            "lookup_elements": aux.lookup_elements.tolist(),
            "relative_norm": (aux.correction_norm / aux.hidden_norm.clamp_min(1e-12)).detach().tolist(),
        }
    if profile:
        info.update(matcher_s=matched - start, forward_s=predicted - matched, **_metrics(example, velocity))
    return total, velocity


def peak(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"allocated_gib": 0, "reserved_gib": 0}
    return {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def _contrast(model, example, velocity, sample, cfg):
    """One optional no-grad intervention. Keep original positions, sigmas, mask, text and epsilon."""
    mode = cfg["validation"]["contrast"]
    window = example.window
    if not window.memory or not window.memory.token_count:
        return {"skipped": "no_memory"}
    if mode == "shuffle":
        tokens = window.tokens.clone()
        tokens[:, window.active_count :] = tokens[:, window.active_count :].flip(1)
        window = replace(window, tokens=tokens)
    elif mode == "full":
        if cfg["memory"] != "sparse":
            return {"skipped": "already_full"}
        full = dict(cfg, memory="full")
        draw = read_draw(sample, full, example.plan, 0, validation=True)
        reference = prepare(model, draw, full, None, profile=True)
        window = reference.window
        # VAE chunk boundaries can round BF16 values differently. Keep the original Active
        # tokens and the shared memory cells bitwise fixed for this counterfactual.
        source = example.window
        tokens = window.tokens.clone()
        tokens[:, : window.active_count] = source.tokens[:, : source.active_count]
        for frame_id, (start, stop) in source.memory.frame_token_ranges.items():
            a, b = window.memory.frame_token_ranges[frame_id]
            tokens[:, window.active_count + a : window.active_count + b] = source.tokens[
                :, source.active_count + start : source.active_count + stop
            ]
        window = replace(window, tokens=tokens)
    start = timestamp(model.device, True)
    alt = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        disable_correction=mode == "zero",
    )
    elapsed = timestamp(model.device, True) - start
    control = joint_loss(window, alt, example.target).item()
    return {
        "mode": mode,
        "control_fm": control,
        "control_minus_normal_fm": control - example.info["losses"]["fm"],
        "velocity_delta_mse": joint_loss(window, alt, velocity).item(),
        "memory_tokens": window.memory.token_count,
        "forward_s": elapsed,
        **peak(model.device),
        **({"full_input": reference.info} if mode == "full" else {}),
    }


@torch.no_grad()
def evaluate(model, held_out, cfg, *, diagnose=False) -> dict:
    mode, python_rng = model.training, random.getstate()
    rows = []
    try:
        model.eval()
        devices = [model.device] if model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            random.seed(cfg["seed"])
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.manual_seed(cfg["seed"])
            for sample in held_out:
                for plan in cases_for(sample, cfg, validation=True):
                    if devices:
                        torch.cuda.reset_peak_memory_stats(model.device)
                    draw = read_draw(sample, cfg, plan, 0, validation=True)
                    ex = prepare(model, draw, cfg, None, profile=True)
                    total, velocity = predict_loss(model, ex, cfg, profile=True)
                    if not torch.isfinite(total):
                        raise FloatingPointError("Non-finite Stage 2 validation loss")
                    ex.info.update(peak(model.device))
                    if diagnose:
                        if devices:
                            torch.cuda.reset_peak_memory_stats(model.device)
                        ex.info["diagnostic"] = _contrast(model, ex, velocity, sample, cfg)
                    rows.append(ex.info)
                    del draw, ex, velocity
    finally:
        model.train(mode)
        random.setstate(python_rng)
    if not rows:
        raise ValueError("No held-out cases")
    return {
        "loss": fmean(r["losses"]["total"] for r in rows),
        "fm": fmean(r["losses"]["fm"] for r in rows),
        "depth_counts": dict(Counter(r["depth"] for r in rows)),
        "span_counts": dict(Counter(r["span"] for r in rows)),
        "sigma_tenths": dict(Counter(int(s * 10) for r in rows for s in r["sigmas"])),
        "samples": rows,
    }
