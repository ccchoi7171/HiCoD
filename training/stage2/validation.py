"""One supervised prediction per draw, and reproducible held-out checks without training side effects."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
from hicod.schedule import initial_depth
from hicod.utility import UtilityAux
from models.ltx import project_path
from training.objective import joint_loss
from training.observation import STRIDE
from training.stage1.active import _frame_count, timestamp
from training.stage1.index import Sample
from training.stage2.active import Example, prepare, read_draw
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
    fields = ("seed", "precision", "spatial_mask", "hierarchical", "memory", "utility")
    policy = {key: cfg[key] for key in fields}
    policy.update(
        version=2,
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


def _prediction(model, example: Example, cfg: dict, *, profile: bool, utility_mode: str):
    """The only normal draw path. No explicit bias gradients or counterfactual calls."""
    window, info = example.window, example.info
    enabled = bool(cfg["utility"]["enabled"] and window.memory and window.memory.token_count)
    if enabled and utility_mode not in ("measurement", "revision"):
        raise ValueError("Missing mode for a memory draw")
    start = timestamp(model.device, profile)
    result = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        utility_mode=utility_mode,
        disable_utility=not enabled,
        return_aux=enabled,
        profile=profile,
    )
    velocity, aux = result if isinstance(result, tuple) else (result, None)
    if enabled and not isinstance(aux, UtilityAux):
        raise RuntimeError("Missing Stage 2 utility outputs")
    predicted = timestamp(model.device, profile)
    fm = joint_loss(window, velocity, example.target)
    penalty = aux.weighted_u2 if aux is not None else fm.new_zeros(())
    total = fm + penalty
    count = int(aux.valid.sum()) if aux is not None else 0
    info["utility_mode"] = utility_mode if count else "off"
    info["losses"] = {
        "loss_fm": fm.detach().item(),
        "weighted_u2": penalty.detach().item(),
        "loss_train": total.detach().item(),
        "valid_groups": count,
    }
    if profile and count:
        from training.stage2.diagnostics import describe

        info["utility"] = describe(aux)
    if profile:
        info.update(forward_s=predicted - start, **_metrics(example, velocity))
    return total, velocity, aux


def predict_loss(model, example: Example, cfg: dict, *, profile: bool, utility_mode: str = "revision"):
    total, velocity, _ = _prediction(model, example, cfg, profile=profile, utility_mode=utility_mode)
    return total, velocity


def peak(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"allocated_gib": 0, "reserved_gib": 0}
    return {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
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
                    total, velocity, aux = _prediction(model, ex, cfg, profile=True, utility_mode="revision")
                    if not torch.isfinite(total):
                        raise FloatingPointError("Non-finite Stage 2 validation loss")
                    ex.info.update(peak(model.device))
                    if diagnose:
                        if devices:
                            torch.cuda.reset_peak_memory_stats(model.device)
                        from training.stage2.diagnostics import contrast

                        diagnostic = contrast(model, ex, velocity, aux, sample, cfg)
                        ex.info["diagnostic"] = {**diagnostic, **peak(model.device)}
                    rows.append(ex.info)
                    del draw, ex, velocity, aux
    finally:
        model.train(mode)
        random.setstate(python_rng)
    if not rows:
        raise ValueError("No held-out cases")
    return {
        "loss": fmean(r["losses"]["loss_train"] for r in rows),
        "fm": fmean(r["losses"]["loss_fm"] for r in rows),
        "depth_counts": dict(Counter(r["depth"] for r in rows)),
        "span_counts": dict(Counter(r["span"] for r in rows)),
        "sigma_tenths": dict(Counter(int(s * 10) for r in rows for s in r["sigmas"])),
        "samples": rows,
    }
