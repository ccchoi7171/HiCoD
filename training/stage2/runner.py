"""Single-device Stage 2 training over immutable source groups and inference timelines."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

from hicod.utility import install_utilities
from models.ltx import LTXVideo, project_path, stage2_metadata
from training.stage1.active import _frame_count, inspect_contents, timestamp
from training.stage1.index import Sample, build_index
from training.stage1.runner import _claim, _record, _subset, prefetch
from training.stage2.active import prepare, read_draw
from training.stage2.config import checked_config
from training.stage2.long_clip import load_adapter
from training.stage2.sampling import SamplerConfig, epoch_plans, simulate
from training.stage2.validation import (
    cases_for,
    descriptor,
    evaluate,
    peak,
    predict_loss,
    validation_spec,
)
from training.trainer import accumulated_step, resume, save_checkpoint


def _adapter(cfg: dict, *, verify: bool) -> None:
    path = cfg["resume"] or cfg["stage1_adapter"]
    if not path:
        return
    with safe_open(project_path(path), framework="pt") as stream:
        metadata = stream.metadata() or {}
        spec = stage2_metadata(metadata)
        if bool(spec) != bool(cfg["resume"]):
            raise ValueError("Use --stage1-adapter for LoRA initialization, --resume only for Stage 2")
        if spec and spec["version"] == 1:
            raise ValueError("Legacy Stage 2 v1 checkpoints are inference-only; the Utility runner requires v2")
        if spec and spec["version"] == 2 and any(spec[key] != cfg[key] for key in ("utility", "hierarchical")):
            raise ValueError("Stage 2 utility or inference schedule differs from checkpoint")
        if spec and not verify and not project_path(path).with_suffix(".pt").is_file():
            raise ValueError("Training resume also requires the matching .pt state")


def _model(cfg: dict, *, validation: bool, random_init: bool):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    start = timestamp(device, True)
    model = LTXVideo(cfg["base_config"], device=device, precision=cfg["precision"])
    empty_prompt = None
    if cfg["caption_dropout"] and not validation:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    if random_init:
        net = model.load_transformer(train_lora=True)
    else:
        net = load_adapter(model, stage1_adapter=cfg["stage1_adapter"], resume=cfg["resume"])
    base = net.get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"] and not validation)
    if not cfg["resume"]:
        if cfg["utility"]["enabled"]:
            install_utilities(base, cfg["utility"])
        model.stage2_spec = {
            "version": 2,
            "base": model.base_identity,
            "hierarchical": cfg["hierarchical"],
            "utility": cfg["utility"],
        }
    groups: dict[str, list] = {"lora": []}
    if cfg["utility"]["enabled"]:
        groups["utility"] = []
    names: dict[str, list[str]] = {key: [] for key in groups}
    seen = set()
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        group = "utility" if ".hicod_utilities." in name else "lora" if ".lora_" in name else None
        if group not in groups or id(p) in seen:
            raise RuntimeError(f"Unexpected or repeated trainable parameter: {name}")
        groups[group].append(p)
        names[group].append(name)
        seen.add(id(p))
    if not all(groups.values()):
        raise RuntimeError("An expected trainable parameter group is empty")
    if validation:
        model.requires_grad_(False).eval()
    _record(
        None,
        event="ready",
        initialization="verification_only" if random_init else cfg["resume"] or cfg["stage1_adapter"],
        gradient_checkpointing=base._enable_gradient_checkpointing,
        load_s=timestamp(device, True) - start,
        parameters={
            k: {
                "numel": sum(p.numel() for p in params),
                "tensors": len(params),
                "dtype": sorted({str(p.dtype) for p in params}),
                "examples": names[k][:4],
            }
            for k, params in groups.items()
        },
        utility=cfg["utility"],
        validation=validation,
    )
    return model, groups, empty_prompt


def _norm(params) -> float:
    norms = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def _utility_mode(cfg: dict, example, draw_seed: int, forced: str | None) -> str:
    memory = example.window.memory
    if not cfg["utility"]["enabled"] or not memory or not memory.token_count:
        return "off"
    if forced is not None:
        return forced
    key = f"{cfg['seed']}:utility-mode:{draw_seed}".encode()
    draw = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2**64
    return "measurement" if draw < cfg["utility"]["measurement_probability"] else "revision"


def _group(model, groups, cfg, draws, empty_prompt, optimizer, *, profile, utility_mode=None):
    device = model.device
    if profile and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = timestamp(device, profile)
    rows = []
    grad_norms = {}
    modes: Counter = Counter()

    def load(draw):
        sample, plan, seed = draw
        try:
            return read_draw(sample, cfg, plan, seed), seed
        except Exception as exc:
            exc.add_note(f"Stage 2 draw {seed}, {plan.sample_key}, step {plan.step}")
            raise

    def losses():
        for decoded, draw_seed in prefetch(draws, load, cfg["cpu_prefetch"]):
            ex = prepare(model, decoded, cfg, empty_prompt, profile=profile)
            mode = _utility_mode(cfg, ex, draw_seed, utility_mode)
            ex.info["utility_mode"] = mode
            loss, _ = predict_loss(model, ex, cfg, profile=profile, utility_mode=mode)
            modes[ex.info["utility_mode"]] += 1
            tick = timestamp(device, profile)
            yield loss
            if profile:
                ex.info["backward_s"] = timestamp(device, profile) - tick
            rows.append(ex.info)
            del ex, decoded, loss
        if profile:
            grad_norms.update({key: _norm(params) for key, params in groups.items()})

    params = [p for group in groups.values() for p in group]
    loss, norm, _ = accumulated_step(params, optimizer, losses(), len(draws), cfg["max_grad_norm"])
    return {
        "loss": loss,
        "grad_norm": norm,
        "group_grad_norms": grad_norms,
        "utility_modes": dict(modes),
        "effective_batch": len(draws),
        "samples": rows,
        "seconds": timestamp(device, profile) - start,
        **peak(device),
    }


def _signature(cfg, report):
    # A moved checkout, changed prefetch depth or extended epoch budget is replayable.
    exclude = {"stage1_adapter", "resume", "device", "output_dir", "save_every", "log_every", "cpu_prefetch", "epochs"}
    settings = {k: v for k, v in cfg.items() if k not in exclude}
    return {
        "stage": "stage2",
        "version": 2,
        "index": report["fingerprint"],
        "members": report["members"],
        "config": settings,
        "base_sha256": hashlib.sha256(project_path(cfg["base_config"]).read_bytes()).hexdigest(),
    }


def _training_index(samples: list[Sample]) -> dict[tuple[str, int, str], Sample]:
    """Resolve missing MP4 lengths once, in stable order, before occupying the accelerator."""

    def resolve(sample: Sample):
        if sample.frames is None:
            sample = replace(sample, frames=_frame_count(sample))
        # descriptor checks the quartet against the inventory after any header read.
        return descriptor(sample), sample

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(resolve, samples))


def _train(model, groups, cfg, training_index, held_out, report, empty_prompt, output: Path):
    accum = cfg["gradient_accumulation_steps"]
    sampler = SamplerConfig.from_dict(cfg["sampling"])
    draws = sampler.draws_per_epoch
    updates = math.ceil(draws / accum)
    checks = {math.ceil(i * updates / cfg["validations_per_epoch"]) for i in range(1, cfg["validations_per_epoch"] + 1)}
    signature = _signature(cfg, report)
    state: dict = {"epoch": 0, "next_draw": 0, "best": None, "validation": validation_spec(cfg, held_out)}
    specs = list(training_index)
    by_key = {key[0]: sample for key, sample in training_index.items()}
    optimizer = torch.optim.AdamW(
        [
            {"name": k, "params": params, "lr": cfg["learning_rate" if k == "lora" else "utility_learning_rate"]}
            for k, params in groups.items()
        ],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    step = 0
    if cfg["resume"]:
        step = resume(project_path(cfg["resume"]), optimizer, model.device, signature, stage_state=state)
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if (
            not 0 <= state["epoch"] < cfg["epochs"]
            or not 0 <= state["next_draw"] < draws
            or state["next_draw"] % accum
            or step != state["epoch"] * updates + state["next_draw"] // accum
        ):
            raise ValueError("Invalid Stage 2 accumulation boundary or epoch budget exhausted")
    log = output / "train.jsonl"
    split = output / "split.json"
    if split.exists():
        if json.loads(split.read_text()) != report["members"]:
            raise ValueError("Recorded split and Stage 2 inventory disagree")
    else:
        with split.open("x") as stream:
            json.dump(report["members"], stream)
    _record(
        log,
        event="setup",
        resumed_step=step,
        config=cfg,
        fingerprint=report["fingerprint"],
        draws_per_epoch=draws,
        updates_per_epoch=updates,
        validation_after=sorted(checks),
    )

    def save(name):
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        save_checkpoint(path, model, optimizer, step, model.device, signature, stage_state=state)
        _record(
            log,
            event="checkpoint",
            step=step,
            epoch=state["epoch"],
            next_draw=state["next_draw"],
            path=path.relative_to(project_path(".")).as_posix(),
        )

    for epoch in range(state["epoch"], cfg["epochs"]):
        stats: dict = {}
        plans = epoch_plans(specs, sampler, seed=cfg["seed"], epoch=epoch, stats=stats)
        stats["distinct_originals"] = len(stats.pop("samples", {}))
        _record(log, event="sampling", epoch=epoch, distribution=stats, states=dict(Counter(p.state for p in plans)))
        for start in range(state["next_draw"], draws, accum):
            group = [
                (by_key[p.sample_key], p, epoch * draws + i) for i, p in enumerate(plans[start : start + accum], start)
            ]
            end = start + len(group)
            step += 1
            profile = step == 1 or step % cfg["log_every"] == 0 or end == draws
            result = _group(model, groups, cfg, group, empty_prompt, optimizer, profile=profile)
            scheduler.step()
            state.update(epoch=epoch + int(end == draws), next_draw=end % draws)
            if profile:
                _record(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_draw=state["next_draw"],
                    lr=scheduler.get_last_lr(),
                    **result,
                )
            check = step - epoch * updates in checks
            if check:
                optimizer.zero_grad(set_to_none=True)
                metrics = evaluate(model, held_out, cfg)
                improved = state["best"] is None or metrics["fm"] < state["best"]
                if improved:
                    state.update(best=metrics["fm"])
                _record(log, event="validation", step=step, best_fm=state["best"], **metrics)
                if improved:
                    save("best")
            if check or step % cfg["save_every"] == 0:
                save("last")


def run(
    cfg: dict,
    *,
    check_data=False,
    simulate_count=None,
    dry_run=False,
    validate=False,
    allow_partial=False,
    staging=False,
    selected=None,
    diagnose=False,
    allow_random_init=False,
    cases=None,
    utility_mode=None,
):
    """The training branch is the only branch that may create an optimizer or publish output."""
    cfg = checked_config(cfg)
    if sum((check_data, simulate_count is not None, dry_run, validate)) > 1:
        raise ValueError("Choose one Stage 2 action")
    if (allow_partial or staging or selected) and not (check_data or dry_run or validate):
        raise ValueError("Partial data is restricted to verification")
    if (selected or staging) and not allow_partial:
        raise ValueError("--sample and --staging require --allow-partial")
    if diagnose and not validate:
        raise ValueError("--diagnose requires --validate")
    if cases and not dry_run:
        raise ValueError("--case requires --dry-run")
    if utility_mode is not None and (not dry_run or utility_mode not in ("measurement", "revision")):
        raise ValueError("--utility-mode measurement|revision requires --dry-run")
    if allow_random_init and not (dry_run or validate):
        raise ValueError("Random LoRA initialization is for dry run and validation only")
    choices = sum((bool(cfg["stage1_adapter"]), bool(cfg["resume"]), allow_random_init))
    if choices > 1 or (not check_data and simulate_count is None and choices != 1):
        raise ValueError("Choose exactly one --stage1-adapter or --resume (verification can use --allow-random-init)")
    sampler = SamplerConfig.from_dict(cfg["sampling"])
    budget = {
        "draws_per_epoch": sampler.draws_per_epoch,
        "updates_per_epoch": math.ceil(sampler.draws_per_epoch / cfg["gradient_accumulation_steps"]),
    }
    if simulate_count is not None:
        _record(None, event="simulation", budget=budget, **simulate(sampler, simulate_count, seed=cfg["seed"]))
        return
    if not check_data:
        _adapter(cfg, verify=validate or dry_run)
    samples, report = build_index(cfg, staging=staging, partial=allow_partial, selected=selected)
    _record(None, event="inventory", budget=budget, **{k: v for k, v in report.items() if k != "members"})
    if check_data:
        rows = inspect_contents(samples, cfg, selected=bool(selected))
        _record(None, event="content_check", inspected=len(rows), samples=rows)
        return
    if selected and any(s.split != ("validation" if validate else "train") for s in samples):
        raise ValueError("Named samples must belong to the requested split and cannot be test originals")
    training = [s for s in samples if s.split == "train"]
    held_out = _subset(samples, "validation", cfg["validation_limit"], cfg["seed"])
    if (not validate and not training) or (not dry_run and not held_out):
        raise ValueError("Missing complete training or validation quartets")
    probes = []
    if dry_run:
        pool = training if selected else _subset(training, "train", 1, cfg["seed"])
        probes = [(s, p, 0) for s in pool for p in cases_for(s, cfg, cases)]
    else:
        for sample in held_out:
            cases_for(sample, cfg, validation=True)
    validation = validation_spec(cfg, held_out) if validate else None
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    with nullcontext() if dry_run or validate else _claim(output, cfg["resume"], stage="stage2"):
        training_index = {} if dry_run or validate else _training_index(training)
        model, groups, empty_prompt = _model(cfg, validation=validate, random_init=allow_random_init)
        if validate:
            assert validation is not None
            _record(
                None,
                event="validation",
                policy=validation["policy"],
                checkpoint=cfg["resume"],
                **evaluate(model, held_out, cfg, diagnose=diagnose),
            )
        elif dry_run:
            for draw in probes:
                try:
                    result = _group(
                        model, groups, cfg, [draw], empty_prompt, None, profile=True, utility_mode=utility_mode
                    )
                    if not result["group_grad_norms"]["lora"]:
                        raise RuntimeError("Missing Stage 2 LoRA gradient")
                    signal_expected = any(
                        row.get("losses", {}).get("valid_groups", 0) > 0
                        and (
                            row.get("utility_mode") == "revision"
                            and cfg["utility"]["beta"] != 0
                            or row.get("utility_mode") == "measurement"
                            and cfg["utility"]["loss_weight"] != 0
                            and cfg["utility"]["target_scale"] != 0
                        )
                        for row in result["samples"]
                    )
                    if signal_expected and not result["group_grad_norms"].get("utility", 0):
                        raise RuntimeError("Missing Stage 2 utility gradient")
                finally:
                    model.zero_grad(set_to_none=True)
                _record(
                    None,
                    event="dry_run",
                    optimizer_steps=0,
                    gradients_cleared=all(p.grad is None for p in model.parameters()),
                    **result,
                )
        else:
            _train(model, groups, cfg, training_index, held_out, report, empty_prompt, output)
