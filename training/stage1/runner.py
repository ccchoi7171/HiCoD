"""Single-device Stage 1 schedule over an immutable source split."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path

import torch

from models.ltx import LTXVideo, project_path
from training.data import read_conditions
from training.masking import sample_mask
from training.stage1.active import Decoded, forward_loss, inspect_contents, prepare, read_draw, timestamp
from training.stage1.index import Sample, build_index
from training.stage1.sampling import sample_sigmas, simulate
from training.stage1.validation import check_validation, evaluate, validation_spec
from training.trainer import accumulated_step, load_lora, resume, save_checkpoint


def _check_config(cfg: dict) -> None:
    if cfg.get("stage") != "stage1" or cfg["spatial_mask"]["canvas_size"] != 768:
        raise ValueError("Stage 1 requires its own 768px configuration")
    for name in (
        "epochs",
        "gradient_accumulation_steps",
        "active_count",
        "long_min_stride",
        "long_repeats",
        "save_every",
        "log_every",
        "validations_per_epoch",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected positive integer {name}")
    if type(cfg["cpu_prefetch"]) is not bool:
        raise ValueError("cpu_prefetch must be true or false")
    if cfg["epochs"] > 5 or not 2 <= cfg["active_count"] <= 16:
        raise ValueError("Expected 1-5 epochs and 2-16 actives for mixed Short/Long training")
    if type(cfg["validation_limit"]) is not int or cfg["validation_limit"] < 0:
        raise ValueError("validation_limit must be a nonnegative integer")
    if not 0 <= cfg["prompt_sigma"] <= 1 or not 0 <= cfg["caption_dropout"] <= 1:
        raise ValueError("prompt_sigma and caption_dropout must lie in [0,1]")
    for key in ("learning_rate", "max_grad_norm", "weight_decay"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0 or (key != "weight_decay" and cfg[key] == 0):
            raise ValueError(f"Invalid {key}")
    early = cfg["early_stopping"]
    if early is not None and (
        early.get("metric") != "loss" or type(early.get("patience")) is not int or early["patience"] < 1
    ):
        raise ValueError("Early stopping requires metric=loss and a positive validation patience")
    sample_sigmas(random.Random(0), cfg["active_count"], cfg["noise_probabilities"])
    sample_mask(random.Random(0), cfg["spatial_mask"])


def _record(path: Path | None, /, **values) -> None:
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    if path is not None:
        with path.open("a") as stream:
            stream.write(line + "\n")


def _epoch(samples: list[Sample], cfg: dict, epoch: int) -> list[tuple[Sample, int]]:
    draws = [(s, i) for s in samples for i in range(cfg["long_repeats"] if s.subset == "longvideos" else 1)]
    random.Random(f"order/{cfg['seed']}/{epoch}").shuffle(draws)
    return draws


def _subset(samples: list[Sample], split: str, limit: int, seed: int) -> list[Sample]:
    rows = []
    for subset in ("121f", "longvideos"):
        group = [s for s in samples if s.subset == subset and s.split == split]
        random.Random(f"{seed}/{split}/{subset}").shuffle(group)
        rows.extend(group[:limit] if limit else group)
    return rows


def _inputs(draws: list[tuple[Sample, int]], cfg: dict, epoch: int) -> Iterator[Decoded]:
    """Overlap at most one CPU read with GPU work, preserving exact draw order."""

    def load(draw: tuple[Sample, int]) -> Decoded:
        sample, repeat = draw
        try:
            return read_draw(sample, cfg, epoch=epoch, repeat=repeat)
        except Exception as error:
            error.add_note(f"Stage 1 sample {sample.subset}/{sample.id}, epoch {epoch}, repeat {repeat}")
            raise

    yield from prefetch(draws, load, cfg["cpu_prefetch"])


def prefetch(draws, load, enabled: bool) -> Iterator:
    """Read at most one extra draw without advancing a sampler or a checkpoint cursor."""
    if not enabled or len(draws) < 2:
        yield from map(load, draws)
        return
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(load, draws[0])
        for draw in draws[1:]:
            current = pending.result()
            pending = reader.submit(load, draw)
            yield current
            del current
        yield pending.result()


def _step(model, params, optimizer, inputs, count, cfg, empty_prompt, profile):
    device = model.device
    cuda = device.type == "cuda"
    if profile and cuda:
        torch.cuda.reset_peak_memory_stats(device)
    tick = timestamp(device, profile)
    samples = []

    def losses() -> Iterator[torch.Tensor]:
        for draw in islice(inputs, count):
            info = draw.info
            try:
                example = prepare(model, draw, empty_prompt=empty_prompt, profile=profile)
                start = timestamp(device, profile)
                loss = forward_loss(model, example, cfg)
                forward = timestamp(device, profile)
                yield loss
                if profile:
                    example.info.update(
                        forward_s=forward - start, backward_s=timestamp(device, profile) - forward, loss=loss.item()
                    )
                samples.append(example.info)
            except Exception as error:
                error.add_note(f"Stage 1 sample {info['subset']}/{info['id']}, repeat {info['repeat']}")
                raise

    loss, norm, _ = accumulated_step(params, optimizer, losses(), count, cfg["max_grad_norm"])
    return {
        "loss": loss,
        "grad_norm": norm,
        "samples": samples,
        "effective_batch": count,
        "seconds": timestamp(device, profile) - tick,
        "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0,
    }


def _signature(cfg: dict, fingerprint: str) -> dict:
    mutable = {"output_dir", "resume", "epochs", "log_every", "save_every", "device", "cpu_prefetch"}
    settings = {k: v for k, v in cfg.items() if k not in mutable}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(project_path(cfg["base_config"]).read_bytes())
    return {"stage": "stage1", "version": 1, "seed": cfg["seed"], "index": fingerprint, "config": digest.hexdigest()}


def _train(cfg, model, params, empty_prompt, training, held_out, report, output):
    accum = cfg["gradient_accumulation_steps"]
    per_epoch = len(_epoch(training, cfg, 0))
    updates = math.ceil(per_epoch / accum)
    checks = {math.ceil(i * updates / cfg["validations_per_epoch"]) for i in range(1, cfg["validations_per_epoch"] + 1)}
    data_spec = _signature(cfg, report["fingerprint"])
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    step = 0
    state: dict = {"epoch": 0, "next_sample": 0, "best": None, "history": [], "stale": 0, "fallbacks": 0}
    state["validation"] = validation_spec(cfg, held_out)
    if cfg["resume"]:
        step = resume(project_path(cfg["resume"]), optimizer, model.device, data_spec, stage_state=state)
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if (
            state["epoch"] >= cfg["epochs"]
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state["epoch"] * updates + state["next_sample"] // accum
        ):
            raise ValueError("Invalid checkpoint cursor or epoch budget exhausted")
    log = output / "train.jsonl"
    split_path = output / "split.json"
    if split_path.exists():
        if json.loads(split_path.read_text()) != report["members"]:
            raise ValueError("Recorded split and index disagree")
    else:
        with split_path.open("x") as f:
            json.dump(report["members"], f)
    _record(
        log,
        event="setup",
        config=cfg,
        signature=data_spec,
        resumed_step=step,
        samples_per_epoch=per_epoch,
        effective_batch=accum,
        updates_per_epoch=updates,
        validation_after=sorted(checks),
    )

    def save(name: str) -> None:
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        save_checkpoint(path, model, optimizer, step, model.device, data_spec, stage_state=state)
        _record(
            log,
            event="checkpoint",
            path=path.relative_to(project_path(".")).as_posix(),
            step=step,
            epoch=state["epoch"],
            next_sample=state["next_sample"],
        )

    for epoch in range(state["epoch"], cfg["epochs"]):
        draws = _epoch(training, cfg, epoch)
        for start in range(state["next_sample"], per_epoch, accum):
            group = draws[start : start + accum]
            step += 1
            end = start + len(group)
            profile = step == 1 or step % cfg["log_every"] == 0 or end == per_epoch
            stats = _step(model, params, optimizer, _inputs(group, cfg, epoch), len(group), cfg, empty_prompt, profile)
            scheduler.step()
            state["fallbacks"] += sum(s["fallback"] for s in stats["samples"])
            state.update(epoch=epoch + int(end == per_epoch), next_sample=end % per_epoch)
            if profile:
                _record(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    lr=scheduler.get_last_lr()[0],
                    epoch_fallbacks=state["fallbacks"],
                    **stats,
                )
            if end == per_epoch:
                state["fallbacks"] = 0
            check = (step - epoch * updates) in checks
            if check:
                # Free completed gradients before encoding the held-out clips.
                optimizer.zero_grad(set_to_none=True)
                result = evaluate(model, held_out, cfg)
                value = result["loss"]
                state["history"].append([step, value])
                improved = state["best"] is None or value < state["best"]
                if improved:
                    state.update(best=value, stale=0)
                else:
                    state["stale"] += 1
                _record(log, event="validation", step=step, **result, best=state["best"], history=state["history"])
                if improved:
                    save("best")
            if check or step % cfg["save_every"] == 0:
                save("last")
            if check and cfg["early_stopping"] and state["stale"] >= cfg["early_stopping"]["patience"]:
                _record(log, event="early_stop", step=step, best=state["best"])
                return


@contextmanager
def _claim(output: Path, adapter: str | None, *, stage: str = "stage1") -> Iterator[None]:
    """Exclude concurrent writers, including two resumes of the same run."""
    if torch.distributed.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError(f"{stage} uses one training process")
    if not output.is_relative_to(project_path("outputs")) or output == project_path("outputs"):
        raise ValueError("Choose a dedicated subdirectory of outputs/")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / f".{stage}.lock"
    with lock.open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{stage} output is already in use: {output}") from exc
        if any(p != lock for p in output.iterdir()) and (not adapter or project_path(adapter).parent != output):
            raise ValueError(f"Use an empty {stage} output directory or resume its matching checkpoint")
        yield


def run(
    cfg: dict,
    *,
    check_data: bool = False,
    simulate_count: int | None = None,
    dry_run: bool = False,
    validate: bool = False,
    allow_partial: bool = False,
    staging: bool = False,
    selected: list[str] | None = None,
    diagnose: bool = False,
    inference_steps: int = 0,
) -> None:
    """Only the default action can write checkpoints or construct an optimizer."""
    _check_config(cfg)
    if sum((check_data, dry_run, validate, simulate_count is not None)) > 1:
        raise ValueError("Choose exactly one verification action")
    if (staging or allow_partial) and not (check_data or dry_run or validate):
        raise ValueError("Partial or staging data can only be used for verification")
    if selected and not allow_partial:
        raise ValueError("--sample requires --allow-partial")
    if inference_steps < 0 or ((diagnose or inference_steps) and not validate):
        raise ValueError("Diagnostics and positive inference steps require --validate")
    if simulate_count is not None:
        _record(None, event="simulation", **simulate(cfg, simulate_count))
        return
    samples, report = build_index(cfg, staging=staging, partial=allow_partial, selected=selected)
    plan = {}
    for name in ("splits", "usable_splits"):
        split = report[name]
        n = split["121f"]["train"] + cfg["long_repeats"] * split["longvideos"]["train"]
        plan[name] = {"samples": n, "updates": math.ceil(n / cfg["gradient_accumulation_steps"])}
    _record(None, event="inventory", **{k: v for k, v in report.items() if k != "members"}, epoch_plan=plan)
    if check_data:
        rows = inspect_contents(samples, cfg, selected=bool(selected))
        _record(None, event="content_check", inspected=len(rows), samples=rows)
        return
    if selected and any(s.split != ("validation" if validate else "train") for s in samples):
        raise ValueError("Named samples must belong to the requested split. Test IDs are excluded.")
    training = [s for s in samples if s.split == "train"]
    held_out = _subset(samples, "validation", cfg["validation_limit"], cfg["seed"])
    if dry_run and not selected:
        training = _subset(training, "train", 1, cfg["seed"])
    if (not validate and not training) or (not dry_run and not held_out):
        raise ValueError("Missing complete train or held-out quartets for the requested action")
    output = project_path(cfg["output_dir"])
    validation = check_validation(cfg, held_out, selected=bool(selected)) if validate else None
    with nullcontext() if dry_run or validate else _claim(output, cfg["resume"]):
        _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps)


def _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats()
    start = timestamp(device, True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = LTXVideo(cfg["base_config"], device=device, precision=cfg["precision"])
    if validation is not None:
        model.eval()
        model.load_transformer(adapter_path=cfg["resume"]).requires_grad_(False)
        result = evaluate(model, held_out, cfg, diagnose=diagnose, inference_steps=inference_steps)
        _record(
            None,
            event="validation",
            checkpoint=cfg["resume"],
            **validation,
            **result,
            seconds=timestamp(device, True) - start,
            peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
        )
        return

    empty_prompt = None
    if cfg["caption_dropout"]:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    trainable = load_lora(model, cfg["resume"])
    params = list(trainable.values())
    # Initialize the frozen connector before restoring the training RNG.
    first = training[0]
    first.assert_unchanged()
    model.connect_text({k: v[None] for k, v in read_conditions(first.condition, first.id).items()})
    _record(
        None,
        event="ready",
        load_s=timestamp(device, True) - start,
        trainable=sum(p.numel() for p in params),
        lora=model.strategy_config.lora.model_dump(),
        gradient_checkpointing=model.strategy_config.optimizer.gradient_checkpointing,
        prompt_sigma=cfg["prompt_sigma"],
        caption_dropout=cfg["caption_dropout"],
    )
    if dry_run:
        inputs = _inputs([(sample, 0) for sample in training], cfg, 0)
        for _ in training:
            try:
                result = _step(model, params, None, inputs, 1, cfg, empty_prompt, True)
                if not result["grad_norm"] or any(p.grad is None for p in params):
                    raise RuntimeError("Expected connected LoRA gradients and a positive total norm")
            finally:
                model.zero_grad(set_to_none=True)
            _record(
                None,
                event="dry_run",
                **result,
                optimizer_steps=0,
                gradients_cleared=all(p.grad is None for p in params),
            )
        return
    _train(cfg, model, params, empty_prompt, training, held_out, report, output)
