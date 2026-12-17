"""Single-device video LoRA training with dynamically encoded observations."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import yaml
from ltx_trainer.timestep_samplers import SAMPLERS, TimestepSampler
from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import DataLoader, DistributedSampler

from models.ltx import LTXVideo, adapter_weights, project_path
from training.data import CachedDataset, collate_samples, encode_observations


def batches(dataset: CachedDataset, cfg: dict, consumed: int) -> Iterator[dict]:
    """Resume at the next microbatch without reading skipped samples or advancing the noise RNG."""
    size = cfg["batch_size"]
    distributed = torch.distributed.is_initialized()
    sampler = DistributedSampler(
        dataset, seed=cfg["seed"], num_replicas=None if distributed else 1, rank=None if distributed else 0
    )
    epoch, offset = divmod(consumed, (len(sampler) + size - 1) // size)
    # Spawn after CUDA initialization without inheriting CUDA or codec thread pools.
    indices: list[tuple[int, int, int]] = []
    workers = cfg["num_workers"]
    loader = DataLoader(
        dataset,
        batch_size=size,
        sampler=indices,
        pin_memory=torch.device(cfg["device"]).type == "cuda",
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=bool(workers),
        prefetch_factor=1 if workers else None,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        collate_fn=collate_samples,
    )
    while True:
        sampler.set_epoch(epoch)
        # Include padded duplicates on different ranks, and preserve draw IDs on resume.
        indices[:] = [
            (epoch, i, j * sampler.num_replicas + sampler.rank) for j, i in enumerate(sampler) if j >= offset * size
        ]
        yield from loader
        epoch += 1
        offset = 0


def batch_loss(model: LTXVideo, batch: dict, sampler: TimestepSampler) -> torch.Tensor:
    """Baseline flow loss. The spatial strategy supplies one sigma per video and zero on observations."""
    context, mask = model.connect_text(batch["conditions"])
    # Lazy construction of the frozen VAE must not shift the resumed diffusion RNG.
    device = context.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else [], enabled=model._encoder is None):
        observations = encode_observations(model, batch)
    gt = batch["gt"].to(context, non_blocking=True)
    sample = model.spatial_training_sample(
        gt,
        observations,
        batch["boxes"],
        fps=batch["fps"],
        context=context,
        context_mask=mask,
        timestep_sampler=sampler,
    )
    video = sample.modality
    assert sample.targets is not None and sample.loss_mask is not None and video.keyframes_mask is not None
    positions, keyframes = video.positions, video.keyframes_mask
    if batch["frame_ids"][:, 0].any():
        positions, keyframes = model.positions(gt, batch["fps"], frame_ids=batch["frame_ids"])
    prediction = model(
        video.latent,
        context=video.context,
        context_mask=video.context_mask,
        positions=positions,
        keyframes_mask=keyframes,
        sigma=video.sigma,
        timesteps=video.timesteps,
    )
    return compute_modality_loss(prediction.float(), sample.targets.float(), sample.loss_mask).mean()


@torch.no_grad()
def validate(model: LTXVideo, batch: dict, sampler: TimestepSampler, seed: int) -> float:
    """Measure one repeatable validation batch without perturbing training RNG or dropout."""
    model.eval()
    try:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            loss = batch_loss(model, batch, sampler)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            return loss.item()
    finally:
        model.train()


def save_checkpoint(
    path: Path,
    model: LTXVideo,
    optimizer: torch.optim.Optimizer,
    step: int,
    device: torch.device,
    data_spec: dict,
) -> None:
    """Publish portable adapter weights and matching local optimizer/RNG state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    lora = model.strategy_config.lora
    assert lora is not None
    weights = {k: v.contiguous().cpu() for k, v in adapter_weights(model.load_transformer()).items()}
    if not all(torch.isfinite(t).all() for t in weights.values()):
        raise FloatingPointError("Non-finite LoRA weights")
    metadata = {"hicod_lora": lora.model_dump_json(), "step": str(step), "run_id": token}
    state = {
        "step": step,
        "run_id": token,
        "optimizer": optimizer.state_dict(),
        "data": data_spec,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    state_path = path.with_suffix(".pt")
    tmp = path.with_suffix(".safetensors.tmp")
    tmp_state = state_path.with_suffix(".pt.tmp")
    save_file(weights, tmp, metadata=metadata)
    torch.save(state, tmp_state)
    tmp_state.replace(state_path)
    tmp.replace(path)


def resume(path: Path, optimizer: torch.optim.Optimizer, device: torch.device, data_spec: dict) -> int:
    state = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    with safe_open(path, framework="pt") as f:
        if (f.metadata() or {}).get("run_id") != state["run_id"]:
            raise ValueError("The adapter and optimizer checkpoint are not a matching pair")
    if state["data"] != data_spec:
        raise ValueError("Dataset, mask, window, distributed size, batching or seed changed since checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["step"]


def train(cfg: dict[str, Any]) -> None:
    started = time.perf_counter()
    device = torch.device(cfg["device"])
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(cfg["seed"])
    steps, accum = cfg["steps"], cfg["gradient_accumulation_steps"]
    if min(steps, accum, cfg["batch_size"], cfg["save_every"]) < 1 or cfg["max_grad_norm"] <= 0:
        raise ValueError("Steps, accumulation, batch size, save interval and max_grad_norm must be positive")
    checkpoint = project_path(cfg["checkpoint"])
    if checkpoint.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors adapter checkpoint")
    log = project_path(cfg["log"])
    log.parent.mkdir(parents=True, exist_ok=True)

    def record(**values: Any) -> None:
        line = json.dumps(values, allow_nan=False)
        print(line, flush=True)
        with log.open("a") as stream:
            stream.write(line + "\n")

    dataset = CachedDataset(
        cfg["dataset"], seed=cfg["seed"], long_window=cfg["long_window"], mask_config=cfg["spatial_mask"]
    )
    data_spec = {key: cfg[key] for key in ("seed", "batch_size", "gradient_accumulation_steps")}
    data_spec.update(
        dataset=dataset.dataset,
        window=dataset.window,
        spatial_mask=dataset.mask_config,
        ids=dataset.sample_ids,
        world_size=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
    )
    validation = None
    if cfg["validate_every"]:
        val = dataset
        if cfg["validation_root"]:
            val = CachedDataset(
                dataset.dataset,
                seed=dataset.seed,
                long_window=dataset.window,
                root=cfg["validation_root"],
                mask_config=dataset.mask_config,
            )
        validation = collate_samples([val[-1, i] for i in range(min(cfg["batch_size"], len(val)))])

    model = LTXVideo(cfg["base_config"], device=device, precision=cfg["precision"])
    strategy = model.strategy_config
    if strategy.lora is None:
        raise ValueError("Expected a LoRA configuration in the base preset")
    sampling = strategy.timestep_sampling
    sampler = SAMPLERS[sampling.timestep_sampling_mode](**sampling.timestep_sampling_params)
    record(
        event="setup",
        config=cfg,
        samples=len(dataset),
        lora=strategy.lora.model_dump(),
        gradient_checkpointing=strategy.optimizer.gradient_checkpointing,
    )
    net = model.load_transformer(train_lora=True, adapter_path=cfg["resume"])
    trainable = {k: p for k, p in net.named_parameters() if p.requires_grad}
    if not trainable or any(".lora_" not in k for k in trainable):
        raise RuntimeError("Only LoRA parameters may receive gradients")
    params = list(trainable.values())
    probe = next(p for k, p in trainable.items() if ".lora_B." in k)
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    # Materialize frozen connectors before restoring the training RNG.
    model.connect_text({k: v[None] for k, v in dataset.conditions(dataset.sample_ids[0]).items()})
    start = resume(project_path(cfg["resume"]), optimizer, device, data_spec) if cfg["resume"] else 0
    if start >= steps:
        raise ValueError("steps must exceed the completed checkpoint step")
    record(
        event="ready",
        resumed_step=start,
        trainable=sum(p.numel() for p in params),
        frozen=sum(p.numel() for p in net.parameters() if not p.requires_grad),
        load_seconds=time.perf_counter() - started,
    )
    stream = batches(dataset, cfg, start * accum)
    for step in range(start + 1, steps + 1):
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            batch = next(stream)
            loss = batch_loss(model, batch, sampler) / accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
        before = probe.detach().clone()
        optimizer.step()
        delta = (probe.detach() - before).abs().max().item()
        if cuda:
            torch.cuda.synchronize(device)
        record(
            event="train",
            step=step,
            loss=total,
            grad_norm=norm.item(),
            lora_max_delta=delta,
            seconds=time.perf_counter() - tick,
            peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0,
            latent_shape=list(batch["gt"].shape),
        )
        if validation is not None and step % cfg["validate_every"] == 0:
            record(event="validation", step=step, loss=validate(model, validation, sampler, cfg["seed"]))
        if step % cfg["save_every"] == 0 or step == steps:
            save_checkpoint(checkpoint, model, optimizer, step, device, data_spec)
            record(event="checkpoint", step=step, path=cfg["checkpoint"], elapsed=time.perf_counter() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    for key in ("resume", "checkpoint", "device", "log", "validation-root"):
        parser.add_argument("--" + key)
    parser.add_argument("--dataset", choices=("121f", "longvideos"))
    parser.add_argument("--long-window", type=int)
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--learning-rate", type=float)
    for key in ("steps", "batch-size", "gradient-accumulation-steps", "validate-every", "save-every", "seed"):
        parser.add_argument("--" + key, type=int)
    args = vars(parser.parse_args())
    config = yaml.safe_load(project_path(args.pop("config")).read_text())
    config.update({key: value for key, value in args.items() if value is not None})
    train(config)
