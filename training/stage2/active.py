"""Decode and pack one replayable Stage 2 draw on the original timeline."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import ObservationMemoryBank, build_observation_memory, select_memory
from models.ltx import LTXVideo
from training.masking import sample_mask
from training.objective import training_context
from training.observation import ActiveCrop, encode_active_crops, read_active_crops
from training.stage1.active import _read_gt, _read_text, timestamp
from training.stage1.index import Sample
from training.stage1.sampling import sample_noise
from training.stage2.sampling import Stage2Plan


def _plan_values(plan: Stage2Plan, valid: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    ids = tuple(plan.ids)
    global_ids = tuple(plan.global_ids)
    sigmas = tuple(float(v) for v in plan.sigmas)
    if (
        not ids
        or ids != tuple(sorted(set(ids)))
        or global_ids != tuple(sorted(set(global_ids)))
        or not set(ids).issubset(global_ids)
        or any(not 0 <= i < valid for i in global_ids)
        or len(sigmas) != len(ids)
        or any(not 0 <= value <= 1 for value in sigmas)
        or int(plan.total) != valid
    ):
        raise ValueError("Stage 2 plan does not match the sample's valid original timeline")
    return ids, global_ids, sigmas


@dataclass
class Decoded:
    """CPU-only draw. Model and VAE work belongs to ``prepare``."""

    sample: Sample
    gt: Tensor
    features: dict[str, Tensor]
    crops: list[ActiveCrop]
    metadata: dict[str, Any]
    plan: Stage2Plan
    seed: str
    requested_ids: tuple[int, ...]
    references: dict[int, tuple[int, ...]]
    info: dict[str, Any]


@dataclass
class Example:
    window: JointInput
    target: Tensor
    context: Tensor
    context_mask: Tensor
    plan: Stage2Plan
    info: dict[str, Any]
    gt: Tensor


@torch.no_grad()
def read_draw(
    sample: Sample,
    cfg: dict,
    plan: Stage2Plan,
    seed: int,
    *,
    validation: bool = False,
) -> Decoded:
    """Read only the union of Active and selected Memory causal RGB intervals."""
    tick = time.perf_counter()
    sample.assert_unchanged()
    if sample.subset not in ("121f", "longvideos"):
        raise ValueError("Unknown Stage 2 source subset")
    draw_seed = f"{cfg['seed']}/{seed}/{sample.subset}/{sample.id}/{int(validation)}"
    metadata = sample_mask(random.Random("mask/" + draw_seed), cfg["spatial_mask"])
    metadata["sample_id"] = sample.id
    read_done = time.perf_counter()
    gt, frames, valid = _read_gt(sample)
    gt_done = time.perf_counter()
    ids, global_ids, sigmas = _plan_values(plan, valid)
    mode = cfg.get("memory", "sparse")
    if mode not in ("sparse", "full"):
        raise ValueError("memory must be 'sparse' or 'full'")
    references = select_memory(global_ids, ids, num_frames=valid, sparse=mode == "sparse")
    requested_ids = tuple(sorted(set(ids).union(*(set(values) for values in references.values()))))
    crops = read_active_crops(
        sample.video,
        metadata,
        requested_ids,
        gt.shape[1],
        fixed_length=sample.subset == "121f",
    )
    if metadata["frames"] != frames:
        raise ValueError(f"{sample.video}: expected {frames} RGB frames, got {metadata['frames']}")
    decoded_done = time.perf_counter()
    features = _read_text(sample)
    cache_done = time.perf_counter()
    dropped = not validation and random.Random("drop/" + draw_seed).random() < float(cfg.get("caption_dropout", 0.0))
    decoded_frames = sum(stop - first for first, stop in metadata["rgb_ranges"])
    x1, y1, x2, y2 = metadata["bbox_latent"]
    info = {
        "subset": sample.subset,
        "id": sample.id,
        "source": sample.source,
        "frames": frames,
        "valid": valid,
        "ids": ids,
        "global_ids": global_ids,
        "sigmas": sigmas,
        "depth": int(plan.depth),
        "step": int(plan.step),
        "state": str(plan.state),
        "entry": bool(plan.entry),
        "birth": tuple(plan.birth),
        "inserted": tuple(bool(plan.entry and birth == plan.depth) for birth in plan.birth),
        "window": tuple(plan.window),
        "memory_mode": mode,
        "reference_count": sum(map(len, references.values())),
        "reference_ids": {str(owner): values for owner, values in references.items()},
        "requested_ids": requested_ids,
        "selected_id_count": len(requested_ids),
        "active_id_count": len(ids),
        "decoded_rgb_frames": metadata.get("decoded_frames", decoded_frames),
        "kept_rgb_frames": decoded_frames,
        "rgb_ranges": tuple(metadata["rgb_ranges"]),
        "bank_box": (y1, x1, y2, x2),
        "canvas_size": (24, 24),
        "mask_type": metadata["mask_type"],
        "generation_ratio": metadata["actual_generation_ratio"],
        "dropped": dropped,
        "mask_s": read_done - tick,
        "decode_s": decoded_done - gt_done,
        "cache_text_s": (gt_done - read_done) + (cache_done - decoded_done),
    }
    return Decoded(sample, gt, features, crops, metadata, plan, draw_seed, requested_ids, references, info)


@torch.no_grad()
def prepare(
    model: LTXVideo,
    decoded: Decoded,
    cfg: dict,
    empty_prompt: tuple[Tensor, Tensor] | None,
    *,
    profile: bool = False,
) -> Example:
    """Encode packed observed RGB and build Active plus Memory input once."""
    tick = timestamp(model.device, profile)
    observed = encode_active_crops(model, decoded.crops, decoded.metadata)
    encoded = timestamp(model.device, profile)
    ids = tuple(decoded.plan.ids)
    if observed.shape[1] != len(decoded.requested_ids):
        raise ValueError("Packed observation count changed during VAE encoding")
    bank = ObservationMemoryBank(
        observed,
        decoded.info["frames"],
        decoded.metadata["fps"],
        decoded.info["canvas_size"],
        decoded.info["bank_box"],
        model.scale_factors,
        storage_device=model.device,
        original_ids=decoded.requested_ids,
        total_frames=decoded.info["valid"],
    )
    memory = build_observation_memory(
        bank,
        int(decoded.plan.depth),
        tuple(decoded.plan.global_ids),
        ids,
        model.device,
        sparse=decoded.info["memory_mode"] == "sparse",
    )
    if tuple(memory.reference_map) != ids or set(memory.frame_indices) - set(decoded.requested_ids):
        raise ValueError("Packed Memory does not match the decoded request")
    if decoded.info["dropped"] and empty_prompt is None:
        raise ValueError("Missing precomputed empty prompt for caption dropout")
    # A fresh process may lazily construct the frozen text connector after RNG restore.
    # Its initialization must not shift later LoRA dropout or depend on a dropped caption.
    with torch.random.fork_rng(devices=[model.device] if model.device.type == "cuda" else []):
        context, context_mask = training_context(
            model,
            decoded.features,
            drop_caption=decoded.info["dropped"],
            empty_prompt=empty_prompt,
        )
    selected = decoded.gt.index_select(1, torch.tensor(ids))
    if not torch.isfinite(selected).all():
        raise ValueError(f"Non-finite Active target in {decoded.sample.id}")
    selected = selected.to(model.device)
    generator = torch.Generator(device=model.device).manual_seed(
        random.Random("epsilon/" + decoded.seed).getrandbits(63)
    )
    noise = sample_noise((1, *selected.shape), generator)
    sigmas = torch.tensor(decoded.plan.sigmas, dtype=torch.float32, device=model.device)
    window, target = training_pair(
        model,
        bank,
        selected,
        ids,
        sigmas,
        noise,
        memory=memory,
        active_only=True,
    )
    finished = timestamp(model.device, profile)
    decoded.info.update(
        original_ids=bank.original_ids,
        memory_ids=memory.frame_indices,
        id_to_offset=bank.id_to_offset,
        memory_ranges={str(key): value for key, value in memory.frame_token_ranges.items()},
        reference_ranges={str(key): value for key, value in memory.reference_map.items()},
        memory_tokens=memory.token_count,
        kernel_sizes=memory.kernel_sizes,
        vae_input_frames=decoded.metadata.get("vae_input_frames"),
        vae_s=encoded - tick,
        packing_s=finished - encoded,
    )
    return Example(window, target, context, context_mask, decoded.plan, decoded.info, decoded.gt)
