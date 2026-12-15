"""Single-clip flow matching adapters. No noise, stage or caption sampling schedule."""

from __future__ import annotations

import torch
from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from torch import Tensor

from models.dit import JointInput, prepare_joint_input
from models.ltx import LTXVideo
from models.observation_memory import ObservationMemoryBank, build_observation_memory
from training.sampling import Stage2Layout


def training_context(
    model: LTXVideo,
    conditions: dict[str, Tensor],
    *,
    drop_caption: bool,
    empty_prompt: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Use a CachedDataset item's connector inputs or a real encoded empty prompt."""
    if drop_caption:
        return model.encode_text("") if empty_prompt is None else empty_prompt
    return model.connect_text({k: v.unsqueeze(0) for k, v in conditions.items()})


def training_pair(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    gt: Tensor,
    layout: tuple[int, ...] | Stage2Layout,
    sigmas: Tensor,
    noise: Tensor,
) -> tuple[JointInput, Tensor]:
    """Select GT [C,T,H,W] and mix caller-provided noise [1,C,K,H,W].

    Plain frame IDs select Stage 1. Stage 2 samples use real clip flanks,
    independent of any hierarchical depth. The bank is always RGB-crop data.
    """
    memory = None
    if isinstance(layout, Stage2Layout):
        ids = layout.indices
        memory = build_observation_memory(
            bank,
            None,
            ids,
            ids,
            noise.device,
            clip_radius=layout.radius,
        )
    else:
        ids = layout
    if gt.shape != (bank.latent.shape[0], bank.latent.shape[1], *bank.canvas_size) or not gt.is_floating_point():
        raise ValueError("Expected a full GT clip aligned to the observation bank")
    if not ids or any(type(i) is not int or not 0 <= i < bank.num_frames for i in ids):
        raise ValueError("Invalid active frame indices")
    if not noise.is_floating_point():
        raise ValueError("Expected floating point noise")
    clean = gt.index_select(1, torch.tensor(ids, device=gt.device)).unsqueeze(0).to(noise)
    if clean.shape != noise.shape or sigmas.shape != (len(ids),):
        raise ValueError("Expected one noise frame and one sigma per active frame")
    # LTX Flexible flow interpolation and velocity, broadcast over space only.
    levels = sigmas.to(device=noise.device, dtype=torch.float32).view(1, 1, -1, 1, 1)
    active = ((1 - levels) * clean + levels * noise).to(noise.dtype)
    window = prepare_joint_input(model, bank, active, ids, sigmas, memory)
    target = model.patchify(noise - clean).to(window.tokens.device)
    return window, target.masked_fill(~window.generation_mask[:, : window.active_count, None], 0)


def joint_loss(window: JointInput, velocity: Tensor, target: Tensor) -> Tensor:
    """Only active generated cells receive direct velocity loss."""
    if velocity.shape != target.shape or target.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only predictions and targets")
    mask = window.generation_mask[:, : window.active_count]
    return compute_modality_loss(velocity.float(), target.float(), mask).mean()
