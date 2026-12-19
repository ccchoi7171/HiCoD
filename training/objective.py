"""Shared text conditioning and generated-token loss for both HiCoD training stages."""

from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from torch import Tensor

from hicod.dit import JointInput
from models.ltx import LTXVideo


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


def joint_loss(window: JointInput, velocity: Tensor, target: Tensor) -> Tensor:
    """Average per-sample FP32 squared-error sums normalized by generated tokens × channels."""
    if velocity.shape != target.shape or target.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only predictions and targets")
    mask = window.generation_mask[:, : window.active_count]
    # Flexible clamps its denominator. An empty target is invalid for HiCoD.
    if not mask.any(dim=1).all():
        raise ValueError("Each sample must contain at least one generated active token")
    return compute_modality_loss(velocity.float(), target.float(), mask).mean()
