"""Stage 1 uses active frames from a full 121-frame clip without external memory."""

from torch import Tensor

from hicod.denoising import training_pair
from hicod.dit import JointInput
from models.ltx import LTXVideo
from training.observation import CLIP_LATENTS, encode_bank


def prepare_pair(
    model: LTXVideo, item: dict, active_ids: tuple[int, ...], sigmas: Tensor, noise: Tensor
) -> tuple[JointInput, Tensor]:
    """Use original latent IDs and caller-supplied noise levels for one short clip."""
    if tuple(item["mask_metadata"]["latent_range"]) != (0, CLIP_LATENTS):
        raise ValueError("Stage 1 requires the complete 121-frame clip at L0")
    bank = encode_bank(model, item)
    return training_pair(model, bank, item["gt"], active_ids, sigmas, noise)
