"""Compatibility adapter for callers holding a contiguous CachedDataset item."""

import torch
from torch import Tensor

from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo
from training.observation import STRIDE, encode_observations


def prepare_pair(
    model: LTXVideo, item: dict, active_ids: tuple[int, ...], sigmas: Tensor, noise: Tensor
) -> tuple[JointInput, Tensor]:
    """Accept original IDs within the loaded window, including windows after L0."""
    start, stop = item["mask_metadata"]["latent_range"]
    if not active_ids or any(i < start or i >= stop for i in active_ids):
        raise ValueError(f"Expected active IDs within the loaded interval [{start}, {stop})")
    batch = {
        "crops": [item["crop"]],
        "boxes": [item["box"]],
        "mask_metadata": [item["mask_metadata"]],
        "gt": item["gt"][None],
    }
    observed = encode_observations(model, batch)[0]
    take = torch.tensor(active_ids) - start
    gt = item["gt"].index_select(1, take.to(item["gt"].device))
    bank = ObservationMemoryBank(
        observed.index_select(1, take.to(observed.device)),
        1 + (len(active_ids) - 1) * STRIDE,
        item["fps"],
        tuple(gt.shape[-2:]),
        item["box"],
        model.scale_factors,
        model.device,
    )
    return training_pair(model, bank, gt, active_ids, sigmas, noise, active_only=True)
