"""Update one active window at caller-selected flow levels, without a generation schedule."""

import torch
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.utils import to_denoised
from torch import Tensor

from models.dit import JointInput
from models.ltx import LTXVideo


@torch.no_grad()
def step_active(model: LTXVideo, window: JointInput, velocity: Tensor, next_sigmas: Tensor) -> Tensor:
    """Run official Euler on each moving frame. Return [1,C,K,H,W] in input order."""
    active = window.tokens[:, : window.active_count]
    if velocity.shape != active.shape or next_sigmas.shape != window.sigmas.shape:
        raise ValueError("Expected active-only velocity and one next sigma per frame")
    levels = torch.stack((window.sigmas, next_sigmas.to(window.sigmas)), dim=-1)
    if not ((levels[:, 1] >= 0) & (levels[:, 1] <= levels[:, 0])).all():
        raise ValueError("Next sigma must be between zero and the current sigma")
    stepper = EulerDiffusionStep()
    updated = []
    for (a, b), schedule in zip(window.active_ranges.values(), levels, strict=True):
        x = active[:, a:b]
        if schedule[0] == schedule[1]:
            updated.append(x)
            continue
        denoised = to_denoised(x, velocity[:, a:b], schedule[0])
        proposal = stepper.step(x, denoised, schedule, 0)
        updated.append(torch.where(window.generation_mask[:, a:b, None], proposal, x))
    return model.unpatchify(torch.cat(updated, dim=1), window.canvas_shape)
