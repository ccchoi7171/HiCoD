"""Official LTX Euler baseline for spatial video outpainting."""

from dataclasses import replace

import torch
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.guiders import MultiModalGuider
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.utils import to_denoised
from ltx_pipelines.utils.helpers import post_process_latent, timesteps_from_mask

from models.ltx import LTXVideo


def denoise_baseline(
    model: LTXVideo,
    observation_latent: torch.Tensor,
    latent_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
    fps: float,
    contexts: torch.Tensor,
    masks: torch.Tensor,
    guider: MultiModalGuider,
    generator: torch.Generator,
    steps: int,
) -> torch.Tensor:
    """Denoise one canvas while restoring clean observation tokens at every step."""
    state = model.spatial_state([observation_latent], [latent_box], canvas_size=canvas_size, fps=fps)
    state = GaussianNoiser(generator)(state)
    observed = state.denoise_mask.tensor == 0
    max_observed_drift = (state.latent - state.clean_latent).abs().masked_fill(~observed, 0).amax()
    latent_shape = torch.Size((1, observation_latent.shape[0], observation_latent.shape[1], *canvas_size))
    sigmas = model.sigmas(steps, model.unpatchify(state.latent, latent_shape))
    stepper = EulerDiffusionStep()

    for step_index, sigma in enumerate(sigmas[:-1]):
        timesteps = timesteps_from_mask(state.denoise_mask.tensor, sigma)
        predictions = []
        for context, mask in zip(contexts.split(1), masks.split(1), strict=True):
            velocity = model(
                state.latent,
                context=context,
                context_mask=mask,
                sigma=sigma,
                timesteps=timesteps,
                positions=state.positions,
                keyframes_mask=state.keyframes_mask,
            )
            if not torch.isfinite(velocity).all():
                raise FloatingPointError(f"Non-finite velocity at denoising step {step_index}")
            predictions.append(to_denoised(state.latent, velocity, timesteps))
        denoised = guider.calculate(
            predictions[0],
            predictions[1] if len(predictions) > 1 else 0.0,
            0.0,
            0.0,
            state.denoise_mask.tensor,
        )
        denoised = post_process_latent(denoised, state.denoise_mask.tensor, state.clean_latent)
        state = replace(state, latent=stepper.step(state.latent, denoised, sigmas, step_index))
        drift = (state.latent - state.clean_latent).abs().masked_fill(~observed, 0).amax()
        max_observed_drift = torch.maximum(max_observed_drift, drift)
        print(f"Euler step {step_index + 1}/{steps}", flush=True)

    observed_drift = max_observed_drift.item()
    if observed_drift != 0:
        raise RuntimeError(f"Observed latent changed during denoising; max drift={observed_drift}")

    return model.unpatchify(state.latent, latent_shape)
