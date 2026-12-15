"""Hierarchical inference on a single global timeline, with windowed velocity prediction."""

from dataclasses import dataclass

import torch
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.guiders import MultiModalGuider
from ltx_core.utils import to_denoised
from torch import Tensor

from models.dit import JointInput, predict_joint, prepare_joint_input
from models.ltx import LTXVideo
from models.observation_memory import ObservationMemoryBank, build_observation_memory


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


@dataclass(frozen=True)
class JointConfig:
    max_active_frames: int
    window_size: int
    window_overlap: int
    insertion_interval: int
    denoising_steps: int
    noise_schedule: str
    blending: str
    prompt_sigma: float

    def __post_init__(self) -> None:
        for key in ("max_active_frames", "window_size", "insertion_interval", "denoising_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.window_size != self.max_active_frames:
            raise ValueError("window_size must equal max_active_frames")
        if type(self.window_overlap) is not int or not 0 <= 2 * self.window_overlap <= self.window_size:
            raise ValueError("Pairwise blending requires integer window_overlap between 0 and half the window size")
        if self.noise_schedule != "linear" or self.blending != "linear_velocity":
            raise ValueError("Expected noise_schedule=linear and blending=linear_velocity")
        if type(self.prompt_sigma) not in (float, int) or not 0 <= self.prompt_sigma <= 1:
            raise ValueError("prompt_sigma must be in [0, 1]")


def initial_depth(num_frames: int, max_active: int) -> int:
    """Smallest D with num_frames <= max_active * 2**D."""
    if num_frames < 1 or max_active < 1:
        raise ValueError("Frame counts must be positive")
    return ((num_frames - 1) // max_active).bit_length()


def linear_sigmas(
    step: int, end_step: int, birth_depths: Tensor, insertion_interval: int, denoising_steps: int
) -> Tensor:
    """Remaining fraction of each active's lifetime. No scheduler shift."""
    lifetimes = birth_depths * insertion_interval + denoising_steps
    return torch.full_like(lifetimes, end_step - step, dtype=torch.float32) / lifetimes


def window_ranges(count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Half-open offsets in the ordered active array. Stop at the first covered tail."""
    if count < 1 or size < 1 or not 0 <= 2 * overlap <= size:
        raise ValueError("Expected positive count, size and 0 <= 2 * overlap <= size")
    windows = []
    for start in range(0, count, size - overlap):
        end = min(start + size, count)
        windows.append((start, end))
        if end == count:
            break
    return windows


def window_weights(start: int, end: int, count: int, overlap: int) -> Tensor:
    """Unnormalized velocity weights. Outer video edges have no fade."""
    weights = torch.ones(end - start, dtype=torch.float32)
    if overlap:
        ramp = torch.arange(1, overlap + 1, dtype=torch.float32) / (overlap + 1)
        if start:
            weights[:overlap] *= ramp
        if end < count:
            weights[-overlap:] *= ramp.flip(0)
    return weights


@torch.inference_mode()
def denoise_joint(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    contexts: Tensor,
    masks: Tensor,
    guider: MultiModalGuider,
    generator: torch.Generator,
    config: JointConfig,
    *,
    stats: dict[str, int] | None = None,
) -> Tensor:
    """Return a chronological [1,C,N,H,W] canvas. Only the DiT is windowed."""
    prompts = list(zip(contexts.split(1), masks.split(1), strict=True))
    if len(prompts) != 1 + int(guider.do_unconditional_generation()):
        raise ValueError("Expected one positive context and a negative context only for CFG")
    count = bank.num_frames
    device = generator.device
    first = initial_depth(count, config.max_active_frames)
    interval, steps = config.insertion_interval, config.denoising_steps
    end_step = first * interval + steps
    window_calls = 0
    channels = bank.latent.shape[0]
    cells = bank.canvas_size[0] * bank.canvas_size[1]
    # Keep integration and blending in FP32. LTX casts model inputs to its configured precision.
    state = torch.empty((1, channels, count, *bank.canvas_size), device=device, dtype=torch.float32)
    births = torch.full((count,), -1, dtype=torch.long)
    y1, x1, y2, x2 = bank.box
    for depth in range(first, -1, -1):
        stride = 1 << depth
        ids = tuple(range(0, count, stride))
        # The odd multiples are exactly the newly activated frames, including any tail.
        new = slice(0, count, stride) if depth == first else slice(stride, count, 2 * stride)
        births[new] = depth
        state[:, :, new].normal_(generator=generator)
        state[0, :, new, y1:y2, x1:x2] = bank.latent[:, new]
        active = state[:, :, ::stride]
        birth_depths = births[::stride]
        k = len(ids)
        # The global active set and all references are immutable until the next insertion.
        windows = []
        weight_sum = torch.zeros(k, dtype=torch.float32)
        for start, stop in window_ranges(k, config.window_size, config.window_overlap):
            weights = window_weights(start, stop, k, config.window_overlap)
            weight_sum[start:stop] += weights
            memory = build_observation_memory(bank, depth, ids, ids[start:stop], device) if depth else None
            windows.append((start, stop, weights.to(device).view(-1, 1, 1), memory))
        if not (weight_sum > 0).all():
            raise RuntimeError("Incomplete active window coverage")
        divisor = weight_sum.to(device).view(-1, 1, 1)
        start_step = (first - depth) * interval
        stop_step = start_step + interval if depth else end_step
        sigmas = linear_sigmas(start_step, end_step, birth_depths, interval, steps)
        for step in range(start_step, stop_step):
            next_sigmas = linear_sigmas(step + 1, end_step, birth_depths, interval, steps)
            full = prepare_joint_input(model, bank, active, ids, sigmas)
            accumulated = state.new_zeros((k, cells, channels))
            for start, stop, weight, memory in windows:
                window = (
                    full
                    if memory is None and stop - start == k
                    else prepare_joint_input(
                        model, bank, active[:, :, start:stop], ids[start:stop], sigmas[start:stop], memory
                    )
                )
                predictions = [
                    predict_joint(model, window, context, mask, prompt_sigma=config.prompt_sigma).float()
                    for context, mask in prompts
                ]
                window_calls += 1
                velocity = guider.calculate(predictions[0], predictions[1] if len(predictions) == 2 else 0.0, 0.0, 0.0)
                if not torch.isfinite(velocity).all():
                    raise FloatingPointError(
                        f"Non-finite velocity at step {step}, depth {depth}, window {start}:{stop}"
                    )
                accumulated[start:stop].addcmul_(velocity.view(stop - start, cells, channels), weight)
            # Every window has read the same snapshot. Integrate each frame only once.
            blended = accumulated.div_(divisor).view(1, k * cells, channels)
            active.copy_(step_active(model, full, blended, next_sigmas))
            if not torch.isfinite(active).all():
                raise FloatingPointError(f"Non-finite Euler result at step {step}, depth {depth}")
            if not torch.equal(active[0, :, :, y1:y2, x1:x2], bank.latent[:, :count:stride].to(device)):
                raise RuntimeError(f"Observation drift at step {step}, depth {depth}")
            sigmas = next_sigmas
            print(f"Joint step {step + 1}/{end_step}, depth {depth}, active {k}, windows {len(windows)}", flush=True)
    if (births < 0).any() or sigmas.count_nonzero():
        raise RuntimeError("Incomplete joint convergence")
    if stats is not None:
        stats.update(
            initial_depth=first,
            depth_zero_denoising_steps=steps,
            global_denoising_steps=end_step,
            window_prediction_calls=window_calls,
            dit_forward_calls=window_calls * len(prompts),
        )
    return state
