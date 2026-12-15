"""Baseline and hierarchical LTX-2.5 video outpainting inference."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.devices import cleanup_accelerator_memory
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
from ltx_core.utils import to_denoised
from ltx_pipelines.utils.helpers import post_process_latent, timesteps_from_mask
from ltx_trainer.media_utils import read_video, save_video

from inference.joint import JointConfig, denoise_joint
from models.ltx import LTXVideo, project_path
from models.ltx import align_frames as _align_frames
from models.observation_memory import ObservationMemoryBank


def _resolve_position(
    value: list[int] | None,
    direction: str,
    *,
    canvas: tuple[int, int],
    observation: tuple[int, int],
) -> tuple[int, int]:
    """Return the observation's pixel-space (x, y) origin."""
    canvas_h, canvas_w = canvas
    obs_h, obs_w = observation
    if obs_h > canvas_h or obs_w > canvas_w:
        raise ValueError("Observation dimensions exceed the target canvas")
    if value is not None:
        if len(value) != 2 or not all(type(item) is int for item in value):
            raise ValueError("observation_position must be [x, y]")
        x, y = value
    elif direction == "right":
        x, y = 0, (canvas_h - obs_h) // 2
    elif direction == "left":
        x, y = canvas_w - obs_w, (canvas_h - obs_h) // 2
    elif direction == "bottom":
        x, y = (canvas_w - obs_w) // 2, 0
    elif direction == "top":
        x, y = (canvas_w - obs_w) // 2, canvas_h - obs_h
    elif direction == "center":
        x, y = (canvas_w - obs_w) // 2, (canvas_h - obs_h) // 2
    else:
        raise ValueError(f"Unsupported outpaint direction: {direction}")
    if x < 0 or y < 0 or x + obs_w > canvas_w or y + obs_h > canvas_h:
        raise ValueError("Observation position lies outside the target canvas")
    return x, y


def _validate_spatial_alignment(
    *,
    canvas: tuple[int, int],
    observation: tuple[int, int],
    position: tuple[int, int],
    scale: tuple[int, int],
) -> None:
    values = (*canvas, *observation, *position)
    labels = ("canvas height", "canvas width", "observation height", "observation width", "x", "y")
    height_scale, width_scale = scale
    divisors = (height_scale, width_scale, height_scale, width_scale, width_scale, height_scale)
    invalid = [name for name, value, divisor in zip(labels, values, divisors, strict=True) if value % divisor]
    if invalid:
        raise ValueError(f"Values must align to the VAE spatial grid: {', '.join(invalid)}")


def _denoise_baseline(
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


@torch.inference_mode()
def run(
    config: dict[str, Any], *, input_path: Path, checkpoint: Path | None, output_path: Path
) -> dict[str, Any]:
    started = time.perf_counter()
    pipeline = config.get("pipeline", "baseline")
    if pipeline not in ("baseline", "hierarchical"):
        raise ValueError("pipeline must be baseline or hierarchical")
    joint = JointConfig(**config["hierarchical"]) if pipeline == "hierarchical" else None
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seed = int(config["seed"])
    model = LTXVideo(config["base_config"], device=device, precision=config.get("precision")).eval()
    scale = model.scale_factors

    requested_frames = config.get("frames")
    if requested_frames is not None and requested_frames < 1:
        raise ValueError("frames must be positive or null")
    source, source_fps = read_video(input_path, max_frames=requested_frames)
    source_frames = source.shape[0]
    source_size = list(source.shape[-2:])
    if requested_frames is not None and source_frames < requested_frames:
        raise ValueError(f"Input has {source_frames} frames, fewer than requested {requested_frames}")
    observation, frame_adjustment = _align_frames(source, scale.time, config["frame_alignment"])
    del source
    fps = float(source_fps if config.get("fps") is None else config["fps"])
    if not fps.is_integer() or fps <= 0:
        raise ValueError("The official MP4 writer requires an integer FPS; set fps explicitly")
    canvas = (int(config["canvas_height"]), int(config["canvas_width"]))

    observation_size = config.get("observation_size")
    if observation_size is not None:
        if len(observation_size) != 2:
            raise ValueError("observation_size must be [height, width]")
        observation = F.interpolate(
            observation, size=tuple(observation_size), mode="bilinear", align_corners=False
        )
    obs_h, obs_w = observation.shape[-2:]
    position = _resolve_position(
        config.get("observation_position"),
        config["outpaint_direction"],
        canvas=canvas,
        observation=(obs_h, obs_w),
    )
    _validate_spatial_alignment(
        canvas=canvas,
        observation=(obs_h, obs_w),
        position=position,
        scale=(scale.height, scale.width),
    )
    x, y = position
    latent_box = (
        y // scale.height,
        x // scale.width,
        (y + obs_h) // scale.height,
        (x + obs_w) // scale.width,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    # The observation is encoded on its own RGB crop. No GT canvas is constructed.
    observation_rgb = observation.permute(1, 0, 2, 3).unsqueeze(0).mul(2).sub(1)
    # Use one causal VAE timeline with LTX's overlapping temporal tiles, independent of DiT windows.
    # The pinned 2.5 diffusion decoder requires at least 40 RGB frames of temporal overlap.
    temporal = DimensionSizeConfig(tile_size=128, overlap=40)
    tiling = TileSizeConfig(frames=temporal) if joint and len(observation) > temporal.tile_size else None
    observation_latent = model.encode_video(observation_rgb, tiling_config=tiling)[0]
    if not torch.isfinite(observation_latent).all():
        raise FloatingPointError("VAE encoder produced non-finite observation latents")
    del observation_rgb
    print(f"Encoded {source_frames} frames to observation {tuple(observation_latent.shape)}", flush=True)
    guider = MultiModalGuider(MultiModalGuiderParams(cfg_scale=float(config["guidance_scale"])))
    prompts = [config["prompt"]]
    if guider.do_unconditional_generation():
        prompts.append(config.get("negative_prompt", ""))
    contexts, masks = model.encode_text(prompts)
    model.release_auxiliaries()
    print("Encoded text and released auxiliary weights", flush=True)

    canvas_size = (canvas[0] // scale.height, canvas[1] // scale.width)
    root = project_path(".")
    checkpoint_value = None if checkpoint is None else checkpoint.relative_to(root)
    model.load_transformer(adapter_path=checkpoint_value)
    counts: dict[str, int] = {}
    if joint is None:
        steps = int(config["denoising_steps"])
        generated_latent = _denoise_baseline(
            model, observation_latent, latent_box, canvas_size, fps, contexts, masks, guider, generator, steps
        )
    else:
        bank = ObservationMemoryBank(
            observation_latent,
            min(source_frames, len(observation)),
            fps,
            canvas_size,
            latent_box,
            scale_factors=scale,
            storage_device=device,
        )
        steps = joint.denoising_steps
        generated_latent = denoise_joint(model, bank, contexts, masks, guider, generator, joint, stats=counts)
    y1, x1, y2, x2 = latent_box
    observed_drift = (generated_latent[0, :, :, y1:y2, x1:x2] - observation_latent).abs().amax().item()
    model.transformer = None
    cleanup_accelerator_memory(device)
    decoded = model.decode_video(generated_latent, generator=generator, tiling_config=tiling)[0].float().cpu()
    if decoded.shape != (3, len(observation), *canvas):
        raise RuntimeError(f"Unexpected decoded video shape {tuple(decoded.shape)}")
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("VAE decoder produced non-finite pixels")
    result = decoded.add(1).div(2).clamp(0, 1)
    if config.get("composite_observation_rgb", False):
        result[:, :, y : y + obs_h, x : x + obs_w] = observation.permute(1, 0, 2, 3)
    if frame_adjustment > 0:
        result = result[:, :source_frames]
    save_video(result, output_path, fps=fps, video_format="CFHW")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    else:
        peak_gib = 0.0
    elapsed = time.perf_counter() - started
    effective_config = {
        **config,
        "input": str(input_path.relative_to(root)),
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(root)),
        "output": str(output_path.relative_to(root)),
    }
    settings = {
        "input": str(input_path.relative_to(root)),
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(root)),
        "output": str(output_path.relative_to(root)),
        "source_frames": source_frames,
        "source_size": source_size,
        "processed_frames": int(observation.shape[0]),
        "saved_frames": int(result.shape[1]),
        "frame_adjustment": frame_adjustment,
        "source_fps": source_fps,
        "output_fps": fps,
        "observation_size": [obs_h, obs_w],
        "observation_position": [x, y],
        "canvas_size": list(canvas),
        "latent_box_yxyx": list(latent_box),
        "seed": seed,
        "denoising_steps": steps,
        "guidance_scale": float(config["guidance_scale"]),
        "max_observed_latent_drift": observed_drift,
        **counts,
        "pipeline": pipeline,
        "elapsed_seconds": elapsed,
        "peak_memory_gib": peak_gib,
        "effective_config": effective_config,
    }
    settings_path = output_path.with_suffix(".yaml")
    settings_path.write_text(yaml.safe_dump(settings, sort_keys=False))
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--pipeline", choices=("baseline", "hierarchical"))
    for key in ("input", "checkpoint", "output", "prompt", "negative-prompt", "device", "outpaint-direction"):
        parser.add_argument("--" + key)
    for key in ("frames", "fps", "canvas-width", "canvas-height", "seed", "denoising-steps"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--observation-position", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--observation-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    args = vars(parser.parse_args())
    config = yaml.safe_load(project_path(args.pop("config")).read_text())
    if (args["pipeline"] or config.get("pipeline")) == "hierarchical" and args["denoising_steps"] is not None:
        config["hierarchical"]["denoising_steps"] = args.pop("denoising_steps")
    config.update({key: value for key, value in args.items() if value is not None})
    if not config.get("input"):
        parser.error("Set input in the config or pass --input with a project-relative video path")
    input_path = project_path(config["input"])
    checkpoint_value = config.get("checkpoint")
    checkpoint = None if checkpoint_value is None else project_path(checkpoint_value)
    output_path = project_path(config["output"])
    if output_path.suffix.lower() != ".mp4" or output_path == input_path:
        raise ValueError("Choose an MP4 output path distinct from the input")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = run(config, input_path=input_path, checkpoint=checkpoint, output_path=output_path)
    print(yaml.safe_dump(settings, sort_keys=False), end="")


if __name__ == "__main__":
    main()
