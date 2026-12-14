# HiCoD

HiCoD is a video outpainting research project built on LTX-2.5 22B Dev.
[LTXVideo](models/ltx.py) provides the shared video backbone. Training and
sampling pipelines are pending.

## Model setup

[configs/base.yaml](configs/base.yaml) defines the model revision, BF16 precision,
CUDA device, patch size and paths relative to the repository root.
Use an isolated Python 3.12 environment with a compatible PyTorch build.
[requirements.txt](requirements.txt) pins `ltx-core`, `ltx-trainer` and
`ltx-pipelines` (all version 1.6.3) to Lightricks/LTX-2 commit
[`c3a7efb18256cba2d76cc32f5b47811d7c9ad642`](https://github.com/Lightricks/LTX-2/tree/c3a7efb18256cba2d76cc32f5b47811d7c9ad642).
The model revision in YAML identifies the separate weights release.

Use the following files from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442).
Place all three files directly in `models/` and keep their original filenames.

| Component | Source path |
| --- | --- |
| Transformer | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` |
| Video VAE | `vae/ltx-2.5-video-vae-bf16.safetensors` |
| Gemma 4 12B with projection | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |

## Video model

Import `LTXVideo` from `models.ltx` at the repository root. Components load on
first use. The default is the unmodified video-only Dev model. Choose any
adapters before the first Transformer call and before collecting parameters.
The Transformer follows PyTorch train/eval and gradient modes. The VAE and
text encoder are frozen. Call `model.release_auxiliaries()` after encoding to
free their weights before loading the Transformer. Use `model.cpu()` to offload
all resident modules.

```python
from models.ltx import LTXVideo

model = LTXVideo()
context, mask = model.encode_text(prompts)
latent = model.encode_video(rgb)
model.release_auxiliaries()

positions, keyframes = model.positions(latent, fps)
velocity = model(
    model.patchify(latent),
    sigma=sigma,
    positions=positions,
    keyframes_mask=keyframes,
    context=context,
    context_mask=mask,
)
velocity_grid = model.unpatchify(velocity, latent.shape)
```

- `rgb` is floating RGB in [-1, 1] with shape [B, 3, F, H, W]. The VAE
  returns [B, C, T, h, w]. Use `decode_video(latent, generator=...)` for
  continuous latent grids.
- `positions(latent, fps, frame_ids=...)` accepts original latent indices
  [T] or [B, T] in the same order as the supplied frames. Bounds use seconds
  and pixels. Forward also accepts explicit [B, 3, N, 2] bounds with independent
  time, height and width intervals and [B, N, 1] keyframe flags. LTX applies
  3D RoPE internally.
- `sigma` is scalar or [B]. Optional `timesteps` accepts [B, N], [B, N, 1]
  or LTX `TokenTimesteps`. Omit it to use each sample's sigma for every token.
  Pass unscaled values. `sigmas(steps, latent)` uses the LTX-2 scheduler.
- Git excludes local weights, datasets, caches, checkpoints and outputs.

## Official outpainting interfaces

`model.pipeline_paths` exposes the three component paths as a split
`ltx-pipelines` ModelPaths object. `model.strategy_config` combines them with
the model-side settings from [video_outpainting_lora.yaml][preset] and returns
a validated `FlexibleStrategyConfig`. HiCoD uses the per-sample `mask`
condition with probability 1. The `mask_dir` value names an in-memory batch
entry in the adapter below. No dataset root or mask files are required.

Choose one of these calls on a fresh model.

```python
# Attach a new trainable adapter to the frozen video Transformer.
net = LTXVideo().load_transformer(train_lora=True)
```

```python
# Apply an explicitly supplied trainer checkpoint when building the model.
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps

adapter = LoraPathStrengthAndSDOps(adapter_path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)
model = LTXVideo().eval()
net = model.load_transformer(loras=(adapter,))
```

Both calls return the native Transformer or its PEFT wrapper, callable with
`video=modality, audio=None, perturbations=None`. Use that inner module for
trainer checkpoints so the keys keep the official `diffusion_model.` prefix.
HiCoD reuses the pinned [FlexibleStrategy][strategy] method `_setup_lora`
for injection. Check this private method when upgrading LTX. The preset uses
rank and alpha 32, zero dropout and eight video attention projections.
Fusion uses the supplied strength directly. Account for alpha/rank when
applying a checkpoint trained with a different ratio.

## Spatial observation conditioning

Supply one independently encoded RGB crop latent `[C,T,h,w]` and one
observed box per sample, in batch order. Boxes are half-open
`(y1, x1, y2, x2)` integer coordinates on the full **latent** grid.
Each box spans all supplied frames. This is an in-memory interface. A
future cache reader will map metadata to these arguments.

```python
sample = model.spatial_training_sample(
    gt, observations, boxes, fps=fps, context=context,
    context_mask=mask, timestep_sampler=timestep_sampler,
)
video = sample.modality
```

`gt` has shape `[B,C,T,H,W]`. HiCoD replaces the observed cells in a
private copy before calling [Flexible training][conditioning]
`process_modality`. This ensures that LTX restores clean tokens from the
independently encoded crops. Use post-connector text features, as returned
by `encode_text()`. Pass the caller's LTX timestep sampler. Use
`compute_modality_loss(pred, sample.targets, sample.loss_mask)` from the
same module for generated tokens only.

```python
from ltx_pipelines.utils.helpers import post_process_latent, timesteps_from_mask

state = model.spatial_state(observations, boxes, canvas_size=(H, W), fps=fps)
denoise = state.denoise_mask.tensor
timesteps = timesteps_from_mask(denoise, sigma)
# For a proposed token update [B,N,C], restore every observed token.
updated = post_process_latent(candidate, denoise, state.clean_latent)
```

`spatial_state` needs no GT. It returns an LTX `LatentState` with zeros in
the generation region, ready for `ltx_core.components.noisers.GaussianNoiser`.
The denoising mask is 1 for generated tokens and 0 for observations.
Both paths keep observed tokens at timestep zero and use a single full-canvas
sequence with original positions and unrestricted self-attention.

## Conditioning references

- The upstream `spatial_crop` example defines one rectangle in pixels.
  HiCoD builds the equivalent mask for each sample with the video patchifier.
- The [In-Outpainting IC-LoRA][card] uses LTX-2.3, reference video and a
  binary mask. The generic [IC-LoRA pipeline][ic] prepares reference tokens
  and optional attention strengths through [iclora_utils.py][helpers].
  Its distilled stages and pretrained adapters are reference material only.

[preset]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/configs/video_outpainting_lora.yaml
[strategy]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/training_strategies/flexible/strategy.py
[conditioning]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/training_strategies/flexible/conditioning.py
[card]: https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting
[ic]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/ic_lora.py
[helpers]: https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/iclora_utils.py
