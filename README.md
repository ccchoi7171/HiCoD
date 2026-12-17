# HiCoD

HiCoD is a video outpainting research project built on LTX-2.5 22B Dev.
[LTXVideo](models/ltx.py) provides the shared video backbone. The baseline
trains video-only LoRA adapters and extends an observed RGB clip on a larger canvas.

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

Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Development guidelines and paths

All project paths in code, YAML, CLI arguments and saved settings are relative
to the HiCoD repository root. Use `models.ltx.project_path` for resolution.
Do not use the process working directory, absolute paths, paths escaping the
root or another research checkout. Run the examples from the repository root.
To launch elsewhere, first make the checkout importable, for example by running
`export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` from the root before
changing directories. Moving the whole project preserves the configured paths.

Keep tests and temporary experiments outside HiCoD. Git excludes local model
weights, original media in `dataset/`, the training cache, inference inputs,
checkpoints, logs and generated media. Use the pinned LTX packages without
modifying their source.

## Training

Choose `dataset: 121f` or `dataset: longvideos` in [train.yaml](configs/train.yaml).
The loader requires exactly matching IDs for the three project-relative paths
below. Both splits use 768×768 RGB at 24 fps. The first has 121 frames per
video and the second accepts variable durations.

| Path | Contents |
| --- | --- |
| `dataset/<split>/<id>.mp4` | RGB source with the same framing and time origin as the GT |
| `cache/<split>/latents/<id>.pt` | GT `latents` [128,T,24,24], `num_frames`, `height`, `width`, `fps` |
| `cache/<split>/conditions/<id>.pt` | Pre-connector video and audio prompt features plus binary prompt attention mask |

The training canvas side is set by `spatial_mask.canvas_size` in pixels.
The LTX Video VAE downsamples each spatial axis by 32. At 768×768 the
121-frame target is `[128,16,24,24]`, with 576 tokens per latent frame
and 9,216 active tokens for the complete clip. The loader checks the RGB
size, GT tensor and latent metadata against this grid. Use GT encoded
from the matching RGB source. Incompatible spatial caches are rejected.

The `spatial_mask` settings in [train.yaml](configs/train.yaml) apply to
both stages. Directions describe the generated sides of the canvas.

| Generated sides | Probability per type | Symmetric draws |
| --- | ---: | ---: |
| Left, Right, Top, Bottom | 10% | — |
| Top-Left, Top-Right, Bottom-Left, Bottom-Right | 5% | — |
| Left-Right, Top-Bottom | 15% | 50% |
| All Directions | 10% | 75% |

Each training visit samples the mask type, then a uniform generated area
target. The ten single and two-sided types use 30–75% with at least 32 px
per selected side. All Directions uses 50–75% with at least 64 px on
each of the four sides. The sampler chooses the nearest feasible area
on the 24×24 grid, keeping the actual ratio within the type's range.
A single observed rectangle spans all active and memory frames.

Opposing margins in symmetric draws differ by
at most one cell per axis. Asymmetric draws independently target 30–70% of
each paired axis's total extension for its left or top margin. Both shares
remain in range and at least one paired axis differs by more than one cell.
At equal area, paired sides minimize the summed absolute split errors.
The sampler breaks ties randomly. The boolean `generation_mask` is true
outside the observation box, with shape [24,24] per sample.

The training sampler keys each mask by seed, split, epoch, sample ID and
global draw position so that worker prefetch and distributed padding preserve
replay on resume. Direct dataset reads advance a local counter.
The loader converts exclusive xyxy boxes to internal yxyx bounds. Workers
return only the observed RGB crop alongside the cached targets and text.
The main process reuses the frozen VAE to encode each crop independently.
Observation latents and mask metadata stay in memory.

The baseline samples up to `long_window` latent frames per long video
(default 16). In a mixed-length batch the shortest valid clip sets the length.
A partial final group is excluded. The loader seeks to the causal history
(up to 27 preceding latent intervals for the pinned encoder) and drops those
outputs after encoding. The original latent IDs determine position bounds
and the L0 flag. Memory-mapped long GT records require PyTorch's zip format.
Use a common text length within a batch.

```bash
python -m training.train --config configs/train.yaml
```

[train.yaml](configs/train.yaml) defaults to five AdamW steps at batch size
one. Edit it for learning rate, weight decay, gradient accumulation, clipping,
workers, interval, seed and output paths. Configure LoRA targets, rank, alpha,
dropout, gradient checkpointing and timestep sampling in [base.yaml](configs/base.yaml).
Each generated token in a video uses the same sampled sigma. The official
masked flow loss is a temporary baseline. The JSONL log records loss, pre-clip
gradient norm, a LoRA B matrix update, time and CUDA peak allocated memory.
Step timing includes loading each batch, forward, backward and the optimizer.
It excludes model setup, validation and checkpoint writes.
Use `python -m training.train --help` for per-run overrides.

The latest save writes `outputs/checkpoints/adapter.safetensors` with LTX
adapter keys and LoRA metadata, plus `adapter.pt` for optimizer, step, sample
order and RNG state. Keep the matching pair together for resume. The total
step count includes completed steps. Resume restores the optimizer settings.
For example, continue a five-step run through step ten and measure a fixed
validation batch at step ten.

```bash
python -m training.train --config configs/train.yaml \
    --resume outputs/checkpoints/adapter.safetensors --steps 10 --validate-every 10
```

Set `validation_root` to a project-relative directory containing the same
`dataset/` and `cache/` layout for held-out validation. When null, validation
uses a training batch for diagnostics. Validation always uses epoch -1 for
its fixed masks and temporal windows. Resume requires the same split, IDs,
mask settings, window, seed, batch size, accumulation and process count. Checkpoints from
the old fixed-observation loader have a different data specification.

## Inference

Supply your own video in `inputs/` and set the prompt in YAML or with
`--prompt`. The example assumes you have trained an adapter. Omit
`--checkpoint` to use the base model with the default configuration.

```bash
python -m inference.infer --config configs/inference.yaml \
    --input inputs/sample.mp4 \
    --checkpoint outputs/checkpoints/adapter.safetensors \
    --output outputs/sample_outpaint.mp4
```

[inference.yaml](configs/inference.yaml) controls the prompt, negative prompt,
guidance, steps, output FPS and seed. See `python -m inference.infer --help`
for per-run overrides. FPS sets playback speed and temporal positions without
resampling. Set it to `null` to retain an integer source rate. For fractional
input rates choose an integer output FPS for the LTX MP4 writer.
Set `checkpoint: null` to run the base
model without an adapter. Only RGB input is needed. The default resizes the
observation to 1024×576 and extends it to the right on a 1280×576 canvas.
Set `observation_size` to `null` to keep the source size or specify
`[height, width]`. Set `outpaint_direction` to `right`, `left`, `top`,
`bottom` or `center`. An explicit `observation_position: [x, y]` overrides
the direction. The dimensions and origin must align with the VAE grid (32 px).

With `frames: null` the full clip is processed in a single denoising sequence.
A positive frame count selects a prefix. The causal VAE requires 1 + 8k frames.
The default `pad` mode repeats the last frame only as needed and removes the
padding after decoding. The `trim` option drops the unaligned tail.
The YAML file next to the MP4 records the frame adjustment and run settings.
The default `baseline` processes the entire spatiotemporal grid in each forward pass.

The sampler restores clean observed tokens at each step. VAE decoding can
still change pixels. Enable `composite_observation_rgb` to paste the observed
RGB frames after decoding and before lossy MP4 encoding. Output is video-only.

### Hierarchical inference

```bash
python -m inference.infer --config configs/inference.yaml --pipeline hierarchical \
    --input inputs/sample.mp4 --output outputs/hicod.mp4
```

This uses the same RGB input, optional LoRA checkpoint, prompt and CFG options.
An empty prompt uses the text encoder's empty-string embedding. Configure
`hierarchical` in the same YAML. Keep `max_active_frames` equal to
`window_size` (16 by default). The stride is the window size minus
`window_overlap` (4). Pairwise blending allows overlap from zero to half
the window size.

Starting at the smallest depth D that fits one window, the sampler halves
the temporal stride every S steps (`insertion_interval`, default 8). Each
new frame starts from Gaussian noise outside the observation. Its sigma
decreases linearly to zero at global step D × S + T. The hierarchical
`denoising_steps` sets T (default 30). The CLI override `--denoising-steps`
applies to the selected pipeline. The provisional `prompt_sigma` (0.5)
only controls text AdaLN.

All windows read the same state. Their velocities are blended linearly in
FP32 before one Euler update per active frame. The DiT runs in BF16 by
default. For clips longer than 128 aligned frames, the LTX VAE uses
overlapping temporal tiles on the full video timeline. Global latent state
and RGB buffers still grow with clip length. The output YAML reports global
steps, window predictions and DiT forward calls including CFG separately.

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
entry in the adapter below. The training loader constructs masks from boxes.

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
Each box spans all supplied frames. [CachedDataset](training/data.py)
generates the boxes and [encode_observations](training/data.py) supplies the crop latents.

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

## Joint video DiT

The baseline commands above are unchanged. The joint API processes one video
window at a time. For Stage 1, use a `121f` item and a tuple of active
indices as `layout`. For Stage 2, supply a `Stage2Layout` sampled for the
video's complete valid latent groups. The joint bank uses original indices
starting at L0. The loader reads the prefix through the right memory flank
and encodes it in bounded chunks with causal overlap. This prefix can be
longer than a baseline window. Use one item per joint input.

```python
from models.dit import predict_joint
from models.observation_memory import ObservationMemoryBank
from training.data import collate_samples, encode_observations
from training.joint import joint_loss, training_context, training_pair
from training.sampling import Stage2Layout

item = dataset.load_clip(epoch, index, layout=layout if isinstance(layout, Stage2Layout) else None)
crop = encode_observations(model, collate_samples([item]))[0]
bank = ObservationMemoryBank(
    crop, item["rgb_frames"], item["fps"], tuple(item["gt"].shape[-2:]), item["box"], storage_device=crop.device
)
context, mask = training_context(model, item["conditions"], drop_caption=drop_caption, empty_prompt=empty_prompt)
window, target = training_pair(model, bank, item["gt"], layout, sigmas, noise)
velocity = predict_joint(model, window, context, mask, prompt_sigma=prompt_sigma)
loss = joint_loss(window, velocity, target)
```

Supply flow sigmas `[K]` and noise `[1,C,K,H,W]` in active input order.
The prompt AdaLN needs one explicit video-level `prompt_sigma`. The caller
chooses this value for both training and inference. Cache the full
`model.encode_text("")` pair for dropout or caption-free prediction.
Call `model.load_transformer(train_lora=True)` before training.

For inference, pass the current canvas, active IDs, sigmas and optional
`build_observation_memory` result to `models.dit.prepare_joint_input`.
Use the full video's global active IDs for memory selection. Use the same
`predict_joint` and pass its active-only velocity to
`inference.joint.step_active(model, window, velocity, next_sigmas)`.
The returned canvas preserves observations and input order.

Active pairs use chronological ranks on the LTX time grid. Only L0 gets
the one-frame cell. Memory edges use original seconds and canvas pixels.
Each memory frame directly attends to its linked actives and its own tokens.
The default `sdpa` backend normalizes all permitted keys together.
Use `backend="reference"` only for small dense comparisons with memory.
Empty windows of memory use the native LTX self-attention path.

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
