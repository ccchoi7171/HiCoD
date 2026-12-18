# Training and data

## Datasets

Choose `dataset: 121f` or `dataset: longvideos` in [train.yaml](../configs/train.yaml).
Use the same filename stem for each sample in all four directories. Both
splits use 768×768 RGB at 24 fps. The planned dataset contains 20,000 clips
of 121 frames in `121f` and 3,000 variable-length clips in `longvideos`.
The loader also accepts smaller matched sets, including held-out validation data.

| Path | Contents |
| --- | --- |
| `dataset/videos/<split>/<id>.mp4` | RGB source with the same framing and time origin as the GT |
| `dataset/captions/<split>/<id>.json` | Source caption used to produce the text features |
| `cache/videos/<split>/<id>.pt` | GT `latents` [128,T,24,24], `num_frames`, `height`, `width`, `fps` |
| `cache/captions/<split>/<id>.pt` | Pre-connector video and audio prompt features plus binary prompt attention mask |

The loader checks the four ID sets at startup. Training reads text features
from the PT cache and skips parsing the source JSON. Regenerate the matching
caption cache whenever the text changes.

The training canvas side is set by `spatial_mask.canvas_size` in pixels.
The LTX Video VAE downsamples each spatial axis by 32. At 768×768 the
121-frame target is `[128,16,24,24]`, with 576 tokens per latent frame
and 9,216 active tokens for the complete clip. The loader checks the RGB
size, GT tensor and latent metadata against this grid. Use GT encoded
from the matching RGB source. Incompatible spatial caches are rejected.

## Dynamic observation encoding

The `spatial_mask` settings in [train.yaml](../configs/train.yaml) apply to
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

## Baseline LoRA training

```bash
python train.py --config configs/train.yaml
```

[train.yaml](../configs/train.yaml) defaults to five AdamW steps at batch size
one. Edit it for learning rate, weight decay, gradient accumulation, clipping,
workers, interval, seed and output paths. Configure LoRA targets, rank, alpha,
dropout, gradient checkpointing and timestep sampling in [base.yaml](../configs/base.yaml).
Each generated token in a video uses the same sampled sigma. The official
masked flow loss is a temporary baseline. The JSONL log records loss, pre-clip
gradient norm, a LoRA B matrix update, time and CUDA peak allocated memory.
Step timing includes loading each batch, forward, backward and the optimizer.
It excludes model setup, validation and checkpoint writes.
Use `python train.py --help` for per-run overrides.

The latest save writes `outputs/checkpoints/adapter.safetensors` with LTX
adapter keys and LoRA metadata, plus `adapter.pt` for optimizer, step, sample
order and RNG state. Keep the matching pair together for resume. The total
step count includes completed steps. Resume restores the optimizer settings.
For example, continue a five-step run through step ten and measure a fixed
validation batch at step ten.

```bash
python train.py --config configs/train.yaml \
    --resume outputs/checkpoints/adapter.safetensors --steps 10 --validate-every 10
```

Set `validation_root` to a project-relative directory containing the same
`dataset/` and `cache/` layout for held-out validation. When null, validation
uses a training batch for diagnostics. Validation always uses epoch -1 for
its fixed masks and temporal windows. Resume requires the same split, IDs,
mask settings, window, seed, batch size, accumulation and process count. Checkpoints from
the old fixed-observation loader have a different data specification.

## Joint training

The two stage modules prepare one video per call. Both use the same
[denoising equations](../hicod/denoising.py), [DiT](../hicod/dit.py) and
[masked loss](../training/objective.py). Choose active frames, the flow
noise, sigmas, prompt sigma and caption dropout in the calling experiment.
The baseline CLI runs its own single-sigma objective.

### Stage 1

Use a complete 121-frame clip with explicit active latent IDs in the original
0–15 grid. The observation crop supplies the clean context at each selected
time. Stage 1 adds no memory tokens.

```python
from models.ltx import LTXVideo
from training.data import CachedDataset
from training.stage1 import short_clip

model = LTXVideo()
net = model.load_transformer(train_lora=True)
dataset = CachedDataset("121f")
item = dataset.load_clip(epoch, index, draw)
window, target = short_clip.prepare_pair(model, item, active_ids, sigmas, noise)
```

### Stage 2

Start with a fresh model and the Stage 1 LoRA. The shared LTX loader checks
the adapter keys and LoRA configuration. Create a fresh optimizer after loading
these weights. Stage 1 optimizer state, step and random state stay in Stage 1.

```python
from models.ltx import LTXVideo
from training.data import CachedDataset
from training.stage2 import long_clip
from training.stage2.sampling import sample_stage2

model = LTXVideo()
net = long_clip.load_adapter(model, stage1_adapter=stage1_path)
dataset = CachedDataset("longvideos")
layout = sample_stage2(valid_latent_count, rng)
item = dataset.load_clip(epoch, index, draw, layout=layout)
window, target = long_clip.prepare_pair(model, item, layout, sigmas, noise)
```

Pass a seeded `random.Random` and count only complete causal groups for
`valid_latent_count`. The bank starts at L0 and reaches through the right
memory flank. Long prefixes are encoded in bounded chunks with causal overlap.
The layout's half-interval controls memory selection on the original timeline.

For a Stage 2 restart, select `long_clip.load_adapter(model, resume=stage2_path)`
instead. After creating the optimizer, call
`training.trainer.resume(project_path(stage2_path), optimizer, model.device, data_spec)`
with the matching Stage 2 state. The adapter loader requires exactly one source.
The caller supplies the stage-specific data specification and manages the loop.

### Shared prediction and loss

The snippets above assume caller-provided sample indices and tensors.
For K active frames in the requested order, supply sigmas of shape `[K]`
and noise of shape `[1,C,K,H,W]`. The target contains active tokens only.

```python
from hicod.dit import predict_joint
from training.objective import joint_loss, training_context

context, mask = training_context(model, item["conditions"], drop_caption=drop_caption, empty_prompt=empty_prompt)
velocity = predict_joint(model, window, context, mask, prompt_sigma=prompt_sigma)
loss = joint_loss(window, velocity, target)
```

Cache the full `model.encode_text("")` pair for empty prompts. The prompt
AdaLN uses the caller's video-level `prompt_sigma`. Observed cells and memory
tokens never receive direct prediction loss.
