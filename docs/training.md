# Training and data

## Datasets

The baseline selects `dataset: 121f` or `dataset: longvideos` in [train.yaml](../configs/train.yaml).
[Stage 1](#stage-1) uses both subsets in [stage1.yaml](../configs/stage1.yaml).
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

The loaders check the four ID sets at startup and read pre-connector text
features from the PT cache. Stage 1 also checks the source caption on each visit. Regenerate the matching
caption cache whenever the text changes.

The training canvas side is set by `spatial_mask.canvas_size` in pixels.
The LTX Video VAE downsamples each spatial axis by 32. At 768×768 the
121-frame target is `[128,16,24,24]`, with 576 tokens per latent frame
and 9,216 active tokens for the complete clip. The loader checks the RGB
size, GT tensor and latent metadata against this grid. Use GT encoded
from the matching RGB source. Incompatible spatial caches are rejected.

## Dynamic observation encoding

The shared sampler uses the `spatial_mask` section of the selected configuration. Directions describe the generated sides of the canvas.

| Generated sides | Probability per type | Symmetric draws |
| --- | ---: | ---: |
| Left, Right, Top, Bottom | 10% | — |
| Top-Left, Top-Right, Bottom-Left, Bottom-Right | 5% | — |
| Left-Right, Top-Bottom | 15% | 50% |
| All Directions | 10% | 75% |

Each training visit samples the mask type, then a uniform generated area
target. In the baseline, the ten single and two-sided types use 30–75% with at least 32 px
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

The baseline sampler keys each mask by seed, split, epoch, sample ID and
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
[masked loss](../training/objective.py). Stage 1 supplies its own sampling policy.
The baseline CLI runs its own single-sigma objective.

### Stage 1

Use [stage1.yaml](../configs/stage1.yaml) for dataset roots, the split,
sampling and optimization. The [base preset](../configs/base.yaml) owns the
backbone, rank-32 LoRA on self- and cross-attention Q/K/V/output projections,
and gradient checkpointing. All paths are relative to the project root.

#### Preflight and splits

```bash
python train.py --stage stage1 --config configs/stage1.yaml --check-data
python train.py --stage stage1 --simulate 35000
python train.py --stage stage1 --simulate 35000 --long-repeats 5 --active-count 4
python train.py --stage stage1 --dry-run
python train.py --stage stage1 --validate --validation-limit 1 --diagnose --inference-steps 2
```

The first command inventories names and file status, then checks payloads for
up to five fixed samples per subset plus known Long length boundaries, an
aligned example and a 2,880-frame example when available. The payload check
tests GT, caption, condition, video metadata and the first decoded RGB frame.
Training checks each selected item as it reads it. The simulator cycles
through representative lengths, including the observed extremes. Both checks
run without model weights. A dry run checks one training sample per available
subset by default, runs backward, clears gradients and exits without creating
an optimizer. Verification does not write experiment files.

During migration, add `--allow-partial` to a check, dry run or validation
to restrict inputs to complete quartets. Add `--staging` to explicitly
read the separate preparation tree. For fast partial verification,
repeat `--sample SUBSET/ID` to check only the named files against the full
catalog. Dry runs and validation require train and validation IDs respectively.
The content audit excludes test IDs. Training rejects all
three switches. The default expects 20,000 Short and 3,000 Long IDs.

The read-only JSONL `data.manifest` lists the complete population in advance.
It supplies split, sample ID, source, frame count and available hashes. Its
media paths do not choose training files. Keep this catalog available or
configure an equivalent project-relative copy. The optional `data.groups`
JSONL accepts `subset`, `id`, `group` and an optional `source` per override.
Group ID and exact hash matches join related samples across subsets before
splitting. The catalog's OpenVidHD and Sekai2 IDs include the source prefix.
SpatialVID-HQ UUIDs only identify clips. Exact hashes cannot identify every
other clip from the same source. Supply the missing group IDs when available.

The fixed seed selects about 1% per source for validation. To use an existing
holdout, set `validation_ids` or `test_ids` to a text file containing one
`subset/id` per line. Entire groups follow each holdout ID. Test data stays
out of training and validation. The current separate legacy RGB holdouts lack
the other three artifacts. Use the 768px split for comparable FM scores.
Without a manifest, source grouping has less information and a stable hash
threshold approximates the validation fraction.

#### One draw

1. The [runner](../training/stage1/runner.py) shuffles one draw per Short and
   `long_repeats` per Long original. Every random stream depends on the seed,
   epoch, subset, ID and repeat. The default uses K=2. For 2 ≤ K ≤ 16 and
   T=1+floor((F−1)/8), sample a constant integer stride up to
   floor((T−1)/(K−1)), then a uniform feasible start. Short uses uniform
   strides. Long uses mass proportional to 1/stride from `long_min_stride`
   (16 initially, 1 for full support). An empty preferred range falls back
   to the full range and increments a counter. Repeats stratify the CDF.
2. One mask spans all K frames. Each type targets a uniform 25–75% generated
   area and rounds to the nearest feasible 32px grid area in that interval.
   The inherited 64px four-sided minimum raises the attainable lower bound
   to 30.56% for symmetric and 37.5% for asymmetric draws.
3. [Active preparation](../training/stage1/active.py) memory-maps BF16 GT and
   gathers original latent IDs. It crops the observed RGB before frozen VAE
   encoding. Overlapping intervals share decoding. Disjoint intervals retain
   up to 27 preceding latent periods of causal history each. The encoder
   discards warm-up outputs and incomplete end groups. A 2,880-frame RGB
   clip contributes 360 latents through RGB frame 2,872, zero-based.
4. The packed bank stores only the K observations. The active canvas keeps
   the original box and L0 flags. Active RoPE uses time ranks, beginning at
   one if L0 is absent. Physical stride is not a model input. Stage 1 adds
   no external memory or reference map.
5. One mode is drawn per sample. Independent (60%) draws one sigma per
   active, Same (20%) shares one, Pure (20%) sets one uniformly chosen sigma
   to 1 and draws the rest independently. Uniform draws are on the open
   FP32 grid j/2²⁴. All epsilon elements are independent standard normals.
   Pure models the insertion instant only.
6. On generated cells, `z = (1 − sigma) * GT + sigma * epsilon` and
   `target = epsilon − GT` use FP32. Observed cells take the RGB-derived
   encoding and timestep zero. A single joint forward uses a compact FP32
   timestep table, indexed per token. LTX multiplies it by 1,000 before
   AdaLN. Text uses the hierarchical prompt sigma 0.5. The frozen connector
   consumes the cached mask including left padding. An empty prompt is
   encoded once before loading the DiT when dropout is enabled.
7. The pinned Flexible loss is the sum of squared velocity errors over
   generated tokens divided by their count times 128 channels, averaged
   over samples. No extra scheduler weighting or padding is applied.
   Samples without generated tokens are invalid.

#### Training, resume and evaluation

After the preflight passes, start a new run in an empty directory under
`outputs/`. The following commands perform real updates.

```bash
python train.py --stage stage1 --config configs/stage1.yaml
python train.py --stage stage1 --resume outputs/stage1/last.safetensors --epochs 5
# Separate five-repeat comparison
python train.py --stage stage1 --long-repeats 5 --output-dir outputs/stage1-r5
```

Initial choices are one BF16 device, caption dropout 0.1, AdamW with constant
learning rate 1e-4, weight decay 0.01, norm clipping 1.0, four microbatches
per update and three epochs. A microbatch is one joint example. One CPU
worker can load and decode the next draw during GPU work within a group.
Set `cpu_prefetch: false` to reduce peak host memory. Read and decode
times can overlap the preceding VAE and DiT work. Average
the last partial group over its actual size. Each epoch takes
`ceil((N_short_train + long_repeats * N_long_train) / accumulation)` updates.
Five epochs require an explicit extension. The default evaluates four times
per epoch and records best and last. Optional early stopping monitors
`loss` with patience counted in validation events.

Keep each `best` or `last` adapter with its matching `.pt` to resume. The state
contains AdamW, the constant scheduler, no BF16 scaler, step, zero-based
epoch, next sample, RNG state, validation history and configuration/index
fingerprints. `split.json` lists subset, ID, group and split. File size,
mtime, ctime and inode changes invalidate the snapshot. An exclusive advisory
lock protects each output directory while its training process is running. `train.jsonl` contains draw details, timings
and peak allocated GPU memory at the configured logging interval. Inference
and Stage 2 only need the adapter.

```bash
python train.py --stage stage1 --validate --resume outputs/stage1/best.safetensors
python train.py --stage stage1 --validate --resume outputs/stage1/best.safetensors \
    --validation-limit 2 --diagnose --inference-steps 4
```

Validation without an adapter evaluates the base model. The limit is per
subset, with zero selecting all. New Stage 1 adapters carry validation keys,
file signatures and a draw-policy digest. Verification rejects changed files
or settings. An explicit smaller evaluation can select a subset of the saved
keys. Check that `validation_signature` matches before comparing results.
Older adapters with no validation metadata report `checkpoint_bound=false`. Each fixed draw uses all three modes with
shared epsilon, no caption dropout and isolated RNG. The primary score is
the configured mode-weighted mean over held-out originals. Long also has
a paired Short-range control with the same mask, caption, sigmas and noise.
Grouped means count individual forward cases, including controls. The
`population` rows separate the control from the primary draws.
`--diagnose` blocks peer self-attention in every layer while preserving
positions and timesteps. Positive `error_reduction` means the joint velocity
is closer to GT. Prediction change alone cannot establish improvement.
The optional Euler probe starts from pure noise and reports generated-cell
latent MSE and temporal change error per original second. It is conditional,
without CFG, memory, hierarchical insertion or pixel decoding.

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

The Stage 2 example assumes caller-provided sample indices and tensors.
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
