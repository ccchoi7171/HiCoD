# HiCoD

HiCoD extends the visible part of a video on a larger canvas using LTX-2.5
22B Dev. Each active latent frame has its own noise level. A shared memory
supplies observations from other times, and the DiT uses separate temporal
coordinates for active pairs and memory references.

[Architecture](docs/architecture.md) · [Training and data](docs/training.md)

| Task | Entry point | Status |
| --- | --- | --- |
| Hierarchical video outpainting | [infer.py](infer.py) with `--pipeline hierarchical` | Inference pipeline |
| LTX outpainting baseline | [infer.py](infer.py) or [train.py](train.py) | Inference and single-device LoRA training |
| HiCoD Stage 1 and Stage 2 | [Short clips](training/stage1/short_clip.py) and [long clips](training/stage2/long_clip.py) | Training inputs and loss API. Joint training schedules remain open. |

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

## Quick start

Place a video at `inputs/sample.mp4` and run from the repository root.
The default canvas is 1280×576 with a 1024×576 observation on the left.
Both commands use the base weights and produce a video and a YAML run record.

```bash
python infer.py --pipeline hierarchical --input inputs/sample.mp4 --output outputs/hicod.mp4
python infer.py --pipeline baseline --input inputs/sample.mp4 --output outputs/baseline.mp4
```

Set the prompt with `--prompt` and optionally supply a trained LoRA using
`--checkpoint`. See [inference settings](configs/inference.yaml) and the
[window schedule](docs/architecture.md#hierarchical-inference) for more options.

## Training

Place matching MP4 and JSON files in `dataset/videos/<split>/` and
`dataset/captions/<split>/`. Put their GT latents and text features in
`cache/videos/<split>/` and `cache/captions/<split>/`, respectively.
See the [data guide](docs/training.md#datasets). The baseline encodes a fresh
RGB observation crop at each visit. The default run takes five optimizer steps.

```bash
python train.py --config configs/train.yaml
```

Changing `--dataset` switches the source clips. The [joint training APIs](docs/training.md#joint-training)
take explicit latent IDs, noise and sigmas from the caller.

## Code map

| Location | Responsibility |
| --- | --- |
| [models/](models/) | Upstream LTX integration and local pretrained weights |
| [hicod/](hicod/) | Shared [memory](hicod/memory.py), [DiT](hicod/dit.py), [attention](hicod/attention.py) and [denoising](hicod/denoising.py) |
| [training/](training/) | RGB crops, masks, training objectives, stage inputs and the baseline trainer |
| [inference/](inference/) | Video I/O, baseline sampler and hierarchical schedule |
| [configs/](configs/) | Backbone and run settings |

All media, weights and run paths are repository-relative. Tests and temporary
experiments live outside this repository. See the [migration notes](docs/architecture.md#migration)
for older imports and commands.
