# HiCoD

HiCoD is a video outpainting research project built on LTX-2.5 22B Dev.
The default precision is BF16. This initial release contains the project layout
and model configuration. Training and inference are pending.

## Model setup

[configs/base.yaml](configs/base.yaml) defines the model revision, precision,
and paths relative to the repository root. The packages in
[requirements.txt](requirements.txt) support YAML and SafeTensors inspection.

Use the following files from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442).
Place all three files directly in `models/` and keep their original filenames.

| Component | Source path |
| --- | --- |
| Transformer | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` |
| Video VAE | `vae/ltx-2.5-video-vae-bf16.safetensors` |
| Gemma 4 12B with projection | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |

## Layout

- `training/`, `inference/`, and `utils/` are reserved for implementation.
- `models/`, `dataset/`, `cache/`, and `outputs/` hold local artifacts.
  Git tracks only the directory placeholders in these four locations.
