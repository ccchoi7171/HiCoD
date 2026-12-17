"""Train the baseline LTX video outpainting LoRA with dynamic RGB observations."""

import argparse

import yaml

from models.ltx import project_path
from training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    for key in ("resume", "checkpoint", "device", "log", "validation-root"):
        parser.add_argument("--" + key)
    parser.add_argument("--dataset", choices=("121f", "longvideos"))
    parser.add_argument("--long-window", type=int)
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--learning-rate", type=float)
    for key in ("steps", "batch-size", "gradient-accumulation-steps", "validate-every", "save-every", "seed"):
        parser.add_argument("--" + key, type=int)
    args = vars(parser.parse_args())
    config = yaml.safe_load(project_path(args.pop("config")).read_text())
    config.update({key: value for key, value in args.items() if value is not None})
    train(config)


if __name__ == "__main__":
    main()
