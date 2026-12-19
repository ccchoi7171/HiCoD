"""Train the baseline or run sparse mixed-noise HiCoD Stage 1 on one device."""

import argparse

import yaml

from models.ltx import project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("baseline", "stage1"), default="baseline")
    parser.add_argument("--config", help="Project-relative YAML (default configs/train.yaml or configs/stage1.yaml)")
    parser.add_argument("--resume", help="Project-relative .safetensors (training also requires paired .pt)")
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--learning-rate", type=float)
    for key in ("gradient-accumulation-steps", "save-every", "seed"):
        parser.add_argument("--" + key, type=int)
    baseline = parser.add_argument_group("baseline")
    for key in ("checkpoint", "log", "validation-root"):
        baseline.add_argument("--" + key)
    baseline.add_argument("--dataset", choices=("121f", "longvideos"))
    for key in ("long-window", "steps", "batch-size", "validate-every"):
        baseline.add_argument("--" + key, type=int)
    stage1 = parser.add_argument_group("Stage 1")
    action = stage1.add_mutually_exclusive_group()
    action.add_argument("--check-data", action="store_true", help="Audit files and source splits without a model")
    action.add_argument("--simulate", type=int, metavar="N", help="Simulate N samples on CPU without data or weights")
    action.add_argument("--dry-run", action="store_true", help="One backward per subset, no optimizer or writes")
    action.add_argument("--validate", action="store_true", help="Fixed held-out inputs, no optimizer or writes")
    stage1.add_argument("--allow-partial", action="store_true", help="Use complete quartets only during verification")
    stage1.add_argument(
        "--staging", action="store_true", help="Explicit read-only staging data, requires --allow-partial"
    )
    stage1.add_argument(
        "--sample", action="append", metavar="SUBSET/ID", help="Limit partial verification to named originals"
    )
    stage1.add_argument("--diagnose", action="store_true", help="Validation only, compare isolated vs joint attention")
    stage1.add_argument("--inference-steps", type=int, help="Validation only, run sparse Euler from pure noise")
    for key in ("active-count", "long-repeats", "long-min-stride", "epochs", "validation-limit"):
        stage1.add_argument("--" + key, type=int)
    stage1.add_argument("--output-dir", help="Project-relative Stage 1 run directory")
    args = vars(parser.parse_args())
    joint = args.pop("stage") == "stage1"
    path = args.pop("config") or ("configs/stage1.yaml" if joint else "configs/train.yaml")
    config = yaml.safe_load(project_path(path).read_text())
    if config.get("stage", "baseline") != ("stage1" if joint else "baseline"):
        parser.error("Choose the matching --stage and --config together")
    forbidden = baseline if joint else stage1
    for option in forbidden._group_actions:
        value = args.pop(option.dest)
        if value is not None and value is not False:
            parser.error(f"{option.option_strings[0]} is for {forbidden.title} only")
    if joint:
        from training.stage1.runner import run

        flags = {k: args.pop(k) for k in ("check_data", "dry_run", "validate", "staging", "allow_partial", "diagnose")}
        flags["selected"] = args.pop("sample")
        flags["simulate_count"] = args.pop("simulate")
        steps = args.pop("inference_steps")
        if steps is not None and (steps < 1 or not flags["validate"]):
            parser.error("--inference-steps requires --validate and a positive count")
        flags["inference_steps"] = steps or 0
        config.update({key: value for key, value in args.items() if value is not None})
        run(config, **flags)
    else:
        from training.trainer import train

        config.update({key: value for key, value in args.items() if value is not None})
        train(config)


if __name__ == "__main__":
    main()
