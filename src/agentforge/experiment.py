"""Configuration and unique run identification, without starting training."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from uuid import uuid4

STAGES = {"E0", "E1", "E2", "E3", "E4"}


def load_config(path):
    with Path(path).open("rb") as config_file:
        config = tomllib.load(config_file)
    if config.get("model", {}).get("id") != "LiquidAI/LFM3-1.7B":
        raise ValueError("unexpected model ID")
    compute = config.get("compute", {})
    if compute.get("precision") != "fp16" or compute.get("max_gpus") != 2:
        raise ValueError("compute must specify FP16 and a maximum of two GPUs")
    seed = config.get("reproducibility", {}).get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return config


def experiment_id(stage, now=None):
    if stage not in STAGES:
        raise ValueError("stage must be E0, E1, E2, E3, or E4")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    timestamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stage}-{timestamp}-{uuid4().hex}"


def main():
    parser = argparse.ArgumentParser(description="Validate config and allocate an experiment ID")
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--config", default="configs/project.toml")
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps({"experiment_id": experiment_id(args.stage), "config": config}, indent=2))


if __name__ == "__main__":
    main()
