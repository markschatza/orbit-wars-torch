"""Inspect an Orbit Wars TabularResNet checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import CURRENT_SCHEMA, load_tabular_resnet_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect an Orbit Wars Torch checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    predictor = load_tabular_resnet_checkpoint(args.checkpoint, device=args.device)
    input_dim = predictor.feature_mean.numel()
    print(f"path={args.checkpoint}")
    print(f"device={predictor.device}")
    print(f"target={predictor.target}")
    print(f"input_dim={input_dim}")
    print(f"schema_dim={CURRENT_SCHEMA.input_dim}")
    print(f"schema_match={input_dim == CURRENT_SCHEMA.input_dim}")
    return 0 if input_dim == CURRENT_SCHEMA.input_dim else 1


if __name__ == "__main__":
    raise SystemExit(main())
