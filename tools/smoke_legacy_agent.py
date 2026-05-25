"""Smoke-test current-model candidate generation against the Torch engine."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import (
    TorchEngineConfig,
    TorchOrbitWarsEnv,
    build_legacy_candidate_batch,
    load_tabular_resnet_checkpoint,
)
from orbit_wars_torch.legacy_agent import select_best_moves
from orbit_wars_torch.legacy_agent import calibrate_noop_scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test legacy 58-feature candidate generation.")
    parser.add_argument("--checkpoint", type=Path, default=Path("C:/git/orbit-wars/models/torch_resnet_combined_3_6_v1_last.pt"))
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-noop", action="store_true")
    args = parser.parse_args()

    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=args.num_envs,
            comet_pool_threshold=args.num_envs + 1,
            device=torch.device(args.device),
        )
    )
    engine.reset([177000 + i for i in range(args.num_envs)])
    player = torch.zeros((args.num_envs,), dtype=torch.long, device=engine.device)
    predictor = load_tabular_resnet_checkpoint(args.checkpoint, device=args.device)

    total_candidates = 0
    start = time.perf_counter()
    for _ in range(args.steps):
        batch = build_legacy_candidate_batch(engine, player, include_noop=args.include_noop)
        total_candidates += batch.num_rows
        if batch.num_rows:
            scores = predictor.predict_tensor(batch.features)
            scores = calibrate_noop_scores(batch, scores, predictor.target)
            moves_p0 = select_best_moves(batch, scores, args.num_envs)
        else:
            moves_p0 = [[] for _ in range(args.num_envs)]
        empty_p1 = [[] for _ in range(args.num_envs)]
        engine.step_players([moves_p0, empty_p1])
    elapsed = time.perf_counter() - start
    engine.close()

    print(
        f"num_envs={args.num_envs} steps={args.steps} device={args.device} "
        f"candidates={total_candidates} elapsed={elapsed:.3f}s "
        f"env_steps/s={(args.num_envs * args.steps) / max(elapsed, 1e-12):.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
