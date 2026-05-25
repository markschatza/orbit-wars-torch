"""Benchmark the tensor-native 58-feature candidate path."""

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
    build_tensor_candidate_batch,
    build_tensor_feature_cache,
    calibrate_noop_tensor_scores,
    load_tabular_resnet_checkpoint,
    select_tensor_best_actions,
)
from orbit_wars_torch.tensor_agent import select_tensor_best_moves


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test tensor-native candidate generation.")
    parser.add_argument("--checkpoint", type=Path, default=Path("C:/git/orbit-wars/models/torch_resnet_combined_3_6_v1_last.pt"))
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--targets-per-source", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--python-actions", action="store_true", help="Use old Python list move decoding.")
    parser.add_argument("--profile", action="store_true", help="Print per-stage timing breakdown.")
    args = parser.parse_args()

    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=args.num_envs,
            comet_pool_threshold=args.num_envs + 1,
            device=torch.device(args.device),
        )
    )
    engine.reset([188000 + i for i in range(args.num_envs)])
    player = torch.zeros((args.num_envs,), dtype=torch.long, device=engine.device)
    predictor = load_tabular_resnet_checkpoint(args.checkpoint, device=args.device)

    total_candidates = 0
    build_sec = 0.0
    predict_sec = 0.0
    select_sec = 0.0
    step_sec = 0.0

    def sync() -> None:
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    def now() -> float:
        sync()
        return time.perf_counter()

    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        t0 = now()
        cache = build_tensor_feature_cache(engine, player)
        batch = build_tensor_candidate_batch(
            engine,
            player,
            targets_per_source=args.targets_per_source,
            cache=cache,
        )
        build_sec += now() - t0
        total_candidates += batch.num_rows
        if batch.num_rows:
            t1 = now()
            scores = predictor.predict_tensor(batch.features)
            scores = calibrate_noop_tensor_scores(batch, scores, predictor.target)
            predict_sec += now() - t1
            t2 = now()
            if args.python_actions:
                moves_p0 = select_tensor_best_moves(batch, scores, args.num_envs)
                actions_p0 = None
            else:
                actions_p0 = select_tensor_best_actions(batch, scores, args.num_envs, engine.P)
                moves_p0 = None
            select_sec += now() - t2
        else:
            moves_p0 = [[] for _ in range(args.num_envs)] if args.python_actions else None
            actions_p0 = None
        t3 = now()
        if args.python_actions:
            engine.step_players([moves_p0, [[] for _ in range(args.num_envs)]])
        else:
            engine.step_tensor_actions([
                actions_p0.as_engine_dict() if actions_p0 is not None else None,
                None,
            ])
        step_sec += now() - t3
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    engine.close()

    print(
        f"num_envs={args.num_envs} steps={args.steps} device={args.device} "
        f"targets_per_source={args.targets_per_source} candidates={total_candidates} "
        f"elapsed={elapsed:.3f}s env_steps/s={(args.num_envs * args.steps) / max(elapsed, 1e-12):.0f} "
        f"candidates/s={total_candidates / max(elapsed, 1e-12):.0f}"
    )
    if args.profile:
        accounted = build_sec + predict_sec + select_sec + step_sec
        print(
            "profile "
            f"build={build_sec:.3f}s "
            f"predict={predict_sec:.3f}s "
            f"select={select_sec:.3f}s "
            f"step={step_sec:.3f}s "
            f"accounted={accounted:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
