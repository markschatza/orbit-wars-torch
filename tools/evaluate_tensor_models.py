"""Evaluate two checkpoints inside the tensor engine.

Both players use the tensor-native candidate generator and tensor action launch
path, matching tensor training generation more closely than scripts/evaluate_models.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import (  # noqa: E402
    TorchEngineConfig,
    TorchOrbitWarsEnv,
    build_tensor_candidate_batch,
    build_tensor_feature_cache,
    calibrate_noop_tensor_scores,
    load_tabular_resnet_checkpoint,
    select_tensor_best_actions,
)


@torch.no_grad()
def build_actions(engine: TorchOrbitWarsEnv, predictor, player: torch.Tensor, targets_per_source: int):
    cache = build_tensor_feature_cache(engine, player)
    batch = build_tensor_candidate_batch(engine, player, targets_per_source=targets_per_source, cache=cache)
    if batch.num_rows == 0:
        return None, 0
    scores = predictor.predict_tensor(batch.features)
    scores = calibrate_noop_tensor_scores(batch, scores, predictor.target)
    actions = select_tensor_best_actions(batch, scores, engine.B, engine.P)
    return actions.as_engine_dict(), batch.num_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate two ResNet checkpoints using the tensor engine.")
    parser.add_argument("--model0", type=Path, required=True)
    parser.add_argument("--model1", type=Path, required=True)
    parser.add_argument("--num-games", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=731000)
    parser.add_argument("--targets-per-source", type=int, default=8)
    parser.add_argument("--episode-steps", type=int, default=500)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    predictor0 = load_tabular_resnet_checkpoint(args.model0, device=args.device)
    predictor1 = load_tabular_resnet_checkpoint(args.model1, device=args.device)

    total = int(args.num_games)
    batch_size = max(1, min(int(args.batch_size), total))
    model0_wins = 0
    model1_wins = 0
    draws = 0
    score0_sum = 0
    score1_sum = 0
    total_candidates = 0
    total_env_steps = 0
    per_game: list[tuple[int, int, int]] = []
    start = time.perf_counter()

    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=batch_size,
            episode_steps=args.episode_steps,
            comet_pool_threshold=batch_size + 1,
            device=device,
        )
    )

    def sync() -> None:
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    try:
        for offset in range(0, total, batch_size):
            n = min(batch_size, total - offset)
            if n != engine.B:
                engine.close()
                engine = TorchOrbitWarsEnv(
                    TorchEngineConfig(
                        num_envs=n,
                        episode_steps=args.episode_steps,
                        comet_pool_threshold=n + 1,
                        device=device,
                    )
                )
            seeds = [args.seed + offset + i for i in range(n)]
            engine.reset(seeds)
            player0 = torch.zeros((n,), dtype=torch.long, device=device)
            player1 = torch.ones((n,), dtype=torch.long, device=device)
            batch_candidates = 0
            batch_steps = 0

            for _ in range(args.episode_steps):
                if all(engine._done_cpu):
                    break
                actions0, cand0 = build_actions(engine, predictor0, player0, args.targets_per_source)
                actions1, cand1 = build_actions(engine, predictor1, player1, args.targets_per_source)
                engine.step_tensor_actions([actions0, actions1])
                batch_candidates += cand0 + cand1
                batch_steps += n

            sync()
            rewards = engine.rewards.detach().cpu()
            for i, seed in enumerate(seeds):
                s0 = int(rewards[i, 0].item())
                s1 = int(rewards[i, 1].item())
                per_game.append((seed, s0, s1))
                score0_sum += s0
                score1_sum += s1
                if s0 > s1:
                    model0_wins += 1
                elif s1 > s0:
                    model1_wins += 1
                else:
                    draws += 1
            total_candidates += batch_candidates
            total_env_steps += batch_steps
            print(
                f"batch seeds {seeds[0]}-{seeds[-1]} complete | "
                f"running wins {model0_wins}-{model1_wins} draws={draws}",
                flush=True,
            )
    finally:
        engine.close()

    elapsed = max(time.perf_counter() - start, 1e-12)
    print("\n================ TENSOR EVALUATION SUMMARY ================")
    print(f"Model 0: {args.model0.name}")
    print(f"Model 1: {args.model1.name}")
    print(f"Games: {total} | Seed: {args.seed} | Device: {args.device} | Batch size: {batch_size}")
    print(f"Model 0 wins: {model0_wins} ({model0_wins / total * 100:.1f}%)")
    print(f"Model 1 wins: {model1_wins} ({model1_wins / total * 100:.1f}%)")
    print(f"Draws: {draws} ({draws / total * 100:.1f}%)")
    print(f"Average score: model0={score0_sum / total:.4f} model1={score1_sum / total:.4f}")
    print(f"Elapsed: {elapsed:.2f}s | env_steps/s={total_env_steps / elapsed:.0f} | candidates/s={total_candidates / elapsed:.0f}")
    print("Per-game:")
    for seed, s0, s1 in per_game:
        winner = args.model0.name if s0 > s1 else args.model1.name if s1 > s0 else "draw"
        print(f"  seed={seed} winner={winner} score0={s0} score1={s1}")
    print("===========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
