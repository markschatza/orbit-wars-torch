"""Run timed tensor-native self-play sweeps with a ResNet checkpoint.

This is a burn-in/evaluation harness for the GPU engine. It does not emit
training labels yet; it measures throughput and terminal outcomes while both
players are driven by the same tensor-native policy path.
"""

from __future__ import annotations

import argparse
import json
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


@torch.no_grad()
def build_actions(engine: TorchOrbitWarsEnv, predictor, player: torch.Tensor, targets_per_source: int):
    cache = build_tensor_feature_cache(engine, player)
    batch = build_tensor_candidate_batch(
        engine,
        player,
        targets_per_source=targets_per_source,
        cache=cache,
    )
    if batch.num_rows == 0:
        return None, 0
    scores = predictor.predict_tensor(batch.features)
    scores = calibrate_noop_tensor_scores(batch, scores, predictor.target)
    actions = select_tensor_best_actions(batch, scores, engine.B, engine.P)
    return actions.as_engine_dict(), batch.num_rows


def write_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Timed tensor-native Orbit Wars self-play sweep.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--duration-minutes", type=float, default=20.0)
    parser.add_argument("--targets-per-source", type=int, default=8)
    parser.add_argument("--episode-steps", type=int, default=500)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=210000)
    parser.add_argument("--iteration", type=int, default=21)
    parser.add_argument("--role", default="local")
    parser.add_argument("--output-dir", type=Path, default=Path("data/tensor_sweeps"))
    parser.add_argument("--log-every-seconds", type=float, default=60.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    predictor = load_tabular_resnet_checkpoint(args.checkpoint, device=args.device)
    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=args.num_envs,
            episode_steps=args.episode_steps,
            comet_pool_threshold=args.num_envs + 1,
            device=device,
        )
    )

    started_at = int(time.time())
    log_path = args.output_dir / f"tensor_sweep_iter_{args.iteration}_{args.role}_{started_at}.jsonl"
    deadline = time.perf_counter() + args.duration_minutes * 60.0
    next_log = time.perf_counter()
    batch_idx = 0
    total_env_steps = 0
    total_candidates = 0
    total_games = 0
    wins = [0, 0]
    draws = 0
    sweep_start = time.perf_counter()

    def sync() -> None:
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    print(
        f"tensor_selfplay_sweep role={args.role} iteration={args.iteration} "
        f"checkpoint={args.checkpoint} num_envs={args.num_envs} "
        f"duration_minutes={args.duration_minutes} device={args.device} "
        f"log={log_path}",
        flush=True,
    )

    try:
        while time.perf_counter() < deadline:
            seeds = [args.seed + batch_idx * args.num_envs + i for i in range(args.num_envs)]
            engine.reset(seeds)
            player0 = torch.zeros((args.num_envs,), dtype=torch.long, device=device)
            player1 = torch.ones((args.num_envs,), dtype=torch.long, device=device)
            batch_candidates = 0
            batch_steps = 0
            batch_start = time.perf_counter()

            for step_idx in range(args.episode_steps):
                if all(engine._done_cpu):
                    break
                actions0, cand0 = build_actions(engine, predictor, player0, args.targets_per_source)
                actions1, cand1 = build_actions(engine, predictor, player1, args.targets_per_source)
                engine.step_tensor_actions([actions0, actions1])
                batch_candidates += cand0 + cand1
                batch_steps += args.num_envs

                now = time.perf_counter()
                if now >= next_log:
                    sync()
                    total_elapsed = max(now - sweep_start, 1e-12)
                    progress = {
                        "type": "progress",
                        "role": args.role,
                        "iteration": args.iteration,
                        "batch": batch_idx,
                        "step": step_idx + 1,
                        "num_envs": args.num_envs,
                        "done": int(engine.done.detach().cpu().sum().item()),
                        "batch_env_steps": batch_steps,
                        "batch_candidates": batch_candidates,
                        "total_env_steps": total_env_steps + batch_steps,
                        "total_candidates": total_candidates + batch_candidates,
                        "elapsed_seconds": total_elapsed,
                        "env_steps_per_second": (total_env_steps + batch_steps) / total_elapsed,
                        "candidates_per_second": (total_candidates + batch_candidates) / total_elapsed,
                    }
                    write_jsonl(log_path, progress)
                    print(
                        f"[{args.role}] batch={batch_idx} step={step_idx + 1}/{args.episode_steps} "
                        f"done={progress['done']} env_steps/s={progress['env_steps_per_second']:.0f} "
                        f"candidates/s={progress['candidates_per_second']:.0f}",
                        flush=True,
                    )
                    next_log = now + args.log_every_seconds

            sync()
            elapsed = time.perf_counter() - batch_start
            rewards = engine.rewards.detach().cpu()
            p0 = int((rewards[:, 0] > rewards[:, 1]).sum().item())
            p1 = int((rewards[:, 1] > rewards[:, 0]).sum().item())
            draw = int((rewards[:, 0] == rewards[:, 1]).sum().item())
            done = int(engine.done.detach().cpu().sum().item())

            total_env_steps += batch_steps
            total_candidates += batch_candidates
            total_games += args.num_envs
            wins[0] += p0
            wins[1] += p1
            draws += draw

            row = {
                "type": "batch",
                "role": args.role,
                "iteration": args.iteration,
                "batch": batch_idx,
                "num_envs": args.num_envs,
                "episode_steps": args.episode_steps,
                "done": done,
                "p0_wins": p0,
                "p1_wins": p1,
                "draws": draw,
                "env_steps": batch_steps,
                "candidates": batch_candidates,
                "elapsed_seconds": elapsed,
                "env_steps_per_second": batch_steps / max(elapsed, 1e-12),
                "candidates_per_second": batch_candidates / max(elapsed, 1e-12),
            }
            write_jsonl(log_path, row)

            total_elapsed = max(time.perf_counter() - sweep_start, 1e-12)
            print(
                f"[{args.role}] batch={batch_idx} games={total_games} "
                f"wins={wins[0]}-{wins[1]} draws={draws} "
                f"env_steps/s={total_env_steps / total_elapsed:.0f} "
                f"candidates/s={total_candidates / total_elapsed:.0f}",
                flush=True,
            )
            batch_idx += 1
    finally:
        engine.close()

    total_elapsed = max(time.perf_counter() - sweep_start, 1e-12)
    summary = {
        "type": "summary",
        "role": args.role,
        "iteration": args.iteration,
        "checkpoint": str(args.checkpoint),
        "num_envs": args.num_envs,
        "duration_minutes": args.duration_minutes,
        "games": total_games,
        "p0_wins": wins[0],
        "p1_wins": wins[1],
        "draws": draws,
        "env_steps": total_env_steps,
        "candidates": total_candidates,
        "env_steps_per_second": total_env_steps / max(total_elapsed, 1e-12),
        "candidates_per_second": total_candidates / max(total_elapsed, 1e-12),
    }
    write_jsonl(log_path, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
