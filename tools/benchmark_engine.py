"""Measure raw Torch engine throughput.

This intentionally starts with no-op moves so it benchmarks the batched game
engine without policy, encoder, or Parquet-writing overhead. Later benchmark
scripts should layer those costs back in explicitly.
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

from orbit_wars_torch import TorchEngineConfig, TorchOrbitWarsEnv


def benchmark_noop(*, num_envs: int, steps: int, device: str, num_agents: int = 2) -> dict[str, float]:
    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=num_envs,
            num_agents=num_agents,
            comet_pool_threshold=num_envs + 1,
            device=torch.device(device),
        )
    )
    engine.reset([1000 + i for i in range(num_envs)])
    empty_actions = [[[] for _ in range(num_envs)] for _ in range(num_agents)]

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        engine.step_players(empty_actions)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    engine.close()

    env_steps = float(num_envs * steps)
    return {
        "num_envs": float(num_envs),
        "steps": float(steps),
        "elapsed_sec": elapsed,
        "env_steps_per_sec": env_steps / max(elapsed, 1e-12),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark raw Torch Orbit Wars engine throughput.")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    result = benchmark_noop(num_envs=args.num_envs, steps=args.steps, device=args.device)
    print(
        f"num_envs={int(result['num_envs'])} steps={int(result['steps'])} "
        f"device={args.device} elapsed={result['elapsed_sec']:.3f}s "
        f"env_steps/s={result['env_steps_per_sec']:.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
