"""Terminal outcome check between Kaggle and Torch Orbit Wars engines.

This is a looser gut check than full state parity. It drives both engines with
the same deterministic actions derived from the Kaggle observation and compares
terminal turn plus winner.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import TorchEngineConfig, TorchOrbitWarsEnv
from tools.parity_check import (
    _apply_kaggle_actions,
    _init_kaggle_state,
    _player_observation_dict,
    _set_kaggle_step,
    _step_kaggle,
    nearest_sniper_moves,
    noop_moves,
)


@dataclass(frozen=True)
class TerminalResult:
    seed: int
    engine: str
    terminal_step: int | None
    winner: int | None
    rewards: tuple[int | None, ...]


def run_terminal_check(
    *,
    seed: int,
    max_steps: int,
    scenario: str,
    device: str,
    dtype: torch.dtype,
    num_players: int = 2,
) -> tuple[TerminalResult, TerminalResult]:
    move_provider = noop_moves if scenario == "noop" else nearest_sniper_moves
    kaggle_state, kaggle_env = _init_kaggle_state(seed, num_players)
    torch_env = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=1,
            num_agents=num_players,
            comet_pool_threshold=2,
            device=torch.device(device),
            dtype=dtype,
        )
    )
    torch_env.reset([seed])

    for step in range(1, max_steps + 1):
        states_for_moves = [_player_observation_dict(kaggle_state, pid) for pid in range(num_players)]
        moves = move_provider(num_players, states_for_moves)

        _apply_kaggle_actions(kaggle_state, moves)
        kaggle_state = _step_kaggle(kaggle_state, kaggle_env)
        _set_kaggle_step(kaggle_state, step)

        torch_env.step_players([[moves[player_id]] for player_id in range(num_players)])

        kaggle_done = any(getattr(player_state, "status", None) == "DONE" for player_state in kaggle_state)
        torch_done = bool(torch_env.done[0].item())
        if kaggle_done or torch_done:
            kaggle_result = _kaggle_terminal_result(seed, step if kaggle_done else None, kaggle_state)
            torch_result = _torch_terminal_result(seed, step if torch_done else None, torch_env)
            torch_env.close()
            return kaggle_result, torch_result

    kaggle_result = _kaggle_terminal_result(seed, None, kaggle_state)
    torch_result = _torch_terminal_result(seed, None, torch_env)
    torch_env.close()
    return kaggle_result, torch_result


def _kaggle_terminal_result(seed: int, terminal_step: int | None, state) -> TerminalResult:
    rewards = tuple(getattr(player_state, "reward", None) for player_state in state)
    return TerminalResult(
        seed=seed,
        engine="kaggle",
        terminal_step=terminal_step,
        winner=_winner_from_rewards(rewards),
        rewards=rewards,
    )


def _torch_terminal_result(seed: int, terminal_step: int | None, engine: TorchOrbitWarsEnv) -> TerminalResult:
    rewards = tuple(int(v) for v in engine.rewards[0].detach().cpu().tolist())
    return TerminalResult(
        seed=seed,
        engine="torch",
        terminal_step=terminal_step,
        winner=_winner_from_rewards(rewards),
        rewards=rewards,
    )


def _winner_from_rewards(rewards: tuple[int | None, ...]) -> int | None:
    if any(reward is None for reward in rewards):
        return None
    best = max(int(reward) for reward in rewards if reward is not None)
    winners = [idx for idx, reward in enumerate(rewards) if int(reward) == best]
    return winners[0] if len(winners) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare terminal turn and winner for seeded games.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-seeds", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--scenario", choices=["nearest-sniper", "noop"], default="nearest-sniper")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    args = parser.parse_args()
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    ok = True
    for seed in range(args.seed, args.seed + args.num_seeds):
        kaggle_result, torch_result = run_terminal_check(
            seed=seed,
            max_steps=args.max_steps,
            scenario=args.scenario,
            device=args.device,
            dtype=dtype,
        )
        match = (
            kaggle_result.terminal_step == torch_result.terminal_step
            and kaggle_result.winner == torch_result.winner
        )
        ok = ok and match
        status = "OK" if match else "MISMATCH"
        print(
            f"{status} seed={seed} "
            f"kaggle(step={kaggle_result.terminal_step}, winner={kaggle_result.winner}, rewards={kaggle_result.rewards}) "
            f"torch(step={torch_result.terminal_step}, winner={torch_result.winner}, rewards={torch_result.rewards})"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
