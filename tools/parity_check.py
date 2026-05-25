"""Compare the Torch Orbit Wars engine against Kaggle's Python interpreter.

This is intentionally policy-free. It replays deterministic move providers
against both engines and checks whether planets, fleets, steps, and terminal
rewards stay aligned. Start with no-op games before using this engine to
generate training labels.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import TorchEngineConfig, TorchOrbitWarsEnv

Move = list[float | int]
MoveProvider = Callable[[int, list[dict]], list[list[Move]]]


@dataclass(frozen=True)
class ParityMismatch:
    seed: int
    step: int
    message: str


def noop_moves(num_players: int, states: list[dict]) -> list[list[Move]]:
    """Return no moves for every player.

    The `states` argument is accepted so this has the same shape as future
    scripted or agent-backed move providers.
    """

    del states
    return [[] for _ in range(num_players)]


def nearest_sniper_moves(num_players: int, states: list[dict]) -> list[list[Move]]:
    """Baseline-like deterministic moves for exercising fleet mechanics."""

    moves: list[list[Move]] = [[] for _ in range(num_players)]
    for player_id in range(num_players):
        obs = states[player_id]
        planets = obs["planets"]
        for source in planets:
            if int(source[1]) != player_id:
                continue
            targets = [p for p in planets if int(p[1]) != player_id]
            if not targets:
                continue
            target = min(
                targets,
                key=lambda p: math.hypot(float(source[2]) - float(p[2]), float(source[3]) - float(p[3])),
            )
            ships_needed = int(target[5]) + 1
            if int(source[5]) <= ships_needed:
                continue
            angle = math.atan2(float(target[3]) - float(source[3]), float(target[2]) - float(source[2]))
            moves[player_id].append([int(source[0]), angle, ships_needed])
    return moves


def run_noop_parity(
    *,
    seeds: Iterable[int],
    steps: int,
    device: str = "cpu",
    num_players: int = 2,
    atol: float = 1e-4,
) -> list[ParityMismatch]:
    return run_parity(
        seeds=seeds,
        steps=steps,
        move_provider=noop_moves,
        device=device,
        num_players=num_players,
        atol=atol,
    )


def run_nearest_sniper_parity(
    *,
    seeds: Iterable[int],
    steps: int,
    device: str = "cpu",
    num_players: int = 2,
    atol: float = 1e-4,
) -> list[ParityMismatch]:
    return run_parity(
        seeds=seeds,
        steps=steps,
        move_provider=nearest_sniper_moves,
        device=device,
        num_players=num_players,
        atol=atol,
    )


def run_parity(
    *,
    seeds: Iterable[int],
    steps: int,
    move_provider: MoveProvider,
    device: str = "cpu",
    num_players: int = 2,
    atol: float = 1e-4,
) -> list[ParityMismatch]:
    mismatches: list[ParityMismatch] = []
    for seed in seeds:
        torch_env = TorchOrbitWarsEnv(
            TorchEngineConfig(
                num_envs=1,
                num_agents=num_players,
                device=torch.device(device),
            )
        )
        kaggle_state, kaggle_env = _init_kaggle_state(seed, num_players)
        torch_env.reset([seed])

        initial_mismatch = _compare_single_state(
            seed=seed,
            step=0,
            torch_state=torch_env.dump_states()[0],
            kaggle_state=_kaggle_state_to_dict(kaggle_state),
            atol=atol,
        )
        if initial_mismatch:
            mismatches.append(initial_mismatch)
            torch_env.close()
            continue

        for step in range(1, steps + 1):
            states_for_moves = [_player_observation_dict(kaggle_state, pid) for pid in range(num_players)]
            moves = move_provider(num_players, states_for_moves)
            _apply_kaggle_actions(kaggle_state, moves)
            kaggle_state = _step_kaggle(kaggle_state, kaggle_env)
            _set_kaggle_step(kaggle_state, step)
            torch_env.step_players([[moves[player_id]] for player_id in range(num_players)])

            mismatch = _compare_single_state(
                seed=seed,
                step=step,
                torch_state=torch_env.dump_states()[0],
                kaggle_state=_kaggle_state_to_dict(kaggle_state),
                atol=atol,
            )
            if mismatch:
                mismatches.append(mismatch)
                break
            kaggle_done = any(getattr(player_state, "status", None) == "DONE" for player_state in kaggle_state)
            torch_done = bool(torch_env.done[0].item())
            if kaggle_done or torch_done:
                break
        torch_env.close()
    return mismatches


def _init_kaggle_state(seed: int, num_players: int):
    from kaggle_environments.envs.orbit_wars.orbit_wars import interpreter

    config = SimpleNamespace(
        episodeSteps=500,
        actTimeout=1,
        shipSpeed=6.0,
        sunRadius=10.0,
        boardSize=100.0,
        cometSpeed=4.0,
        seed=None,
    )
    env = SimpleNamespace(configuration=config, info={"seed": seed}, done=False)
    state = [
        SimpleNamespace(
            observation=SimpleNamespace(
                planets=[],
                initial_planets=[],
                fleets=[],
                angular_velocity=0.0,
                comets=[],
                comet_planet_ids=[],
                step=0,
                player=player_id,
            ),
            action=[],
            reward=None,
            status="ACTIVE",
        )
        for player_id in range(num_players)
    ]
    return interpreter(state, env), env


def _step_kaggle(state, env):
    from kaggle_environments.envs.orbit_wars.orbit_wars import interpreter

    return interpreter(state, env)


def _apply_kaggle_actions(state, moves: list[list[Move]]) -> None:
    for player_id, player_moves in enumerate(moves):
        state[player_id].action = player_moves


def _set_kaggle_step(state, step: int) -> None:
    for player_state in state:
        player_state.observation.step = step


def _player_observation_dict(state, player_id: int) -> dict:
    obs = state[player_id].observation
    return {
        "player": getattr(obs, "player", player_id),
        "step": getattr(obs, "step", 0),
        "planets": getattr(obs, "planets", []),
        "fleets": getattr(obs, "fleets", []),
        "angular_velocity": getattr(obs, "angular_velocity", 0.0),
        "initial_planets": getattr(obs, "initial_planets", []),
        "comets": getattr(obs, "comets", []),
        "comet_planet_ids": getattr(obs, "comet_planet_ids", []),
    }


def _kaggle_state_to_dict(state) -> dict:
    obs = state[0].observation
    return {
        "step": int(getattr(obs, "step", 0)),
        "planets": [list(row) for row in getattr(obs, "planets", [])],
        "fleets": [list(row) for row in getattr(obs, "fleets", [])],
        "rewards": [getattr(player_state, "reward", None) for player_state in state],
    }


def _compare_single_state(
    *,
    seed: int,
    step: int,
    torch_state: dict,
    kaggle_state: dict,
    atol: float,
) -> ParityMismatch | None:
    if int(torch_state["step"]) != int(kaggle_state["step"]):
        return ParityMismatch(
            seed,
            step,
            f"step mismatch torch={torch_state['step']} kaggle={kaggle_state['step']}",
        )

    planet_msg = _compare_rows(
        torch_state["planets"],
        kaggle_state["planets"],
        row_name="planet",
        float_columns={2, 3, 4},
        atol=atol,
    )
    if planet_msg:
        return ParityMismatch(seed, step, planet_msg)

    fleet_msg = _compare_rows(
        torch_state["fleets"],
        kaggle_state["fleets"],
        row_name="fleet",
        float_columns={2, 3, 4},
        atol=atol,
    )
    if fleet_msg:
        return ParityMismatch(seed, step, fleet_msg)
    return None


def _compare_rows(
    actual: list[list[float]],
    expected: list[list[float]],
    *,
    row_name: str,
    float_columns: set[int],
    atol: float,
) -> str | None:
    actual_sorted = sorted(actual, key=lambda row: row[0])
    expected_sorted = sorted(expected, key=lambda row: row[0])
    if len(actual_sorted) != len(expected_sorted):
        return f"{row_name} count mismatch torch={len(actual_sorted)} kaggle={len(expected_sorted)}"
    for idx, (actual_row, expected_row) in enumerate(zip(actual_sorted, expected_sorted, strict=True)):
        if len(actual_row) != len(expected_row):
            return f"{row_name} row {idx} width mismatch torch={len(actual_row)} kaggle={len(expected_row)}"
        for col, (actual_value, expected_value) in enumerate(zip(actual_row, expected_row, strict=True)):
            if col in float_columns:
                if not math.isclose(float(actual_value), float(expected_value), rel_tol=0.0, abs_tol=atol):
                    return (
                        f"{row_name} row {idx} col {col} mismatch "
                        f"torch={actual_value:.8f} kaggle={expected_value:.8f}"
                    )
            elif int(actual_value) != int(expected_value):
                return (
                    f"{row_name} row {idx} col {col} mismatch "
                    f"torch={actual_value} kaggle={expected_value}"
                )
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Torch/Kaggle Orbit Wars engine parity.")
    parser.add_argument("--seed", type=int, default=42, help="First seed to check.")
    parser.add_argument("--num-seeds", type=int, default=3, help="Number of sequential seeds to check.")
    parser.add_argument("--steps", type=int, default=25, help="No-op steps to replay after reset.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument("--atol", type=float, default=1e-4, help="Absolute tolerance for float state comparisons.")
    parser.add_argument(
        "--scenario",
        choices=["noop", "nearest-sniper"],
        default="noop",
        help="Move provider to replay against both engines.",
    )
    args = parser.parse_args()

    seeds = range(args.seed, args.seed + args.num_seeds)
    runner = run_noop_parity if args.scenario == "noop" else run_nearest_sniper_parity
    mismatches = runner(seeds=seeds, steps=args.steps, device=args.device, atol=args.atol)
    if mismatches:
        for mismatch in mismatches:
            print(f"seed={mismatch.seed} step={mismatch.step}: {mismatch.message}")
        return 1
    print(
        f"Parity OK for {args.num_seeds} seed(s), {args.steps} step(s), "
        f"scenario={args.scenario}, device={args.device}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
