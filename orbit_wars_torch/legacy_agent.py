"""Legacy-compatible 58-feature candidate generation on top of Torch engine state.

This module is the bridge from the current `C:/git/orbit-wars` model workflow
to the batched Torch engine. It deliberately starts with correctness-oriented
Python feature construction, then batches model scoring across all envs.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .interfaces import Move, Opponent
from .legacy_features import (
    ACTIVE_PRIOR,
    NOOP_PRIOR,
    Planet,
    compute_value,
    generate_candidates_for_planet,
    get_fleet_destinations,
    get_global_features,
    initialize_static_physics_cache,
    prune_duplicate_target_sends,
)
from .resnet_model import TabularResNetPredictor


@dataclass(slots=True)
class LegacyCandidate:
    env_index: int
    source_id: int
    move: Move
    features: list[float]
    raw: dict[str, Any]


@dataclass(slots=True)
class LegacyCandidateBatch:
    candidates: list[LegacyCandidate]
    features: torch.Tensor
    rows_per_env: torch.Tensor

    @property
    def num_rows(self) -> int:
        return len(self.candidates)


def build_legacy_candidate_batch(
    engine: Any,
    player_per_env: torch.Tensor,
    *,
    include_noop: bool = False,
) -> LegacyCandidateBatch:
    """Generate current-model candidate rows for every env/player pair."""

    states = dump_engine_observations(engine)
    player_ids = [int(v) for v in player_per_env.detach().cpu().tolist()]
    candidates: list[LegacyCandidate] = []
    rows_per_env = torch.zeros((engine.B,), dtype=torch.long, device=engine.device)

    for env_idx, (obs, player_id) in enumerate(zip(states, player_ids, strict=True)):
        planets = [Planet(*p) for p in obs.planets]
        my_planets = [p for p in planets if p.owner == player_id]
        if not my_planets:
            continue

        initialize_static_physics_cache(planets, obs.angular_velocity)
        orbit_cache = {
            (p.id, k): _predict_planet_position(p, k, obs)
            for p in planets
            for k in range(1, 100)
        }
        val_before = compute_value(player_id, planets, obs.fleets)
        destinations = get_fleet_destinations(
            obs.fleets,
            planets,
            obs.angular_velocity,
            obs.comets,
            obs.comet_planet_ids,
            6.0,
        )
        glob_stats = get_global_features(player_id, planets, obs.fleets)

        env_rows = 0
        for source in my_planets:
            source_candidates = generate_candidates_for_planet(
                source,
                planets,
                player_id,
                val_before,
                6.0,
                obs.angular_velocity,
                obs.comets,
                obs.comet_planet_ids,
                destinations,
                glob_stats,
                obs.fleets,
                orbit_cache=orbit_cache,
                step=obs.step,
                include_noop=include_noop,
            )
            for candidate in source_candidates:
                move = candidate["move"]
                candidates.append(
                    LegacyCandidate(
                        env_index=env_idx,
                        source_id=int(source.id),
                        move=[int(move[0]), float(move[1]), int(move[2])] if move else [],
                        features=[float(v) for v in candidate["features"]],
                        raw=candidate,
                    )
                )
                env_rows += 1
        rows_per_env[env_idx] = env_rows

    if candidates:
        feature_tensor = torch.tensor(
            [candidate.features for candidate in candidates],
            dtype=torch.float32,
            device=engine.device,
        )
    else:
        feature_tensor = torch.empty((0, 59), dtype=torch.float32, device=engine.device)
    return LegacyCandidateBatch(candidates=candidates, features=feature_tensor, rows_per_env=rows_per_env)


def select_best_moves(batch: LegacyCandidateBatch, scores: torch.Tensor, num_envs: int) -> list[list[Move]]:
    """Select the best-scoring candidate for each source planet in each env."""

    scores_cpu = scores.detach().cpu().numpy()
    best_by_source: dict[tuple[int, int], tuple[float, LegacyCandidate]] = {}
    for candidate, score in zip(batch.candidates, scores_cpu, strict=True):
        key = (candidate.env_index, candidate.source_id)
        current = best_by_source.get(key)
        score_f = float(score)
        if current is None or score_f > current[0]:
            best_by_source[key] = (score_f, candidate)

    moves: list[list[Move]] = [[] for _ in range(num_envs)]
    selected_by_env: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
    for (env_idx, _source_id), (score, candidate) in best_by_source.items():
        if not candidate.move:
            continue
        raw = dict(candidate.raw)
        raw["model_score"] = float(score)
        selected_by_env[env_idx].append(raw)
    for env_idx, selected in enumerate(selected_by_env):
        moves[env_idx] = prune_duplicate_target_sends(selected)
    return moves


def calibrate_noop_scores(batch: LegacyCandidateBatch, scores: torch.Tensor, target: str) -> torch.Tensor:
    if target != "is_chosen" or batch.num_rows == 0:
        return scores
    priors = torch.tensor(
        [NOOP_PRIOR if not candidate.move else ACTIVE_PRIOR for candidate in batch.candidates],
        dtype=scores.dtype,
        device=scores.device,
    )
    probabilities = torch.sigmoid(scores.clamp(min=-50.0, max=50.0))
    return probabilities / priors


class LegacyResNetOpponent(Opponent):
    """Opponent/agent wrapper that batches current ResNet scoring across envs."""

    def __init__(self, predictor: TabularResNetPredictor, *, include_noop: bool = False) -> None:
        self.predictor = predictor
        self.include_noop = include_noop

    @torch.no_grad()
    def act(self, engine: Any, seat_per_env: torch.Tensor) -> list[list[Move]]:
        batch = build_legacy_candidate_batch(engine, seat_per_env, include_noop=self.include_noop)
        if batch.num_rows == 0:
            return [[] for _ in range(engine.B)]
        scores = self.predictor.predict_tensor(batch.features)
        scores = calibrate_noop_scores(batch, scores, self.predictor.target)
        return select_best_moves(batch, scores, engine.B)


def dump_engine_observations(engine: Any) -> list[SimpleNamespace]:
    """Return Kaggle-shaped observations, including comet metadata."""

    states = engine.dump_states()
    angular_velocity = engine.angular_velocity.detach().cpu().tolist()
    initial_planets = engine._initial_planets_cpu
    comet_group_alive = engine.comet_group_alive.detach().cpu().tolist()
    comet_path_len = engine.comet_path_len.detach().cpu().tolist()
    comet_path_idx = engine.comet_group_path_idx.detach().cpu().tolist()
    comet_paths = engine.comet_paths.detach().cpu().tolist()

    out: list[SimpleNamespace] = []
    for env_idx, state in enumerate(states):
        comets: list[dict[str, Any]] = []
        comet_planet_ids: list[int] = []
        for group_idx, group in enumerate(engine._comet_groups_cpu[env_idx]):
            if not comet_group_alive[env_idx][group_idx]:
                continue
            path_len = int(comet_path_len[env_idx][group_idx])
            planet_ids = [int(pid) for pid in group["planet_ids"]]
            comet_planet_ids.extend(planet_ids)
            paths = [
                comet_paths[env_idx][group_idx][q][:path_len]
                for q in range(len(planet_ids))
            ]
            comets.append(
                {
                    "planet_ids": planet_ids,
                    "paths": paths,
                    "path_index": int(comet_path_idx[env_idx][group_idx]),
                }
            )
        out.append(
            SimpleNamespace(
                player=0,
                step=int(state["step"]),
                planets=state["planets"],
                initial_planets=initial_planets[env_idx],
                fleets=state["fleets"],
                angular_velocity=float(angular_velocity[env_idx]),
                comets=comets,
                comet_planet_ids=comet_planet_ids,
            )
        )
    return out


def _predict_planet_position(planet: Planet, k: int, obs: SimpleNamespace) -> tuple[float, float]:
    from .legacy_features import predict_planet_position

    return predict_planet_position(
        planet,
        k,
        obs.angular_velocity,
        obs.comets,
        obs.comet_planet_ids,
    )


__all__ = [
    "LegacyCandidate",
    "LegacyCandidateBatch",
    "LegacyResNetOpponent",
    "build_legacy_candidate_batch",
    "dump_engine_observations",
    "select_best_moves",
]
