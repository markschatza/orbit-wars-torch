"""Generate Orbit Wars training rows with the tensor-native engine."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit_wars_torch import (
    FEATURES,
    TorchEngineConfig,
    TorchOrbitWarsEnv,
    build_tensor_candidate_batch,
    build_tensor_feature_cache,
    calibrate_noop_tensor_scores,
    load_tabular_resnet_checkpoint,
    select_tensor_action_rows,
    select_tensor_best_actions,
)


class UCBExplorer:
    """Track selected candidate buckets and add a UCB bonus during generation."""

    def __init__(
        self,
        num_players: int,
        max_steps: int,
        coefficient: float,
        noop_multiplier: float,
        device: torch.device,
    ) -> None:
        self.coefficient = float(coefficient)
        self.noop_multiplier = float(noop_multiplier)
        self.total_visits = 0
        self.counts = torch.zeros(
            (num_players, max_steps + 1, 13),
            dtype=torch.float32,
            device=device,
        )

    def _keys(self, batch, player: torch.Tensor, step_count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        player_key = player[batch.env_index].to(torch.long)
        step_key = step_count[batch.env_index].to(torch.long).clamp(min=0, max=self.counts.shape[1] - 1)

        tactic_key = batch.tactic_id.to(torch.long).clamp(min=0, max=self.counts.shape[2] - 1)
        return player_key, step_key, tactic_key

    def score(
        self,
        batch,
        base_scores: torch.Tensor,
        player: torch.Tensor,
        step_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.coefficient <= 0.0 or batch.num_rows == 0:
            zeros = torch.zeros_like(base_scores)
            return base_scores, zeros, zeros, zeros

        p, step, bucket = self._keys(batch, player, step_count)
        visits = self.counts[p, step, bucket]
        total = self.counts[p, step].sum(dim=1)
        bonus = self.coefficient * torch.sqrt(
            torch.log(total + 1.0) / (visits + 1.0)
        )
        if self.noop_multiplier != 1.0:
            bonus = torch.where(batch.is_noop, bonus * self.noop_multiplier, bonus)
        return base_scores + bonus, bonus, visits, total

    def update(self, batch, rows: torch.Tensor, player: torch.Tensor, step_count: torch.Tensor) -> None:
        if self.coefficient <= 0.0 or int(rows.numel()) == 0:
            return
        p, step, bucket = self._keys(batch, player, step_count)
        shape = self.counts.shape
        flat_idx = p[rows] * (shape[1] * shape[2]) + step[rows] * shape[2] + bucket[rows]
        self.counts.view(-1).scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=self.counts.dtype))
        self.total_visits += int(rows.numel())


def compute_strengths(engine: TorchOrbitWarsEnv) -> torch.Tensor:
    ft = engine.dtype
    owner = engine.planet_owner
    alive = engine.planet_alive
    ships = engine.planet_ships.to(ft)
    prod = engine.planet_production.to(ft)
    fleet_alive = engine.fleet_alive
    fleet_owner = engine.fleet_owner
    fleet_ships = engine.fleet_ships.to(ft)

    strengths = []
    for player in (0, 1):
        mine = alive & (owner == player)
        my_fleet = fleet_alive & (fleet_owner == player)
        my_strength = (
            100.0 * (prod * mine.to(ft)).sum(dim=1)
            + (ships * mine.to(ft)).sum(dim=1)
            + (fleet_ships * my_fleet.to(ft)).sum(dim=1)
        )
        strengths.append(my_strength)
    return torch.stack(strengths, dim=1)


def compute_values(engine: TorchOrbitWarsEnv) -> torch.Tensor:
    strengths = compute_strengths(engine)
    return strengths / (strengths.sum(dim=1, keepdim=True) + 1.0e-5)
    return torch.stack(values, dim=1)


class SelectedRowBuffer:
    def __init__(self) -> None:
        self.chunks: list[dict[str, np.ndarray]] = []
        self.row_count = 0

    def __len__(self) -> int:
        return self.row_count

    def append(
        self,
        *,
        features: torch.Tensor,
        env_index: torch.Tensor,
        player_id: torch.Tensor,
        step: torch.Tensor,
        tactic_id: torch.Tensor,
        model_score: torch.Tensor,
        selection_score: torch.Tensor,
        ucb_bonus: torch.Tensor,
        ucb_visit_count: torch.Tensor,
        ucb_total_step_visits: torch.Tensor,
        selection_policy: torch.Tensor,
        game_id_base: int,
    ) -> None:
        n = int(features.shape[0])
        if n == 0:
            return
        env_np = env_index.detach().cpu().numpy().astype(np.int32, copy=False)
        env_i64 = env_np.astype(np.int64, copy=False)
        chunk = {
            "features": features.detach().cpu().numpy().astype(np.float32, copy=False),
            "env_idx": env_np,
            "game_id": (np.int64(game_id_base) + env_i64).astype(np.int64, copy=False),
            "step": step.detach().cpu().numpy().astype(np.int16, copy=False),
            "player_id": player_id.detach().cpu().numpy().astype(np.int8, copy=False),
            "tactic_id": tactic_id.detach().cpu().numpy().astype(np.int16, copy=False),
            "model_score": model_score.detach().cpu().numpy().astype(np.float32, copy=False),
            "selection_score": selection_score.detach().cpu().numpy().astype(np.float32, copy=False),
            "ucb_bonus": ucb_bonus.detach().cpu().numpy().astype(np.float32, copy=False),
            "ucb_visit_count": ucb_visit_count.detach().cpu().numpy().astype(np.float32, copy=False),
            "ucb_total_step_visits": ucb_total_step_visits.detach().cpu().numpy().astype(np.float32, copy=False),
            "selection_policy_id": selection_policy.detach().cpu().numpy().astype(np.int8, copy=False),
        }
        self.chunks.append(chunk)
        self.row_count += n

    def write_labeled_parts(
        self,
        output_dir: Path,
        role: str,
        batch_idx: int,
        value_history: list[torch.Tensor],
        strength_history: list[torch.Tensor],
        rewards: torch.Tensor,
        final_values: torch.Tensor,
        final_strengths: torch.Tensor,
        rollout_steps: int,
        chunk_rows: int,
    ) -> list[Path]:
        if self.row_count == 0:
            return []
        output_dir.mkdir(parents=True, exist_ok=True)
        chunk_rows = max(1, int(chunk_rows))
        timestamp = int(time.time())
        values = torch.stack(value_history, dim=0).cpu().numpy()
        strengths = torch.stack(strength_history, dim=0).cpu().numpy()
        rewards_np = rewards.cpu().numpy()
        final_np = final_values.cpu().numpy()
        final_strength_np = final_strengths.cpu().numpy()
        max_step = values.shape[0] - 1
        paths: list[Path] = []
        out_idx = 0
        pending: list[dict[str, np.ndarray]] = []
        pending_rows = 0

        def emit(parts: list[dict[str, np.ndarray]]) -> None:
            nonlocal out_idx, pending_rows
            if not parts:
                return
            merged: dict[str, np.ndarray] = {}
            for key in parts[0]:
                merged[key] = np.concatenate([part[key] for part in parts], axis=0)
            n = int(merged["env_idx"].shape[0])
            env = merged["env_idx"]
            pid = merged["player_id"].astype(np.int64, copy=False)
            step = merged["step"].astype(np.int64, copy=False)
            future_step = np.minimum(step + int(rollout_steps), max_step)
            other_pid = 1 - pid
            player_reward = rewards_np[env, pid]
            other_reward = rewards_np[env, other_pid]
            win = np.where(player_reward > other_reward, 1.0, 0.0).astype(np.float32)
            win = np.where(player_reward == other_reward, 0.5, win).astype(np.float32)
            terminal_score = np.where(
                player_reward > other_reward,
                1.0,
                np.where(player_reward < other_reward, -1.0, 0.0),
            ).astype(np.float32)
            final_for_player = final_np[env, pid].astype(np.float32, copy=False)
            current_my_strength = strengths[step, env, pid].astype(np.float32, copy=False)
            future_my_strength = strengths[future_step, env, pid].astype(np.float32, copy=False)
            current_enemy_strength = strengths[step, env, other_pid].astype(np.float32, copy=False)
            future_enemy_strength = strengths[future_step, env, other_pid].astype(np.float32, copy=False)
            log_strength_growth = np.log(
                (future_my_strength + 1.0) / (current_my_strength + 1.0)
            ).astype(np.float32)
            log_enemy_strength_growth = np.log(
                (future_enemy_strength + 1.0) / (current_enemy_strength + 1.0)
            ).astype(np.float32)
            log_growth_advantage = (log_strength_growth - log_enemy_strength_growth).astype(np.float32)
            target_after_rollout = (0.7 * log_strength_growth + 0.3 * terminal_score).astype(np.float32)

            data = {
                "game_id": merged["game_id"],
                "step": merged["step"],
                "player_id": merged["player_id"],
                "value_after_rollout": (0.7 * values[future_step, env, pid] + 0.3 * win).astype(np.float32),
                "target_before_action": np.zeros(n, dtype=np.float32),
                "target_after_rollout": target_after_rollout,
                "log_strength_growth_40": log_strength_growth,
                "log_enemy_strength_growth_40": log_enemy_strength_growth,
                "log_growth_advantage_40": log_growth_advantage,
                "terminal_score": terminal_score,
                "strength_before_action": current_my_strength,
                "enemy_strength_before_action": current_enemy_strength,
                "strength_at_future_step": future_my_strength,
                "enemy_strength_at_future_step": future_enemy_strength,
                "tactic_id": merged["tactic_id"],
                "selection_policy": np.where(
                    merged["selection_policy_id"] == 3,
                    "random",
                    np.where(
                        merged["selection_policy_id"] == 2,
                        "epsilon",
                        np.where(merged["selection_policy_id"] == 1, "ucb", "greedy"),
                    ),
                ),
                "model_score": merged["model_score"],
                "selection_score": merged["selection_score"],
                "ucb_bonus": merged["ucb_bonus"],
                "ucb_visit_count": merged["ucb_visit_count"],
                "ucb_total_step_visits": merged["ucb_total_step_visits"],
            }
            feature_matrix = merged["features"]
            for feature_idx, name in enumerate(FEATURES):
                data[name] = feature_matrix[:, feature_idx]
            data.update(
                {
                    "terminal_reward": player_reward.astype(np.int16, copy=False),
                    "terminal_win": win,
                    "terminal_draw": (rewards_np[env, 0] == rewards_np[env, 1]).astype(np.float32),
                    "terminal_label_source": np.full(n, "tensor_terminal", dtype=object),
                    "terminal_final_value": final_for_player,
                    "early_stop_triggered": np.zeros(n, dtype=bool),
                    "early_stop_step": np.full(n, -1, dtype=np.int16),
                    "early_stop_player": np.full(n, -1, dtype=np.int8),
                    "early_stop_value": np.full(n, np.nan, dtype=np.float32),
                    "early_stop_audit_sample": np.ones(n, dtype=bool),
                    "early_stop_rate": np.zeros(n, dtype=np.float32),
                    "early_stop_min_step": np.full(n, -1, dtype=np.int16),
                    "early_stop_threshold": np.full(n, np.nan, dtype=np.float32),
                    "early_stop_hold_steps": np.full(n, -1, dtype=np.int16),
                    "final_value_p0": final_np[env, 0].astype(np.float32, copy=False),
                    "final_value_p1": final_np[env, 1].astype(np.float32, copy=False),
                    "final_strength_p0": final_strength_np[env, 0].astype(np.float32, copy=False),
                    "final_strength_p1": final_strength_np[env, 1].astype(np.float32, copy=False),
                }
            )
            path = output_dir / f"{role}_batch_{batch_idx:05d}_part_{out_idx:04d}_{timestamp}.parquet"
            pd.DataFrame(data).to_parquet(path, index=False)
            paths.append(path)
            out_idx += 1
            pending_rows = 0

        for chunk in self.chunks:
            start = 0
            chunk_len = int(chunk["env_idx"].shape[0])
            while start < chunk_len:
                take = min(chunk_len - start, chunk_rows - pending_rows)
                part = {key: value[start : start + take] for key, value in chunk.items()}
                pending.append(part)
                pending_rows += take
                start += take
                if pending_rows >= chunk_rows:
                    emit(pending)
                    pending = []
        emit(pending)
        return paths


@torch.no_grad()
def choose_and_record(
    engine,
    predictor,
    player,
    game_id_base,
    rows: SelectedRowBuffer,
    targets_per_source,
    explorer=None,
    epsilon: float = 0.0,
    noop_epsilon_multiplier: float = 1.0,
    record_rows: bool = True,
    random_policy: bool = False,
):
    cache = build_tensor_feature_cache(engine, player)
    batch = build_tensor_candidate_batch(
        engine,
        player,
        targets_per_source=targets_per_source,
        cache=cache,
    )
    if batch.num_rows == 0:
        return None, 0
    if random_policy:
        scores = torch.zeros((batch.num_rows,), dtype=batch.features.dtype, device=batch.features.device)
        selection_scores = torch.rand_like(scores)
        if noop_epsilon_multiplier != 1.0:
            selection_scores = torch.where(
                batch.is_noop,
                selection_scores * float(noop_epsilon_multiplier),
                selection_scores,
            )
        ucb_bonus = torch.zeros_like(scores)
        visit_counts = torch.zeros_like(scores)
        total_counts = torch.zeros_like(scores)
        policy_id_by_row = torch.full_like(batch.tactic_id, 3, dtype=torch.int8)
        action_scores = selection_scores
    else:
        scores = predictor.predict_tensor(batch.features)
        scores = calibrate_noop_tensor_scores(batch, scores, predictor.target)
        if explorer:
            selection_scores, ucb_bonus, visit_counts, total_counts = explorer.score(batch, scores, player, engine.step_count)
        else:
            selection_scores = scores
            ucb_bonus = torch.zeros_like(scores)
            visit_counts = torch.zeros_like(scores)
            total_counts = torch.zeros_like(scores)
        policy_id_by_row = torch.full_like(batch.tactic_id, 1 if explorer and explorer.coefficient > 0.0 else 0, dtype=torch.int8)
        action_scores = selection_scores
    if (not random_policy) and epsilon > 0.0:
        group = batch.env_index * engine.P + batch.source_slot
        explore_group = torch.rand((engine.B * engine.P,), device=batch.features.device) < float(epsilon)
        explore_row = explore_group[group]
        random_scores = torch.rand_like(selection_scores)
        if noop_epsilon_multiplier != 1.0:
            random_scores = torch.where(
                batch.is_noop,
                random_scores * float(noop_epsilon_multiplier),
                random_scores,
            )
        action_scores = torch.where(explore_row, random_scores, selection_scores)
        policy_id_by_row = torch.where(explore_row, torch.full_like(policy_id_by_row, 2), policy_id_by_row)
    best_rows = select_tensor_action_rows(
        batch,
        action_scores,
        engine.B,
        engine.P,
        deduplicate_targets=True,
        include_noop=True,
    )
    actions = select_tensor_best_actions(batch, action_scores, engine.B, engine.P)
    if explorer and not random_policy:
        explorer.update(batch, best_rows, player, engine.step_count)

    if record_rows:
        best_env = batch.env_index[best_rows]
        rows.append(
            features=batch.features[best_rows],
            env_index=best_env,
            player_id=player[best_env],
            step=engine.step_count[best_env],
            tactic_id=batch.tactic_id[best_rows],
            model_score=scores[best_rows],
            selection_score=selection_scores[best_rows],
            ucb_bonus=ucb_bonus[best_rows],
            ucb_visit_count=visit_counts[best_rows],
            ucb_total_step_visits=total_counts[best_rows],
            selection_policy=policy_id_by_row[best_rows],
            game_id_base=game_id_base,
        )
    return actions.as_engine_dict(), batch.num_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate tensor-native Orbit Wars training data.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--duration-minutes", type=float, default=20.0)
    parser.add_argument("--episode-steps", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=40)
    parser.add_argument("--record-until-step", type=int, default=0, help="Only write selected-action rows before this step; 0 records every step.")
    parser.add_argument("--targets-per-source", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=421000)
    parser.add_argument("--role", default="local")
    parser.add_argument("--log-every-seconds", type=float, default=60.0)
    parser.add_argument("--ucb-coefficient", type=float, default=0.15, help="UCB exploration bonus coefficient; 0 disables UCB.")
    parser.add_argument("--noop-ucb-multiplier", type=float, default=10.0, help="Multiplier applied to the UCB bonus for no-op candidates.")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Per env/source epsilon-greedy random candidate selection rate.")
    parser.add_argument("--noop-epsilon-multiplier", type=float, default=1.25, help="Multiplier applied to random epsilon scores for no-op candidates.")
    parser.add_argument("--random-policy", action="store_true", help="Ignore checkpoint scores and choose random candidates for every source.")
    parser.add_argument("--stop-file", type=Path, default=None, help="If present, finish the current batch, write it, then exit.")
    parser.add_argument("--max-batches", type=int, default=0, help="Stop after this many written batches; 0 means duration-limited.")
    parser.add_argument("--write-chunk-rows", type=int, default=250_000, help="Maximum selected rows per parquet file.")
    args = parser.parse_args()

    device = torch.device(args.device)
    if not args.random_policy and args.checkpoint is None:
        parser.error("--checkpoint is required unless --random-policy is set")
    predictor = None if args.random_policy else load_tabular_resnet_checkpoint(args.checkpoint, device=args.device)
    engine = TorchOrbitWarsEnv(
        TorchEngineConfig(
            num_envs=args.num_envs,
            episode_steps=args.episode_steps,
            comet_pool_threshold=args.num_envs + 1,
            device=device,
            )
    )
    explorer = UCBExplorer(2, args.episode_steps, args.ucb_coefficient, args.noop_ucb_multiplier, device)

    deadline = time.perf_counter() + args.duration_minutes * 60.0
    start = time.perf_counter()
    next_log = start + args.log_every_seconds
    batch_idx = 0
    total_rows = 0
    total_candidates = 0

    print(
        f"tensor_generate_training_data role={args.role} checkpoint={args.checkpoint} "
            f"num_envs={args.num_envs} duration_minutes={args.duration_minutes} "
            f"ucb_coefficient={args.ucb_coefficient} noop_ucb_multiplier={args.noop_ucb_multiplier} "
            f"epsilon={args.epsilon} noop_epsilon_multiplier={args.noop_epsilon_multiplier} "
            f"random_policy={args.random_policy} "
        f"output_dir={args.output_dir}",
        flush=True,
    )

    try:
        while time.perf_counter() < deadline:
            if args.max_batches and batch_idx >= args.max_batches:
                break
            if args.stop_file is not None and args.stop_file.exists():
                print(json.dumps({"type": "stop_requested", "role": args.role, "when": "before_batch"}), flush=True)
                break
            seeds = [args.seed + batch_idx * args.num_envs + i for i in range(args.num_envs)]
            game_id_base = args.seed * 1_000_000 + batch_idx * args.num_envs
            engine.reset(seeds)
            rows = SelectedRowBuffer()
            value_history = [compute_values(engine).detach()]
            strength_history = [compute_strengths(engine).detach()]
            player0 = torch.zeros((args.num_envs,), dtype=torch.long, device=device)
            player1 = torch.ones((args.num_envs,), dtype=torch.long, device=device)

            for _ in range(args.episode_steps):
                if all(engine._done_cpu):
                    break
                record_rows = args.record_until_step <= 0 or int(engine.step_count.max().item()) < args.record_until_step
                actions0, cand0 = choose_and_record(
                    engine, predictor, player0, game_id_base, rows, args.targets_per_source, explorer, args.epsilon, args.noop_epsilon_multiplier, record_rows, args.random_policy
                )
                actions1, cand1 = choose_and_record(
                    engine, predictor, player1, game_id_base, rows, args.targets_per_source, explorer, args.epsilon, args.noop_epsilon_multiplier, record_rows, args.random_policy
                )
                total_candidates += cand0 + cand1
                engine.step_tensor_actions([actions0, actions1])
                value_history.append(compute_values(engine).detach())
                strength_history.append(compute_strengths(engine).detach())

                now = time.perf_counter()
                if now >= next_log:
                    elapsed = max(now - start, 1.0e-12)
                    print(
                        json.dumps(
                            {
                                "type": "progress",
                                "role": args.role,
                                "batch": batch_idx,
                                "step": int(engine.step_count.max().item()),
                                "rows_pending": len(rows),
                                "rows_written": total_rows,
                                "candidates": total_candidates,
                                "ucb_total_visits": explorer.total_visits,
                                "elapsed_seconds": elapsed,
                                "rows_per_second": (total_rows + len(rows)) / elapsed,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    next_log = now + args.log_every_seconds
                if now >= deadline:
                    break

            final_values = compute_values(engine)
            final_strengths = compute_strengths(engine)
            paths = rows.write_labeled_parts(
                args.output_dir,
                args.role,
                batch_idx,
                value_history,
                strength_history,
                engine.rewards.detach(),
                final_values.detach(),
                final_strengths.detach(),
                args.rollout_steps,
                args.write_chunk_rows,
            )
            total_rows += len(rows)
            print(
                json.dumps(
                    {
                        "type": "batch",
                        "role": args.role,
                        "batch": batch_idx,
                        "rows": len(rows),
                        "paths": [str(path) for path in paths],
                        "total_rows": total_rows,
                        "ucb_total_visits": explorer.total_visits,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            batch_idx += 1
            if args.stop_file is not None and args.stop_file.exists():
                print(json.dumps({"type": "stop_requested", "role": args.role, "when": "after_batch"}), flush=True)
                break
    finally:
        engine.close()

    print(
        json.dumps(
            {
                "type": "summary",
                "role": args.role,
                "batches": batch_idx,
                "rows": total_rows,
                "candidates": total_candidates,
                "ucb_total_visits": explorer.total_visits,
                "elapsed_seconds": time.perf_counter() - start,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
