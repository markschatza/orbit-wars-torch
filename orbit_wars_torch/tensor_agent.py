"""Tensor-native candidate generation for the 59-feature Orbit Wars model.

This is the fast path. It intentionally lives next to `legacy_agent.py`: the
legacy bridge preserves the current Python feature behavior, while this module
builds an approximate but schema-compatible candidate slate directly from the
batched Torch engine tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .interfaces import Move, Opponent
from .resnet_model import TabularResNetPredictor

CENTER = 50.0
BOARD_SIZE = 100.0
ROTATION_RADIUS_LIMIT = 50.0
SUN_RADIUS = 10.0
MAX_FLEET_SPEED = 6.0
NOOP_PRIOR = 0.95
ACTIVE_PRIOR = 0.05


@dataclass(slots=True)
class TensorCandidateBatch:
    features: torch.Tensor
    env_index: torch.Tensor
    source_slot: torch.Tensor
    source_id: torch.Tensor
    target_slot: torch.Tensor
    target_id: torch.Tensor
    move_source_id: torch.Tensor
    move_angle: torch.Tensor
    move_ships: torch.Tensor
    tactic_id: torch.Tensor
    is_noop: torch.Tensor
    is_reinforcement: torch.Tensor
    expected_defenders: torch.Tensor
    estimated_travel_time: torch.Tensor
    source_dist_to_enemy_centroid: torch.Tensor
    source_orbiting: torch.Tensor
    rows_per_env: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.features.shape[0])


@dataclass(slots=True)
class TensorActionBatch:
    env_index: torch.Tensor
    source_slot: torch.Tensor
    source_id: torch.Tensor
    angle: torch.Tensor
    ships: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.env_index.numel())

    def as_engine_dict(self) -> dict[str, torch.Tensor]:
        return {
            "env_index": self.env_index,
            "source_slot": self.source_slot,
            "source_id": self.source_id,
            "angle": self.angle,
            "ships": self.ships,
        }


@dataclass(slots=True)
class TensorFeatureCache:
    orbiting: torch.Tensor
    global_features: torch.Tensor
    neutral_counts: torch.Tensor
    nearby_features: torch.Tensor
    fleet_dest_slot: torch.Tensor
    fleet_arrival_step: torch.Tensor


def build_tensor_feature_cache(engine: Any, player_per_env: torch.Tensor) -> TensorFeatureCache:
    player = player_per_env.to(device=engine.device, dtype=torch.long)
    orbiting = _orbiting_mask(engine)
    fleet_dest_slot, fleet_arrival_step = _fleet_destination_projection(engine)
    return TensorFeatureCache(
        orbiting=orbiting,
        global_features=_global_features(engine, player),
        neutral_counts=_neutral_counts(engine, orbiting),
        nearby_features=_nearby_feature_map(engine, player, orbiting),
        fleet_dest_slot=fleet_dest_slot,
        fleet_arrival_step=fleet_arrival_step,
    )


def build_tensor_candidate_batch(
    engine: Any,
    player_per_env: torch.Tensor,
    *,
    targets_per_source: int = 8,
    ship_fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    include_needed: bool = True,
    include_noop: bool = True,
    cache: TensorFeatureCache | None = None,
) -> TensorCandidateBatch:
    """Build a schema-compatible candidate batch with tensor operations."""

    device = engine.device
    ft = engine.dtype
    B, P = engine.B, engine.P
    player = player_per_env.to(device=device, dtype=torch.long)
    player_b = player[:, None]

    alive = engine.planet_alive
    owner = engine.planet_owner
    planet_id = engine.planet_id
    px = engine.planet_x
    py = engine.planet_y
    radius = engine.planet_radius
    ships = engine.planet_ships.to(ft)
    prod = engine.planet_production.to(ft)

    my_mask = alive & (owner == player_b)
    src_env, src_slot = my_mask.nonzero(as_tuple=True)
    source_count = int(src_env.numel())
    if source_count == 0:
        return _empty_batch(engine)

    src_player = player[src_env]
    src_x = px[src_env, src_slot]
    src_y = py[src_env, src_slot]
    src_ships = ships[src_env, src_slot]
    src_prod = prod[src_env, src_slot]
    src_id = planet_id[src_env, src_slot]

    all_x = px[src_env]
    all_y = py[src_env]
    all_owner = owner[src_env]
    all_alive = alive[src_env]
    all_ships = ships[src_env]
    all_prod = prod[src_env]
    all_radius = radius[src_env]
    all_id = planet_id[src_env]
    if cache is None:
        cache = build_tensor_feature_cache(engine, player)
    all_orbiting = cache.orbiting[src_env]

    dist_all = torch.sqrt((all_x - src_x[:, None]).square() + (all_y - src_y[:, None]).square()).clamp_min(1e-6)
    slot_arange = torch.arange(P, device=device)
    not_self = slot_arange[None, :] != src_slot[:, None]
    enemy_mask = all_alive & not_self & (all_owner >= 0) & (all_owner != src_player[:, None])
    neutral_mask = all_alive & not_self & (all_owner == -1)
    other_mask = all_alive & not_self & (all_owner != src_player[:, None])
    friendly_mask = all_alive & not_self & (all_owner == src_player[:, None])
    static_mask = ~all_orbiting
    orbit_mask = all_orbiting
    unavailable = torch.full_like(dist_all, 1.0e9)

    def argmin_slot(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(mask, values, unavailable)
        best_val, best_slot = torch.min(masked, dim=1)
        return best_slot, best_val < 1.0e8

    def argmax_slot(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(mask, values, torch.full_like(values, -1.0e9))
        best_val, best_slot = torch.max(masked, dim=1)
        return best_slot, best_val > -1.0e8

    rep_ships = torch.clamp((src_ships * 0.5).floor(), min=1.0)
    target_slot_all = torch.arange(P, dtype=torch.long, device=device).view(1, P).expand(source_count, P)
    _, rep_time, _, rep_end_x, rep_end_y = _lead_angle_time(
        engine,
        src_env[:, None].expand(source_count, P),
        src_x[:, None].expand(source_count, P),
        src_y[:, None].expand(source_count, P),
        target_slot_all,
        all_radius,
        rep_ships[:, None].expand(source_count, P),
        horizon=30,
    )
    sun_clear_rep = ~segment_crosses_sun(src_x[:, None], src_y[:, None], rep_end_x, rep_end_y)
    reachable = (rep_time <= 30.0) & sun_clear_rep
    my_count = my_mask.sum(dim=1).clamp_min(1).to(ft)
    my_cx = (px * my_mask.to(ft)).sum(dim=1) / my_count
    my_cy = (py * my_mask.to(ft)).sum(dim=1) / my_count
    enemy_all = alive & (owner >= 0) & (owner != player_b)
    enemy_count = enemy_all.sum(dim=1).clamp_min(1).to(ft)
    enemy_cx = torch.where(
        enemy_all.any(dim=1),
        (px * enemy_all.to(ft)).sum(dim=1) / enemy_count,
        torch.full((B,), CENTER, dtype=ft, device=device),
    )
    enemy_cy = torch.where(
        enemy_all.any(dim=1),
        (py * enemy_all.to(ft)).sum(dim=1) / enemy_count,
        torch.full((B,), CENTER, dtype=ft, device=device),
    )
    efficiency = _expansion_efficiency(all_prod, all_ships, rep_time)
    frontier_dist = torch.sqrt((all_x - my_cx[src_env, None]).square() + (all_y - my_cy[src_env, None]).square())
    deep_dist = torch.sqrt((all_x - enemy_cx[src_env, None]).square() + (all_y - enemy_cy[src_env, None]).square())

    target_slots: list[torch.Tensor] = []
    target_valids: list[torch.Tensor] = []
    tactic_ids: list[torch.Tensor] = []

    def append_tactic(tactic_id_value: int, slots: torch.Tensor, valid: torch.Tensor) -> None:
        target_slots.append(slots)
        target_valids.append(valid)
        tactic_ids.append(torch.full_like(slots, tactic_id_value, dtype=torch.long))

    append_tactic(1, *argmin_slot(dist_all, enemy_mask & static_mask))
    append_tactic(2, *argmin_slot(dist_all, enemy_mask & orbit_mask))
    append_tactic(3, *argmax_slot(efficiency, enemy_mask & static_mask & reachable))
    append_tactic(4, *argmax_slot(efficiency, enemy_mask & orbit_mask & reachable))
    append_tactic(5, *argmax_slot(efficiency, neutral_mask & static_mask & reachable))
    append_tactic(6, *argmax_slot(efficiency, neutral_mask & orbit_mask & reachable))
    append_tactic(7, *argmin_slot(frontier_dist, other_mask))
    append_tactic(8, *argmin_slot(deep_dist, other_mask))
    append_tactic(9, *argmin_slot(deep_dist, friendly_mask))
    incoming_friend_all, incoming_enemy_all = _incoming_totals_for_player(engine, cache, player)
    all_incoming_friend = incoming_friend_all[src_env]
    all_incoming_enemy = incoming_enemy_all[src_env]
    friend_defense = all_ships + all_incoming_friend
    defend_vulnerability = all_incoming_enemy / (friend_defense + 1.0)
    defend_eff = (all_prod.clamp_min(1.0) * defend_vulnerability) / rep_time.clamp_min(1.0)
    append_tactic(10, *argmax_slot(defend_eff, friendly_mask & reachable))
    append_tactic(11, *argmin_slot(dist_all, friendly_mask & orbit_mask))

    target_slot = torch.stack(target_slots, dim=1)
    target_present = torch.stack(target_valids, dim=1)
    tactic_id = torch.stack(tactic_ids, dim=1)
    target_present = _dedupe_tactic_targets(target_slot, target_present)
    top_k = target_slot.shape[1]

    tgt_x = torch.gather(all_x, 1, target_slot)
    tgt_y = torch.gather(all_y, 1, target_slot)
    tgt_owner = torch.gather(all_owner, 1, target_slot)
    tgt_ships = torch.gather(all_ships, 1, target_slot)
    tgt_prod = torch.gather(all_prod, 1, target_slot)
    tgt_radius = torch.gather(all_radius, 1, target_slot)
    tgt_id = torch.gather(all_id, 1, target_slot)
    tgt_orbiting = torch.gather(all_orbiting, 1, target_slot)

    ship_options = [
        torch.clamp((src_ships[:, None] * frac).floor(), min=1.0).expand(source_count, top_k)
        for frac in ship_fractions
    ]
    if include_needed:
        needed = torch.where(tgt_owner != src_player[:, None], tgt_ships + 1.0, torch.clamp(src_ships[:, None] * 0.5, min=1.0))
        ship_options.append(needed)
    ship_opts = torch.stack(ship_options, dim=2).floor()
    S = ship_opts.shape[2]

    src_x_c = src_x[:, None, None].expand(source_count, top_k, S)
    src_y_c = src_y[:, None, None].expand(source_count, top_k, S)
    src_ships_c = src_ships[:, None, None].expand(source_count, top_k, S)
    src_prod_c = src_prod[:, None, None].expand(source_count, top_k, S)
    src_player_c = src_player[:, None, None].expand(source_count, top_k, S)
    src_env_c = src_env[:, None, None].expand(source_count, top_k, S)
    src_id_c = src_id[:, None, None].expand(source_count, top_k, S)

    tgt_x_c = tgt_x[:, :, None].expand(source_count, top_k, S)
    tgt_y_c = tgt_y[:, :, None].expand(source_count, top_k, S)
    tgt_owner_c = tgt_owner[:, :, None].expand(source_count, top_k, S)
    tgt_ships_c = tgt_ships[:, :, None].expand(source_count, top_k, S)
    tgt_prod_c = tgt_prod[:, :, None].expand(source_count, top_k, S)
    tgt_radius_c = tgt_radius[:, :, None].expand(source_count, top_k, S)
    tgt_slot_c = target_slot[:, :, None].expand(source_count, top_k, S)
    tgt_orbiting_c = tgt_orbiting[:, :, None].expand(source_count, top_k, S)
    tactic_id_c = tactic_id[:, :, None].expand(source_count, top_k, S)

    ships_sent = ship_opts
    speed = fleet_speed(ships_sent)
    angle, est_time, distance, aim_x, aim_y = _lead_angle_time(
        engine,
        src_env_c,
        src_x_c,
        src_y_c,
        tgt_slot_c,
        tgt_radius_c,
        ships_sent,
        horizon=30,
    )
    sun_clear = ~segment_crosses_sun(src_x_c, src_y_c, aim_x, aim_y)

    attack = tgt_owner_c != src_player_c
    target_incoming = _incoming_to_slots(
        engine,
        cache,
        src_env_c.reshape(-1),
        tgt_slot_c.reshape(-1),
        src_player_c.reshape(-1),
        arrival_cutoff=est_time.reshape(-1),
    )
    target_enemy_pre = target_incoming[0].reshape(source_count, top_k, S)
    target_enemy_post = target_incoming[1].reshape(source_count, top_k, S)
    target_friend_pre = target_incoming[2].reshape(source_count, top_k, S)
    target_friend_post = target_incoming[3].reshape(source_count, top_k, S)
    expected_defenders = (
        tgt_ships_c
        + torch.where((tgt_owner_c >= 0) & attack, tgt_prod_c * est_time, torch.zeros_like(tgt_prod_c))
        + torch.where(attack, target_enemy_pre - target_friend_pre, torch.zeros_like(tgt_prod_c))
    ).clamp_min(0.0)
    min_source_ships = torch.minimum(torch.full_like(src_prod_c, 20.0), src_prod_c * 3.0)
    source_gate = torch.where(attack, src_ships_c >= min_source_ships, torch.ones_like(attack, dtype=torch.bool))
    min_speed = torch.minimum(
        torch.full_like(est_time, 3.5),
        1.5 + 2.0 * (engine.step_count[src_env_c].to(ft) / 200.0),
    )
    is_feasible_capture = ships_sent >= expected_defenders
    is_fast_enough = (speed >= min_speed) | (distance <= 15.0)
    feasible = torch.where(attack, is_feasible_capture | is_fast_enough, speed >= 1.2)
    valid = (
        target_present[:, :, None]
        & (ships_sent > 0)
        & (ships_sent <= src_ships_c)
        & source_gate
        & sun_clear
        & (est_time <= torch.where(attack, torch.full_like(est_time, 15.0), torch.full_like(est_time, 30.0)))
        & feasible
    )

    flat_valid = valid.reshape(-1)
    if not bool(flat_valid.any()):
        return _empty_batch(engine)

    flat_env = src_env_c.reshape(-1)[flat_valid]
    flat_source_id = src_id_c.reshape(-1)[flat_valid]
    flat_source_slot = src_slot[:, None, None].expand(source_count, top_k, S).reshape(-1)[flat_valid]
    flat_target_slot = tgt_slot_c.reshape(-1)[flat_valid]
    flat_target_id = torch.gather(all_id, 1, target_slot)[:, :, None].expand(source_count, top_k, S).reshape(-1)[flat_valid]
    flat_source_player = src_player_c.reshape(-1)[flat_valid]
    flat_source_ships = src_ships_c.reshape(-1)[flat_valid]
    flat_source_prod = src_prod_c.reshape(-1)[flat_valid]
    flat_target_ships = tgt_ships_c.reshape(-1)[flat_valid]
    flat_target_prod = tgt_prod_c.reshape(-1)[flat_valid]
    flat_target_owner = tgt_owner_c.reshape(-1)[flat_valid].to(ft)
    flat_distance = distance.reshape(-1)[flat_valid]
    flat_ships_sent = ships_sent.reshape(-1)[flat_valid]
    flat_est_time = est_time.reshape(-1)[flat_valid]
    flat_angle = angle.reshape(-1)[flat_valid]
    flat_expected_defenders = expected_defenders.reshape(-1)[flat_valid]
    flat_target_orbiting = tgt_orbiting_c.reshape(-1)[flat_valid]
    flat_target_enemy_pre = target_enemy_pre.reshape(-1)[flat_valid]
    flat_target_enemy_post = target_enemy_post.reshape(-1)[flat_valid]
    flat_target_friend_pre = target_friend_pre.reshape(-1)[flat_valid]
    flat_target_friend_post = target_friend_post.reshape(-1)[flat_valid]
    flat_source_enemy, flat_source_friend = _incoming_to_slots(
        engine,
        cache,
        flat_env,
        flat_source_slot,
        flat_source_player,
    )
    flat_is_reinforcement = (tgt_owner_c == src_player_c).reshape(-1)[flat_valid]
    flat_tactic_id = tactic_id_c.reshape(-1)[flat_valid].to(torch.long)

    global_features = cache.global_features
    gf = global_features[flat_env]
    value_before = gf[:, 5]
    progress = (
        engine.step_count[flat_env].to(ft) / max(1.0, float(engine.cfg.episode_steps))
    ).clamp(0.0, 1.0)

    source_near = cache.nearby_features[flat_env, flat_source_slot]
    target_near = cache.nearby_features[flat_env, flat_target_slot]
    neutral_counts = cache.neutral_counts[flat_env]
    top_eff = _top_efficiency_features_from_map(
        efficiency,
        enemy_mask,
        friendly_mask,
        neutral_mask,
        static_mask,
        orbit_mask,
    )
    top_eff_flat = top_eff.reshape(source_count, 1, 1, 14).expand(source_count, top_k, S, 14).reshape(-1, 14)[flat_valid]
    orbit_context = _target_orbit_centroid_context(
        engine,
        flat_env,
        flat_target_slot,
        flat_target_orbiting,
        my_cx,
        my_cy,
        enemy_cx,
        enemy_cy,
    )

    zero = torch.zeros_like(flat_distance)
    features = torch.stack(
        [
            flat_source_ships,
            flat_target_ships,
            flat_target_prod,
            flat_distance,
            flat_target_owner,
            flat_ships_sent,
            flat_ships_sent / flat_source_ships.clamp_min(1.0),
            flat_ships_sent - flat_target_ships,
            flat_est_time,
            value_before,
            flat_target_enemy_pre,
            flat_target_enemy_post,
            flat_target_friend_pre,
            flat_target_friend_post,
            flat_source_enemy,
            flat_source_friend,
            flat_source_prod,
            gf[:, 0],
            gf[:, 1],
            gf[:, 2],
            gf[:, 3],
            gf[:, 4],
            source_near[:, 0],
            source_near[:, 1],
            source_near[:, 2],
            source_near[:, 3],
            source_near[:, 4],
            source_near[:, 5],
            source_near[:, 6],
            source_near[:, 7],
            source_near[:, 8],
            source_near[:, 9],
            target_near[:, 0],
            target_near[:, 1],
            target_near[:, 2],
            target_near[:, 3],
            target_near[:, 4],
            target_near[:, 5],
            target_near[:, 6],
            target_near[:, 7],
            target_near[:, 8],
            target_near[:, 9],
            neutral_counts[:, 0],
            neutral_counts[:, 1],
            top_eff_flat[:, 0],
            top_eff_flat[:, 1],
            top_eff_flat[:, 2],
            top_eff_flat[:, 3],
            top_eff_flat[:, 4],
            top_eff_flat[:, 5],
            top_eff_flat[:, 6],
            top_eff_flat[:, 7],
            top_eff_flat[:, 8],
            top_eff_flat[:, 9],
            top_eff_flat[:, 10],
            top_eff_flat[:, 11],
                top_eff_flat[:, 12],
                top_eff_flat[:, 13],
                progress,
                flat_target_orbiting.to(ft),
                cache.orbiting[flat_env, flat_source_slot].to(ft),
                orbit_context[:, 0],
                orbit_context[:, 1],
                orbit_context[:, 2],
                orbit_context[:, 3],
                orbit_context[:, 4],
                orbit_context[:, 5],
                orbit_context[:, 6],
                orbit_context[:, 7],
            ],
            dim=1,
        ).to(torch.float32)

    flat_is_noop = torch.zeros_like(flat_env, dtype=torch.bool)
    flat_source_orbiting = cache.orbiting[flat_env, flat_source_slot]

    if include_noop:
        noop_target_near = torch.zeros((source_count, 10), dtype=ft, device=device)
        noop_target_near[:, 2:6] = 150.0
        noop_gf = global_features[src_env]
        noop_neutral_counts = cache.neutral_counts[src_env]
        noop_top_eff_flat = top_eff
        noop_zero = torch.zeros((source_count,), dtype=ft, device=device)
        noop_source_enemy, noop_source_friend = _incoming_to_slots(
            engine,
            cache,
            src_env,
            src_slot,
            src_player,
        )
        noop_progress = (
            engine.step_count[src_env].to(ft) / max(1.0, float(engine.cfg.episode_steps))
        ).clamp(0.0, 1.0)
        noop_orbit_context = torch.zeros((source_count, 8), dtype=ft, device=device)
        noop_features = torch.stack(
            [
                src_ships,
                noop_zero,
                noop_zero,
                noop_zero,
                torch.full_like(noop_zero, -2.0),
                noop_zero,
                noop_zero,
                noop_zero,
                noop_zero,
                noop_gf[:, 5],
                noop_zero,
                noop_zero,
                noop_zero,
                noop_zero,
                noop_source_enemy,
                noop_source_friend,
                src_prod,
                noop_gf[:, 0],
                noop_gf[:, 1],
                noop_gf[:, 2],
                noop_gf[:, 3],
                noop_gf[:, 4],
                cache.nearby_features[src_env, src_slot, 0],
                cache.nearby_features[src_env, src_slot, 1],
                cache.nearby_features[src_env, src_slot, 2],
                cache.nearby_features[src_env, src_slot, 3],
                cache.nearby_features[src_env, src_slot, 4],
                cache.nearby_features[src_env, src_slot, 5],
                cache.nearby_features[src_env, src_slot, 6],
                cache.nearby_features[src_env, src_slot, 7],
                cache.nearby_features[src_env, src_slot, 8],
                cache.nearby_features[src_env, src_slot, 9],
                noop_target_near[:, 0],
                noop_target_near[:, 1],
                noop_target_near[:, 2],
                noop_target_near[:, 3],
                noop_target_near[:, 4],
                noop_target_near[:, 5],
                noop_target_near[:, 6],
                noop_target_near[:, 7],
                noop_target_near[:, 8],
                noop_target_near[:, 9],
                noop_neutral_counts[:, 0],
                noop_neutral_counts[:, 1],
                noop_top_eff_flat[:, 0],
                noop_top_eff_flat[:, 1],
                noop_top_eff_flat[:, 2],
                noop_top_eff_flat[:, 3],
                noop_top_eff_flat[:, 4],
                noop_top_eff_flat[:, 5],
                noop_top_eff_flat[:, 6],
                noop_top_eff_flat[:, 7],
                noop_top_eff_flat[:, 8],
                noop_top_eff_flat[:, 9],
                noop_top_eff_flat[:, 10],
                noop_top_eff_flat[:, 11],
                noop_top_eff_flat[:, 12],
                noop_top_eff_flat[:, 13],
                noop_progress,
                noop_zero,
                cache.orbiting[src_env, src_slot].to(ft),
                noop_orbit_context[:, 0],
                noop_orbit_context[:, 1],
                noop_orbit_context[:, 2],
                noop_orbit_context[:, 3],
                noop_orbit_context[:, 4],
                noop_orbit_context[:, 5],
                noop_orbit_context[:, 6],
                noop_orbit_context[:, 7],
            ],
            dim=1,
        ).to(torch.float32)
        features = torch.cat([features, noop_features], dim=0)
        flat_env = torch.cat([flat_env, src_env], dim=0)
        flat_source_slot = torch.cat([flat_source_slot, src_slot], dim=0)
        flat_source_id = torch.cat([flat_source_id, src_id], dim=0)
        flat_target_slot = torch.cat([flat_target_slot, torch.full_like(src_slot, -1)], dim=0)
        flat_target_id = torch.cat([flat_target_id, torch.full_like(src_id, -1)], dim=0)
        flat_angle = torch.cat([flat_angle, torch.zeros_like(src_x)], dim=0)
        flat_ships_sent = torch.cat([flat_ships_sent, torch.zeros_like(src_ships)], dim=0)
        flat_tactic_id = torch.cat([flat_tactic_id, torch.zeros_like(src_env, dtype=torch.long)], dim=0)
        flat_is_noop = torch.cat([flat_is_noop, torch.ones_like(src_env, dtype=torch.bool)], dim=0)
        flat_is_reinforcement = torch.cat([flat_is_reinforcement, torch.zeros_like(src_env, dtype=torch.bool)], dim=0)
        flat_target_prod = torch.cat([flat_target_prod, torch.zeros_like(src_prod)], dim=0)
        flat_expected_defenders = torch.cat([flat_expected_defenders, torch.zeros_like(src_ships)], dim=0)
        flat_est_time = torch.cat([flat_est_time, torch.zeros_like(src_ships)], dim=0)
        flat_source_orbiting = torch.cat([flat_source_orbiting, cache.orbiting[src_env, src_slot]], dim=0)
        source_enemy_dist = torch.cat([source_near[:, 1], cache.nearby_features[src_env, src_slot, 1]], dim=0)
    else:
        source_enemy_dist = source_near[:, 1]

    features = _append_slate_context_features(
        features,
        flat_env,
        flat_source_slot,
        flat_target_slot,
        flat_tactic_id,
        flat_is_noop,
        flat_is_reinforcement,
        flat_target_prod=flat_target_prod,
        flat_expected_defenders=flat_expected_defenders,
        flat_est_time=flat_est_time,
        num_envs=B,
        max_planets=P,
    )

    rows_per_env = torch.bincount(flat_env, minlength=B).to(device=device)
    return TensorCandidateBatch(
        features=features,
        env_index=flat_env,
        source_slot=flat_source_slot,
        source_id=flat_source_id,
        target_slot=flat_target_slot,
        target_id=flat_target_id,
        move_source_id=flat_source_id,
        move_angle=flat_angle,
        move_ships=flat_ships_sent.round().to(torch.long),
        tactic_id=flat_tactic_id,
        is_noop=flat_is_noop,
        is_reinforcement=flat_is_reinforcement,
        expected_defenders=flat_expected_defenders,
        estimated_travel_time=flat_est_time,
        source_dist_to_enemy_centroid=source_enemy_dist,
        source_orbiting=flat_source_orbiting,
        rows_per_env=rows_per_env,
    )


def _append_slate_context_features(
    features: torch.Tensor,
    flat_env: torch.Tensor,
    flat_source_slot: torch.Tensor,
    flat_target_slot: torch.Tensor,
    flat_tactic_id: torch.Tensor,
    flat_is_noop: torch.Tensor,
    flat_is_reinforcement: torch.Tensor,
    *,
    flat_target_prod: torch.Tensor,
    flat_expected_defenders: torch.Tensor,
    flat_est_time: torch.Tensor,
    num_envs: int,
    max_planets: int,
) -> torch.Tensor:
    if int(flat_env.numel()) == 0:
        return features
    device = features.device
    dtype = features.dtype
    group = flat_env * max_planets + flat_source_slot
    num_groups = num_envs * max_planets
    active = ~flat_is_noop
    expansion = active & ~flat_is_reinforcement & (flat_target_slot >= 0)
    efficiency = torch.where(
        expansion,
        _expansion_efficiency(flat_target_prod.to(dtype), flat_expected_defenders.to(dtype), flat_est_time.to(dtype)),
        torch.zeros_like(flat_est_time, dtype=dtype),
    )

    neg_inf = torch.full((num_groups,), -torch.inf, dtype=dtype, device=device)
    zero_groups = torch.zeros((num_groups,), dtype=dtype, device=device)
    best_active = neg_inf.clone()
    best_active.scatter_reduce_(0, group, torch.where(active, efficiency, torch.full_like(efficiency, -torch.inf)), reduce="amax", include_self=True)
    best_active = torch.where(torch.isfinite(best_active), best_active, zero_groups)

    best_neutral_static = neg_inf.clone()
    static_eff = torch.where(flat_tactic_id == 5, efficiency, torch.full_like(efficiency, -torch.inf))
    best_neutral_static.scatter_reduce_(0, group, static_eff, reduce="amax", include_self=True)
    best_neutral_static = torch.where(torch.isfinite(best_neutral_static), best_neutral_static, zero_groups)

    best_neutral_orbit = neg_inf.clone()
    orbit_eff = torch.where(flat_tactic_id == 6, efficiency, torch.full_like(efficiency, -torch.inf))
    best_neutral_orbit.scatter_reduce_(0, group, orbit_eff, reduce="amax", include_self=True)
    best_neutral_orbit = torch.where(torch.isfinite(best_neutral_orbit), best_neutral_orbit, zero_groups)

    active_count = torch.zeros((num_groups,), dtype=dtype, device=device)
    active_count.scatter_add_(0, group, active.to(dtype))
    positive_eff_count = torch.zeros((num_groups,), dtype=dtype, device=device)
    positive_eff_count.scatter_add_(0, group, (efficiency > 0.0).to(dtype))

    best_for_row = best_active[group]
    static_for_row = best_neutral_static[group]
    orbit_for_row = best_neutral_orbit[group]
    eps = torch.full_like(best_for_row, 1.0e-6)
    slate_features = torch.stack(
        [
            active_count[group],
            positive_eff_count[group],
            efficiency,
            best_for_row,
            efficiency - best_for_row,
            efficiency / torch.maximum(best_for_row, eps),
            static_for_row,
            orbit_for_row,
            static_for_row - orbit_for_row,
            ((efficiency >= best_for_row - 1.0e-6) & (best_for_row > 0.0)).to(dtype),
        ],
        dim=1,
    )
    return torch.cat([features, slate_features], dim=1)


def _expansion_efficiency(production: torch.Tensor, needed_ships: torch.Tensor, travel_time: torch.Tensor) -> torch.Tensor:
    ships = needed_ships.to(production.dtype).clamp_min(0.0) + 1.0
    time = travel_time.to(production.dtype).clamp_min(0.0) + 1.0
    return production.to(production.dtype) / (ships.pow(1.35) * time)


def _target_orbit_centroid_context(
    engine: Any,
    env_index: torch.Tensor,
    target_slot: torch.Tensor,
    target_orbiting: torch.Tensor,
    friendly_cx: torch.Tensor,
    friendly_cy: torch.Tensor,
    enemy_cx: torch.Tensor,
    enemy_cy: torch.Tensor,
) -> torch.Tensor:
    if int(env_index.numel()) == 0:
        return torch.empty((0, 8), dtype=engine.dtype, device=engine.device)
    device = engine.device
    dtype = engine.dtype
    safe_slot = target_slot.clamp_min(0)
    tx = engine.planet_x[env_index, safe_slot]
    ty = engine.planet_y[env_index, safe_slot]
    omega = engine.angular_velocity[env_index].to(dtype).clamp_min(1.0e-6)
    orbiting = (target_orbiting & (target_slot >= 0)).to(dtype)

    def centroid_features(cx_all: torch.Tensor, cy_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cx = cx_all[env_index].to(dtype)
        cy = cy_all[env_index].to(dtype)
        vx = tx - CENTER
        vy = ty - CENTER
        cvx = cx - CENTER
        cvy = cy - CENTER
        target_angle = torch.atan2(vy, vx)
        centroid_angle = torch.atan2(cvy, cvx)
        phase = torch.remainder(centroid_angle - target_angle, 2.0 * math.pi) / (2.0 * math.pi)
        steps = phase * (2.0 * math.pi) / omega
        target_radius = torch.sqrt(vx.square() + vy.square())
        centroid_radius = torch.sqrt(cvx.square() + cvy.square())
        current_dist = torch.sqrt((tx - cx).square() + (ty - cy).square())
        closest_dist = torch.abs(target_radius - centroid_radius)
        current_minus_closest = current_dist - closest_dist
        return (
            steps * orbiting,
            closest_dist * orbiting,
            current_minus_closest * orbiting,
            phase * orbiting,
        )

    friendly = centroid_features(friendly_cx, friendly_cy)
    enemy = centroid_features(enemy_cx, enemy_cy)
    return torch.stack([friendly[0], friendly[1], friendly[2], friendly[3], enemy[0], enemy[1], enemy[2], enemy[3]], dim=1)


def select_tensor_best_actions(
    batch: TensorCandidateBatch,
    scores: torch.Tensor,
    num_envs: int,
    max_planets: int,
    *,
    deduplicate_targets: bool = True,
) -> TensorActionBatch:
    if batch.num_rows == 0:
        device = batch.features.device
        return TensorActionBatch(
            env_index=torch.empty((0,), dtype=torch.long, device=device),
            source_slot=torch.empty((0,), dtype=torch.long, device=device),
            source_id=torch.empty((0,), dtype=torch.long, device=device),
            angle=torch.empty((0,), dtype=batch.move_angle.dtype, device=device),
            ships=torch.empty((0,), dtype=torch.long, device=device),
        )

    best_rows = select_tensor_action_rows(
        batch,
        scores,
        num_envs,
        max_planets,
        deduplicate_targets=deduplicate_targets,
        include_noop=False,
    )
    if int(best_rows.numel()) == 0:
        return TensorActionBatch(
            env_index=torch.empty((0,), dtype=torch.long, device=scores.device),
            source_slot=torch.empty((0,), dtype=torch.long, device=scores.device),
            source_id=torch.empty((0,), dtype=torch.long, device=scores.device),
            angle=torch.empty((0,), dtype=batch.move_angle.dtype, device=scores.device),
            ships=torch.empty((0,), dtype=torch.long, device=scores.device),
        )
    return TensorActionBatch(
        env_index=batch.env_index[best_rows],
        source_slot=batch.source_slot[best_rows],
        source_id=batch.move_source_id[best_rows],
        angle=batch.move_angle[best_rows],
        ships=batch.move_ships[best_rows],
    )


def select_tensor_action_rows(
    batch: TensorCandidateBatch,
    scores: torch.Tensor,
    num_envs: int,
    max_planets: int,
    *,
    deduplicate_targets: bool = True,
    include_noop: bool = False,
) -> torch.Tensor:
    best_rows = select_tensor_best_rows(batch, scores, num_envs, max_planets)
    if int(best_rows.numel()) == 0:
        return best_rows

    noop_rows = best_rows[batch.is_noop[best_rows]] if include_noop else best_rows.new_empty((0,))
    active_rows = best_rows[~batch.is_noop[best_rows]]
    if deduplicate_targets and int(active_rows.numel()) > 0:
        active_rows = _prune_duplicate_tensor_targets(batch, scores.to(device=batch.features.device), active_rows, max_planets)
    if include_noop:
        return torch.cat([active_rows, noop_rows], dim=0)
    return active_rows


def select_tensor_best_rows(
    batch: TensorCandidateBatch,
    scores: torch.Tensor,
    num_envs: int,
    max_planets: int,
) -> torch.Tensor:
    """Return the chosen candidate row per env/source, including no-op winners."""

    if batch.num_rows == 0:
        return torch.empty((0,), dtype=torch.long, device=batch.features.device)

    scores = scores.to(device=batch.features.device)
    group = batch.env_index * max_planets + batch.source_slot
    num_groups = num_envs * max_planets
    best_scores = torch.full((num_groups,), -torch.inf, dtype=scores.dtype, device=scores.device)
    best_scores.scatter_reduce_(0, group, scores, reduce="amax", include_self=True)
    is_best = scores == best_scores[group]
    row_idx = torch.arange(batch.num_rows, dtype=torch.long, device=scores.device)
    large = torch.full_like(row_idx, batch.num_rows)
    best_rows_by_group = torch.full((num_groups,), batch.num_rows, dtype=torch.long, device=scores.device)
    best_rows_by_group.scatter_reduce_(
        0,
        group,
        torch.where(is_best, row_idx, large),
        reduce="amin",
        include_self=True,
    )
    return best_rows_by_group[best_rows_by_group < batch.num_rows]


def _prune_duplicate_tensor_targets(
    batch: TensorCandidateBatch,
    scores: torch.Tensor,
    rows: torch.Tensor,
    max_planets: int,
) -> torch.Tensor:
    active_attack = (~batch.is_reinforcement[rows]) & (batch.target_slot[rows] >= 0)
    keep = ~active_attack
    attack_rows = rows[active_attack]
    if int(attack_rows.numel()) == 0:
        return rows

    group = batch.env_index[attack_rows] * max_planets + batch.target_slot[attack_rows]
    commitment = (
        scores[attack_rows]
        + 0.015 * (30.0 - batch.estimated_travel_time[attack_rows]).clamp_min(0.0)
        + 0.004 * (100.0 - batch.source_dist_to_enemy_centroid[attack_rows]).clamp_min(0.0)
        - torch.where(
            batch.source_orbiting[attack_rows],
            torch.full_like(scores[attack_rows], 0.20),
            torch.zeros_like(scores[attack_rows]),
        )
    )

    score_order = torch.argsort(commitment, descending=True, stable=True)
    attack_rows = attack_rows[score_order]
    group = group[score_order]
    ships = batch.move_ships[attack_rows].to(scores.dtype)

    group_order = torch.argsort(group, stable=True)
    attack_rows = attack_rows[group_order]
    group = group[group_order]
    ships = ships[group_order]

    n = int(attack_rows.numel())
    pos = torch.arange(n, dtype=torch.long, device=scores.device)
    num_groups = int(batch.env_index.max().item() + 1) * max_planets if batch.num_rows else max_planets
    num_groups = max(num_groups, int(group.max().item()) + 1)
    first_pos = torch.full((num_groups,), n, dtype=torch.long, device=scores.device)
    first_pos.scatter_reduce_(0, group, pos, reduce="amin", include_self=True)

    cumulative = torch.cumsum(ships, dim=0)
    group_first = first_pos[group]
    base = cumulative[group_first] - ships[group_first]
    committed_before = cumulative - ships - base

    required_by_group = torch.zeros((num_groups,), dtype=scores.dtype, device=scores.device)
    required_by_group.scatter_reduce_(
        0,
        group,
        batch.expected_defenders[attack_rows].to(scores.dtype),
        reduce="amax",
        include_self=True,
    )
    required = required_by_group[group]
    target_total = required + torch.maximum(torch.full_like(required, 2.0), required * 0.10)
    keep_attack_rows = attack_rows[committed_before < target_total]

    return torch.cat([rows[keep], keep_attack_rows], dim=0)


def calibrate_noop_tensor_scores(
    batch: TensorCandidateBatch,
    scores: torch.Tensor,
    target: str,
) -> torch.Tensor:
    if target != "is_chosen" or batch.num_rows == 0:
        return scores
    priors = torch.where(
        batch.is_noop,
        torch.full_like(scores, NOOP_PRIOR),
        torch.full_like(scores, ACTIVE_PRIOR),
    )
    probabilities = torch.sigmoid(scores.clamp(min=-50.0, max=50.0))
    return probabilities / priors


def select_tensor_best_moves(batch: TensorCandidateBatch, scores: torch.Tensor, num_envs: int) -> list[list[Move]]:
    scores_cpu = scores.detach().cpu().tolist()
    env_cpu = batch.env_index.detach().cpu().tolist()
    source_cpu = batch.source_id.detach().cpu().tolist()
    move_source_cpu = batch.move_source_id.detach().cpu().tolist()
    angle_cpu = batch.move_angle.detach().cpu().tolist()
    ships_cpu = batch.move_ships.detach().cpu().tolist()
    target_cpu = batch.target_id.detach().cpu().tolist()
    reinforcement_cpu = batch.is_reinforcement.detach().cpu().tolist()
    expected_cpu = batch.expected_defenders.detach().cpu().tolist()
    est_cpu = batch.estimated_travel_time.detach().cpu().tolist()
    src_enemy_cpu = batch.source_dist_to_enemy_centroid.detach().cpu().tolist()
    src_orbit_cpu = batch.source_orbiting.detach().cpu().tolist()
    noop_cpu = batch.is_noop.detach().cpu().tolist()
    best: dict[tuple[int, int], tuple[float, int, Move]] = {}
    for idx, score in enumerate(scores_cpu):
        key = (int(env_cpu[idx]), int(source_cpu[idx]))
        move: Move = [int(move_source_cpu[idx]), float(angle_cpu[idx]), int(ships_cpu[idx])]
        if key not in best or float(score) > best[key][0]:
            best[key] = (float(score), idx, [] if noop_cpu[idx] else move)
    selected_by_env: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
    for (env_idx, _source), (score, idx, move) in best.items():
        if not move:
            continue
        selected_by_env[env_idx].append(
            {
                "move": move,
                "target_planet": None if target_cpu[idx] < 0 else type("Target", (), {"id": int(target_cpu[idx])})(),
                "is_reinforcement": bool(reinforcement_cpu[idx]),
                "ships_sent": int(ships_cpu[idx]),
                "expected_defenders": float(expected_cpu[idx]),
                "estimated_travel_time": float(est_cpu[idx]),
                "source_dist_to_enemy_centroid": float(src_enemy_cpu[idx]),
                "source_orbiting": bool(src_orbit_cpu[idx]),
                "model_score": float(score),
            }
        )
    from .legacy_features import prune_duplicate_target_sends

    moves: list[list[Move]] = [[] for _ in range(num_envs)]
    for env_idx, selected in enumerate(selected_by_env):
        moves[env_idx] = prune_duplicate_target_sends(selected)
    return moves


class TensorResNetOpponent(Opponent):
    def __init__(self, predictor: TabularResNetPredictor, *, targets_per_source: int = 8) -> None:
        self.predictor = predictor
        self.targets_per_source = targets_per_source

    @torch.no_grad()
    def act(self, engine: Any, seat_per_env: torch.Tensor) -> list[list[Move]]:
        cache = build_tensor_feature_cache(engine, seat_per_env)
        batch = build_tensor_candidate_batch(engine, seat_per_env, targets_per_source=self.targets_per_source, cache=cache)
        if batch.num_rows == 0:
            return [[] for _ in range(engine.B)]
        scores = self.predictor.predict_tensor(batch.features)
        scores = calibrate_noop_tensor_scores(batch, scores, self.predictor.target)
        return select_tensor_best_moves(batch, scores, engine.B)

    @torch.no_grad()
    def act_tensor(self, engine: Any, seat_per_env: torch.Tensor) -> TensorActionBatch:
        cache = build_tensor_feature_cache(engine, seat_per_env)
        batch = build_tensor_candidate_batch(engine, seat_per_env, targets_per_source=self.targets_per_source, cache=cache)
        if batch.num_rows == 0:
            return select_tensor_best_actions(batch, batch.features.new_empty((0,)), engine.B, engine.P)
        scores = self.predictor.predict_tensor(batch.features)
        scores = calibrate_noop_tensor_scores(batch, scores, self.predictor.target)
        return select_tensor_best_actions(batch, scores, engine.B, engine.P)


def fleet_speed(ships: torch.Tensor, max_speed: float = MAX_FLEET_SPEED) -> torch.Tensor:
    ratio = torch.log(ships.clamp_min(1.0)) / math.log(1000.0)
    speed = 1.0 + (max_speed - 1.0) * ratio.clamp_min(0.0).pow(1.5)
    return torch.where(ships <= 1.0, torch.ones_like(speed), speed.clamp(max=max_speed))


def segment_crosses_sun(sx: torch.Tensor, sy: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    dx = tx - sx
    dy = ty - sy
    l2 = (dx * dx + dy * dy).clamp_min(1.0e-12)
    t = (((CENTER - sx) * dx + (CENTER - sy) * dy) / l2).clamp(0.0, 1.0)
    proj_x = sx + t * dx
    proj_y = sy + t * dy
    return (proj_x - CENTER).square() + (proj_y - CENTER).square() < SUN_RADIUS * SUN_RADIUS


def _dedupe_tactic_targets(target_slot: torch.Tensor, target_present: torch.Tensor) -> torch.Tensor:
    if target_slot.shape[1] <= 1:
        return target_present
    deduped = target_present.clone()
    seen = torch.full_like(target_slot[:, :0], -1)
    for idx in range(target_slot.shape[1]):
        slot = target_slot[:, idx : idx + 1]
        valid = deduped[:, idx : idx + 1]
        duplicate = valid & (seen == slot).any(dim=1, keepdim=True)
        deduped[:, idx : idx + 1] = valid & ~duplicate
        seen = torch.cat([seen, torch.where(valid & ~duplicate, slot, torch.full_like(slot, -1))], dim=1)
    return deduped


def _lead_angle_time(
    engine: Any,
    env_index: torch.Tensor,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_slot: torch.Tensor,
    target_radius: torch.Tensor,
    ships: torch.Tensor,
    *,
    horizon: int = 99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized equivalent of the legacy lead-angle intercept loop."""

    original_shape = source_x.shape
    env_flat = env_index.reshape(-1).to(dtype=torch.long)
    source_x_flat = source_x.reshape(-1)
    source_y_flat = source_y.reshape(-1)
    target_slot_flat = target_slot.reshape(-1).to(dtype=torch.long)
    target_radius_flat = target_radius.reshape(-1).to(dtype=engine.dtype)
    ships_flat = ships.reshape(-1).to(dtype=engine.dtype)

    cur_x = engine.planet_x[env_flat, target_slot_flat]
    cur_y = engine.planet_y[env_flat, target_slot_flat]
    fallback_dist = torch.sqrt((cur_x - source_x_flat).square() + (cur_y - source_y_flat).square()).clamp_min(1.0e-6)
    fallback_angle = torch.atan2(cur_y - source_y_flat, cur_x - source_x_flat)
    speed = fleet_speed(ships_flat.clamp_min(1.0), max_speed=float(engine.cfg.ship_speed))

    found = torch.zeros_like(fallback_dist, dtype=torch.bool)
    best_angle = fallback_angle
    best_time = fallback_dist / speed.clamp_min(1.0e-6)
    best_dist = fallback_dist
    best_x = cur_x
    best_y = cur_y

    for step in range(1, horizon + 1):
        if bool(found.all()):
            break
        future_x, future_y, planet_alive = _predict_planet_positions(engine, step)
        tx = future_x[env_flat, target_slot_flat]
        ty = future_y[env_flat, target_slot_flat]
        alive = planet_alive[env_flat, target_slot_flat]
        dist = torch.sqrt((tx - source_x_flat).square() + (ty - source_y_flat).square()).clamp_min(1.0e-6)
        can_arrive = alive & ~found & ((speed * float(step)) >= (dist - target_radius_flat))
        best_angle = torch.where(can_arrive, torch.atan2(ty - source_y_flat, tx - source_x_flat), best_angle)
        best_time = torch.where(can_arrive, torch.full_like(best_time, float(step)), best_time)
        best_dist = torch.where(can_arrive, dist, best_dist)
        best_x = torch.where(can_arrive, tx, best_x)
        best_y = torch.where(can_arrive, ty, best_y)
        found = found | can_arrive

    return (
        best_angle.reshape(original_shape),
        best_time.reshape(original_shape),
        best_dist.reshape(original_shape),
        best_x.reshape(original_shape),
        best_y.reshape(original_shape),
    )


def _predict_planet_positions(engine: Any, step_offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = engine.B
    dx = engine.planet_initial_x - CENTER
    dy = engine.planet_initial_y - CENTER
    r = torch.sqrt(dx * dx + dy * dy)
    rotating = (
        engine.planet_alive
        & ~engine.planet_is_comet
        & ((r + engine.planet_radius) < ROTATION_RADIUS_LIMIT)
    )
    future_step = engine.step_count.unsqueeze(1).to(engine.dtype) + float(step_offset)
    omega = engine.angular_velocity.unsqueeze(1)
    init_angle = torch.atan2(dy, dx)
    cur_angle = init_angle + omega * future_step
    rot_x = CENTER + r * torch.cos(cur_angle)
    rot_y = CENTER + r * torch.sin(cur_angle)
    x = torch.where(rotating, rot_x, engine.planet_x)
    y = torch.where(rotating, rot_y, engine.planet_y)
    alive = engine.planet_alive.clone()

    if getattr(engine, "G", 0) and getattr(engine, "Q", 0):
        slot_idx = engine.comet_group_planet_slot
        future_idx = engine.comet_group_path_idx + int(step_offset)
        group_live = engine.comet_group_alive & (future_idx >= 0) & (future_idx < engine.comet_path_len)
        q_live = group_live.unsqueeze(2).expand(B, engine.G, engine.Q) & (slot_idx >= 0)

        b_arange = torch.arange(B, device=engine.device).view(B, 1, 1).expand(B, engine.G, engine.Q)
        g_arange = torch.arange(engine.G, device=engine.device).view(1, engine.G, 1).expand(B, engine.G, engine.Q)
        q_arange = torch.arange(engine.Q, device=engine.device).view(1, 1, engine.Q).expand(B, engine.G, engine.Q)
        safe_idx = future_idx.clamp(min=0, max=engine.L - 1).unsqueeze(2).expand(B, engine.G, engine.Q)
        comet_pos = engine.comet_paths[b_arange, g_arange, q_arange, safe_idx]

        slot_flat = slot_idx.clamp(min=0).reshape(B, -1).long()
        valid_slot_flat = (slot_idx >= 0).reshape(B, -1)
        live_flat = q_live.reshape(B, -1)
        comet_x_flat = comet_pos[..., 0].reshape(B, -1)
        comet_y_flat = comet_pos[..., 1].reshape(B, -1)

        cur_x = torch.gather(x, 1, slot_flat)
        cur_y = torch.gather(y, 1, slot_flat)
        cur_alive = torch.gather(alive, 1, slot_flat)
        x.scatter_(1, slot_flat, torch.where(live_flat, comet_x_flat, cur_x))
        y.scatter_(1, slot_flat, torch.where(live_flat, comet_y_flat, cur_y))
        write_alive = torch.where(live_flat, torch.ones_like(cur_alive), torch.where(valid_slot_flat, torch.zeros_like(cur_alive), cur_alive))
        alive.scatter_(1, slot_flat, write_alive)

    return x, y, alive


def _fleet_destination_projection(engine: Any, horizon: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
    device = engine.device
    ft = engine.dtype
    B, F = engine.B, engine.F
    dest_slot = torch.full((B, F), -1, dtype=torch.long, device=device)
    arrival_step = torch.full((B, F), float("inf"), dtype=ft, device=device)
    if F == 0:
        return dest_slot, arrival_step

    alive = engine.fleet_alive & (engine.fleet_owner >= 0)
    unresolved = alive.clone()
    old_x = engine.fleet_x.clone()
    old_y = engine.fleet_y.clone()
    speed = fleet_speed(engine.fleet_ships.to(ft).clamp_min(1.0), max_speed=float(engine.cfg.ship_speed))
    step_dx = torch.cos(engine.fleet_angle) * speed
    step_dy = torch.sin(engine.fleet_angle) * speed
    planet_old_x, planet_old_y, _ = _predict_planet_positions(engine, 0)

    for step in range(1, horizon + 1):
        if not bool(unresolved.any()):
            break

        new_x = old_x + step_dx
        new_y = old_y + step_dy
        planet_new_x, planet_new_y, planet_check = _predict_planet_positions(engine, step)

        Ax_old = old_x.unsqueeze(2)
        Ay_old = old_y.unsqueeze(2)
        Ax_new = new_x.unsqueeze(2)
        Ay_new = new_y.unsqueeze(2)
        Px_old = planet_old_x.unsqueeze(1)
        Py_old = planet_old_y.unsqueeze(1)
        Px_new = planet_new_x.unsqueeze(1)
        Py_new = planet_new_y.unsqueeze(1)
        Pr = engine.planet_radius.unsqueeze(1)

        d0x = Ax_old - Px_old
        d0y = Ay_old - Py_old
        dvx = (Ax_new - Ax_old) - (Px_new - Px_old)
        dvy = (Ay_new - Ay_old) - (Py_new - Py_old)
        a = dvx * dvx + dvy * dvy
        b = 2.0 * (d0x * dvx + d0y * dvy)
        c = d0x * d0x + d0y * d0y - Pr * Pr

        disc = b * b - 4.0 * a * c
        small_a = a < 1.0e-12
        sq = torch.sqrt(disc.clamp(min=0.0))
        denom = (2.0 * a).clamp(min=1.0e-30)
        t1 = torch.where(small_a, torch.zeros_like(a), (-b - sq) / denom)
        t2 = torch.where(small_a, torch.zeros_like(a), (-b + sq) / denom)
        hit = ((disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)) | (small_a & (c <= 0.0))
        planet_valid = (engine.planet_alive & planet_check).unsqueeze(1)
        source_grace = (
            (step <= 2)
            & (engine.fleet_from_pid.unsqueeze(2) == engine.planet_id.unsqueeze(1))
        )
        hit = hit & planet_valid & unresolved.unsqueeze(2) & ~source_grace

        big = torch.full_like(t1, float("inf"))
        t1_for_argmin = torch.where(hit, t1, big)
        any_hit = hit.any(dim=2)
        hit_planet_idx = torch.argmin(t1_for_argmin, dim=2)

        seg_dx = new_x - old_x
        seg_dy = new_y - old_y
        seg_len2 = (seg_dx * seg_dx + seg_dy * seg_dy).clamp_min(1.0e-30)
        t_proj = (((CENTER - old_x) * seg_dx + (CENTER - old_y) * seg_dy) / seg_len2).clamp(0.0, 1.0)
        proj_x = old_x + t_proj * seg_dx
        proj_y = old_y + t_proj * seg_dy
        sun_hit = (proj_x - CENTER).square() + (proj_y - CENTER).square() < SUN_RADIUS * SUN_RADIUS
        oob = (new_x < 0.0) | (new_x > BOARD_SIZE) | (new_y < 0.0) | (new_y > BOARD_SIZE)

        newly_hit = unresolved & any_hit
        dest_slot = torch.where(newly_hit, hit_planet_idx, dest_slot)
        arrival_step = torch.where(newly_hit, torch.full_like(arrival_step, float(step)), arrival_step)

        dies_without_hit = unresolved & ~any_hit & (sun_hit | oob)
        unresolved = unresolved & ~any_hit & ~dies_without_hit
        old_x = new_x
        old_y = new_y
        planet_old_x = planet_new_x
        planet_old_y = planet_new_y

    return dest_slot, arrival_step


def _incoming_to_slots(
    engine: Any,
    cache: TensorFeatureCache,
    env_index: torch.Tensor,
    slot: torch.Tensor,
    player: torch.Tensor,
    *,
    arrival_cutoff: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    ft = engine.dtype
    num_rows = int(env_index.numel())
    if num_rows == 0:
        if arrival_cutoff is None:
            empty = torch.empty((0,), dtype=ft, device=engine.device)
            return empty, empty
        empty = torch.empty((0,), dtype=ft, device=engine.device)
        return empty, empty, empty, empty

    max_cells = 8_000_000
    chunk_rows = max(1024, max_cells // max(1, engine.F))
    if num_rows > chunk_rows:
        parts = []
        for start in range(0, num_rows, chunk_rows):
            end = min(start + chunk_rows, num_rows)
            chunk_cutoff = None if arrival_cutoff is None else arrival_cutoff[start:end]
            parts.append(
                _incoming_to_slots(
                    engine,
                    cache,
                    env_index[start:end],
                    slot[start:end],
                    player[start:end],
                    arrival_cutoff=chunk_cutoff,
                )
            )
        return tuple(torch.cat([part[col] for part in parts], dim=0) for col in range(len(parts[0])))

    fleet_dest = cache.fleet_dest_slot[env_index]
    fleet_arrival = cache.fleet_arrival_step[env_index]
    fleet_owner = engine.fleet_owner[env_index]
    fleet_ships = engine.fleet_ships[env_index].to(ft)
    valid = engine.fleet_alive[env_index] & (fleet_dest >= 0) & (fleet_dest == slot[:, None])
    friendly = valid & (fleet_owner == player[:, None])
    enemy = valid & (fleet_owner >= 0) & (fleet_owner != player[:, None])

    if arrival_cutoff is None:
        incoming_enemy = torch.where(enemy, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
        incoming_friend = torch.where(friendly, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
        return incoming_enemy, incoming_friend

    pre = fleet_arrival <= arrival_cutoff[:, None]
    enemy_pre = torch.where(enemy & pre, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
    enemy_post = torch.where(enemy & ~pre, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
    friend_pre = torch.where(friendly & pre, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
    friend_post = torch.where(friendly & ~pre, fleet_ships, torch.zeros_like(fleet_ships)).sum(dim=1)
    return enemy_pre, enemy_post, friend_pre, friend_post


def _incoming_totals_for_player(
    engine: Any,
    cache: TensorFeatureCache,
    player: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ft = engine.dtype
    B, P = engine.B, engine.P
    dest = cache.fleet_dest_slot
    valid = engine.fleet_alive & (dest >= 0) & (engine.fleet_owner >= 0)
    env = torch.arange(B, device=engine.device).view(B, 1).expand(B, engine.F)
    linear = env * P + dest.clamp_min(0)
    ships = engine.fleet_ships.to(ft)
    friendly = valid & (engine.fleet_owner == player[:, None])
    enemy = valid & (engine.fleet_owner != player[:, None])

    friend_flat = torch.zeros((B * P,), dtype=ft, device=engine.device)
    enemy_flat = torch.zeros((B * P,), dtype=ft, device=engine.device)
    if bool(friendly.any()):
        friend_flat.scatter_add_(0, linear[friendly], ships[friendly])
    if bool(enemy.any()):
        enemy_flat.scatter_add_(0, linear[enemy], ships[enemy])
    return friend_flat.view(B, P), enemy_flat.view(B, P)


def _global_features(engine: Any, player: torch.Tensor) -> torch.Tensor:
    ft = engine.dtype
    alive = engine.planet_alive
    owner = engine.planet_owner
    ships = engine.planet_ships.to(ft)
    prod = engine.planet_production.to(ft)
    player_b = player[:, None]
    my = alive & (owner == player_b)
    enemy = alive & (owner >= 0) & (owner != player_b)
    neutral = alive & (owner == -1)

    fleet_alive = engine.fleet_alive
    fleet_owner = engine.fleet_owner
    fleet_ships = engine.fleet_ships.to(ft)
    my_fleet = fleet_alive & (fleet_owner == player_b)
    enemy_fleet = fleet_alive & (fleet_owner >= 0) & (fleet_owner != player_b)

    my_planet_ships = (ships * my.to(ft)).sum(dim=1)
    enemy_planet_ships = (ships * enemy.to(ft)).sum(dim=1)
    my_total_ships = my_planet_ships + (fleet_ships * my_fleet.to(ft)).sum(dim=1)
    enemy_total_ships = enemy_planet_ships + (fleet_ships * enemy_fleet.to(ft)).sum(dim=1)
    my_prod = (prod * my.to(ft)).sum(dim=1)
    enemy_prod = (prod * enemy.to(ft)).sum(dim=1)
    my_strength = 100.0 * my_prod + my_total_ships
    enemy_strength = 100.0 * enemy_prod + enemy_total_ships

    return torch.stack(
        [
            my.sum(dim=1).to(ft),
            enemy.sum(dim=1).to(ft),
            neutral.sum(dim=1).to(ft),
            my_total_ships / (my_total_ships + enemy_total_ships + 1.0e-5),
            my_prod / (my_prod + enemy_prod + 1.0e-5),
            my_strength / (my_strength + enemy_strength + 1.0e-5),
        ],
        dim=1,
    )


def _orbiting_mask(engine: Any) -> torch.Tensor:
    dx = engine.planet_x - CENTER
    dy = engine.planet_y - CENTER
    orbital_r = torch.sqrt(dx * dx + dy * dy)
    return engine.planet_alive & ((orbital_r + engine.planet_radius) < ROTATION_RADIUS_LIMIT) & (engine.angular_velocity[:, None] != 0.0)


def _nearby_feature_map(engine: Any, player: torch.Tensor, orbit: torch.Tensor) -> torch.Tensor:
    ft = engine.dtype
    px = engine.planet_x
    py = engine.planet_y
    owner = engine.planet_owner
    alive = engine.planet_alive
    ships = engine.planet_ships.to(ft)
    source_x = px
    source_y = py
    dist = torch.sqrt((px[:, None, :] - source_x[:, :, None]).square() + (py[:, None, :] - source_y[:, :, None]).square())
    slot_arange = torch.arange(engine.P, device=engine.device)
    not_self = slot_arange[None, None, :] != slot_arange[None, :, None]
    player_n = player[:, None]
    friendly_all = alive & (owner == player_n)
    enemy_all = alive & (owner >= 0) & (owner != player_n)
    friendly = friendly_all[:, None, :] & not_self
    enemy = enemy_all[:, None, :]
    orbit_b = orbit[:, None, :]
    static = alive[:, None, :] & ~orbit_b

    friend_count = friendly_all.sum(dim=1).to(ft).clamp_min(1.0)
    enemy_count = enemy_all.sum(dim=1).to(ft).clamp_min(1.0)
    friend_x = (px * friendly_all.to(ft)).sum(dim=1) / friend_count
    friend_y = (py * friendly_all.to(ft)).sum(dim=1) / friend_count
    enemy_x = (px * enemy_all.to(ft)).sum(dim=1) / enemy_count
    enemy_y = (py * enemy_all.to(ft)).sum(dim=1) / enemy_count
    enemy_has = enemy_all.any(dim=1)
    enemy_x = torch.where(enemy_has, enemy_x, torch.full_like(enemy_x, CENTER))
    enemy_y = torch.where(enemy_has, enemy_y, torch.full_like(enemy_y, CENTER))

    big = torch.full_like(dist, 150.0)
    nf_static = torch.where(friendly & static, dist, big).min(dim=2).values
    nf_orbit = torch.where(friendly & orbit_b, dist, big).min(dim=2).values
    ne_static = torch.where(enemy & static, dist, big).min(dim=2).values
    ne_orbit = torch.where(enemy & orbit_b, dist, big).min(dim=2).values

    ships_b = ships[:, None, :]
    enemy_ships_20 = torch.where(enemy & (dist <= 20.0), ships_b, torch.zeros_like(ships_b)).sum(dim=2)
    friendly_ships_20 = torch.where(friendly & (dist <= 20.0), ships_b, torch.zeros_like(ships_b)).sum(dim=2)
    enemy_ships_40 = torch.where(enemy & (dist <= 40.0), ships_b, torch.zeros_like(ships_b)).sum(dim=2)
    friendly_ships_40 = torch.where(friendly & (dist <= 40.0), ships_b, torch.zeros_like(ships_b)).sum(dim=2)

    if engine.F:
        fx = engine.fleet_x
        fy = engine.fleet_y
        f_alive = engine.fleet_alive
        f_owner = engine.fleet_owner
        f_ships = engine.fleet_ships.to(ft)
        f_dist = torch.sqrt((fx[:, None, :] - source_x[:, :, None]).square() + (fy[:, None, :] - source_y[:, :, None]).square())
        f_friend = f_alive & (f_owner == player[:, None])
        f_enemy = f_alive & (f_owner >= 0) & (f_owner != player[:, None])
        f_friend_b = f_friend[:, None, :]
        f_enemy_b = f_enemy[:, None, :]
        f_ships_b = f_ships[:, None, :]
        enemy_ships_20 = enemy_ships_20 + torch.where(f_enemy_b & (f_dist <= 20.0), f_ships_b, torch.zeros_like(f_ships_b)).sum(dim=2)
        friendly_ships_20 = friendly_ships_20 + torch.where(f_friend_b & (f_dist <= 20.0), f_ships_b, torch.zeros_like(f_ships_b)).sum(dim=2)
        enemy_ships_40 = enemy_ships_40 + torch.where(f_enemy_b & (f_dist <= 40.0), f_ships_b, torch.zeros_like(f_ships_b)).sum(dim=2)
        friendly_ships_40 = friendly_ships_40 + torch.where(f_friend_b & (f_dist <= 40.0), f_ships_b, torch.zeros_like(f_ships_b)).sum(dim=2)

    return torch.stack(
        [
            torch.sqrt((source_x - friend_x[:, None]).square() + (source_y - friend_y[:, None]).square()),
            torch.sqrt((source_x - enemy_x[:, None]).square() + (source_y - enemy_y[:, None]).square()),
            nf_static,
            nf_orbit,
            ne_static,
            ne_orbit,
            enemy_ships_20,
            friendly_ships_20,
            enemy_ships_40,
            friendly_ships_40,
        ],
        dim=2,
    )


def _neutral_counts(engine: Any, orbit: torch.Tensor | None = None) -> torch.Tensor:
    ft = engine.dtype
    if orbit is None:
        orbit = _orbiting_mask(engine)
    neutral = engine.planet_alive & (engine.planet_owner == -1)
    return torch.stack(
        [
            (neutral & ~orbit).sum(dim=1).to(ft),
            (neutral & orbit).sum(dim=1).to(ft),
        ],
        dim=1,
    )


def _top_efficiency_features(
    engine: Any,
    src_env: torch.Tensor,
    src_slot: torch.Tensor,
    player: torch.Tensor,
    src_ships: torch.Tensor,
    orbiting: torch.Tensor | None = None,
) -> torch.Tensor:
    ft = engine.dtype
    P = engine.P
    px = engine.planet_x[src_env]
    py = engine.planet_y[src_env]
    ships = engine.planet_ships[src_env].to(ft).clamp_min(1.0)
    prod = engine.planet_production[src_env].to(ft)
    owner = engine.planet_owner[src_env]
    alive = engine.planet_alive[src_env]
    source_x = engine.planet_x[src_env, src_slot]
    source_y = engine.planet_y[src_env, src_slot]
    dist = torch.sqrt((px - source_x[:, None]).square() + (py - source_y[:, None]).square()).clamp_min(1.0)
    speed = fleet_speed((src_ships * 0.5).clamp_min(1.0))[:, None]
    est = (dist / speed).clamp_min(1.0)
    eff = prod / (ships * est)
    slot_arange = torch.arange(P, device=engine.device)
    not_self = slot_arange[None, :] != src_slot[:, None]
    if orbiting is None:
        orbiting = _orbiting_mask(engine)
    orbit = orbiting[src_env]
    static = alive & ~orbit
    player_n = player[:, None]
    enemy = alive & not_self & (owner >= 0) & (owner != player_n)
    friendly = alive & not_self & (owner == player_n)
    neutral = alive & not_self & (owner == -1)

    top_enemy_static = _top_values(eff, enemy & static, 3)
    top_enemy_orbit = _top_values(eff, enemy & orbit, 3)
    top_friend_static = _top_values(eff * 0.0, friendly & static, 3)
    top_friend_orbit = _top_values(eff * 0.0, friendly & orbit, 3)
    top_neutral_static = _top_values(eff, neutral & static, 1)
    top_neutral_orbit = _top_values(eff, neutral & orbit, 1)
    return torch.cat(
        [
            top_enemy_static,
            top_enemy_orbit,
            top_friend_static,
            top_friend_orbit,
            top_neutral_static,
            top_neutral_orbit,
        ],
        dim=1,
    )


def _top_efficiency_features_from_map(
    efficiency: torch.Tensor,
    enemy: torch.Tensor,
    friendly: torch.Tensor,
    neutral: torch.Tensor,
    static: torch.Tensor,
    orbit: torch.Tensor,
) -> torch.Tensor:
    zero_eff = torch.zeros_like(efficiency)
    top_enemy_static = _top_values(efficiency, enemy & static, 3)
    top_enemy_orbit = _top_values(efficiency, enemy & orbit, 3)
    top_friend_static = _top_values(zero_eff, friendly & static, 3)
    top_friend_orbit = _top_values(zero_eff, friendly & orbit, 3)
    top_neutral_static = _top_values(efficiency, neutral & static, 1)
    top_neutral_orbit = _top_values(efficiency, neutral & orbit, 1)
    return torch.cat(
        [
            top_enemy_static,
            top_enemy_orbit,
            top_friend_static,
            top_friend_orbit,
            top_neutral_static,
            top_neutral_orbit,
        ],
        dim=1,
    )


def _top_values(values: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    masked = torch.where(mask, values, torch.zeros_like(values))
    top = torch.topk(masked, k=k, dim=1, largest=True).values
    return top


def _empty_batch(engine: Any) -> TensorCandidateBatch:
    device = engine.device
    empty_long = torch.empty((0,), dtype=torch.long, device=device)
    empty_float = torch.empty((0,), dtype=engine.dtype, device=device)
    empty_bool = torch.empty((0,), dtype=torch.bool, device=device)
    return TensorCandidateBatch(
        features=torch.empty((0, 59), dtype=torch.float32, device=device),
        env_index=empty_long,
        source_slot=empty_long,
        source_id=empty_long,
        target_slot=empty_long,
        target_id=empty_long,
        move_source_id=empty_long,
        move_angle=empty_float,
        move_ships=empty_long,
        tactic_id=empty_long,
        is_noop=empty_bool,
        is_reinforcement=empty_bool,
        expected_defenders=empty_float,
        estimated_travel_time=empty_float,
        source_dist_to_enemy_centroid=empty_float,
        source_orbiting=empty_bool,
        rows_per_env=torch.zeros((engine.B,), dtype=torch.long, device=device),
    )


__all__ = [
    "TensorActionBatch",
    "TensorCandidateBatch",
    "TensorFeatureCache",
    "TensorResNetOpponent",
    "build_tensor_feature_cache",
    "build_tensor_candidate_batch",
    "calibrate_noop_tensor_scores",
    "select_tensor_best_actions",
    "select_tensor_action_rows",
    "select_tensor_best_rows",
    "select_tensor_best_moves",
]
