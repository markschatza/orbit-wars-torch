import os
os.environ["OMP_NUM_THREADS"] = "1"
import math
import random
import numpy as np

# Import Orbit Wars Planet namedtuple if available
try:
    from kaggle_environments.envs.orbit_wars.orbit_wars import Planet
except ImportError:
    from collections import namedtuple
    Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])

# Configurable parameters (can be modified dynamically by evaluation script)
EPSILON = 0.05         # Epsilon for epsilon-greedy exploration
ACTIVE_THRESHOLD = 0.02 # Probability threshold for executing active moves (imitation model)
PRUNE_CANDIDATES = True
MAX_TRAVEL_TIME = 15.0
SOURCE_ACCUMULATION_LIMIT = 20
DEDUPLICATE_TARGET_SENDS = True
NOOP_PRIOR = 0.95
ACTIVE_PRIOR = 0.05


def target_commitment_score(candidate):
    """Score duplicate-target sends for turn-level oversupply pruning."""

    model_score = float(candidate.get("model_score", 0.0))
    est_time = float(candidate.get("estimated_travel_time", 30.0))
    source_enemy_dist = float(candidate.get("source_dist_to_enemy_centroid", 100.0))

    quick_arrival_bonus = 0.015 * max(0.0, 30.0 - est_time)
    frontline_bonus = 0.004 * max(0.0, 100.0 - source_enemy_dist)
    orbiting_source_penalty = 0.20 if candidate.get("source_orbiting", False) else 0.0

    return model_score + quick_arrival_bonus + frontline_bonus - orbiting_source_penalty


def prune_duplicate_target_sends(selected_candidates):
    if not DEDUPLICATE_TARGET_SENDS:
        return [cand["move"] for cand in selected_candidates if cand.get("move")]

    final_moves = []
    attacks_by_target = {}

    for cand in selected_candidates:
        move = cand.get("move")
        if not move:
            continue
        target = cand.get("target_planet")
        if target is None or cand.get("is_reinforcement", False):
            final_moves.append(move)
            continue
        attacks_by_target.setdefault(target.id, []).append(cand)

    for target_id in sorted(attacks_by_target):
        cands = sorted(
            attacks_by_target[target_id],
            key=target_commitment_score,
            reverse=True,
        )

        committed = 0.0
        required = max(cand.get("expected_defenders", 0.0) for cand in cands)
        buffer = max(2.0, required * 0.10)
        target_total = required + buffer

        for cand in cands:
            if committed >= target_total:
                continue
            final_moves.append(cand["move"])
            committed += cand.get("ships_sent", cand["move"][2])

    return final_moves

from .legacy_physics import calculate_lead_angle_and_time, predict_planet_position, check_sun_collision, initialize_static_physics_cache, check_sun_collision_cached, is_planet_orbiting, get_static_physics_cache


def get_predictor():
    raise RuntimeError(
        "legacy_features.agent is not wired in this fork. Use "
        "LegacyResNetOpponent from orbit_wars_torch.legacy_agent instead."
    )


def compute_fleet_speed(ships, max_speed=6.0):
    if ships <= 1:
        return 1.0
    ratio = math.log(ships) / math.log(1000)
    speed = 1.0 + (max_speed - 1.0) * (ratio ** 1.5)
    return min(speed, max_speed)


def compute_strength(player_id, planets, fleets):
    owned_planets = [p for p in planets if p.owner == player_id]
    production = sum(p.production for p in owned_planets)
    planet_ships = sum(p.ships for p in owned_planets)

    # fleets are list of [id, owner, x, y, angle, from_planet_id, ships]
    owned_fleets = [f for f in fleets if f[1] == player_id]
    fleet_ships = sum(f[6] for f in owned_fleets)

    total_ships = planet_ships + fleet_ships
    return 100 * production + total_ships


def compute_value(player_id, planets, fleets, num_players=2):
    my_strength = compute_strength(player_id, planets, fleets)
    enemy_strength = sum(compute_strength(pid, planets, fleets) for pid in range(num_players) if pid != player_id)

    if my_strength + enemy_strength == 0:
        return 0.5
    return my_strength / (my_strength + enemy_strength)


# --- Helper functions for 12 new schema features ---

def get_fleet_destinations(fleets, planets, angular_velocity, comets, comet_planet_ids, config_ship_speed=6.0):
    destinations = {}
    if not fleets:
        return destinations

    N_fleets = len(fleets)
    N_planets = len(planets)

    fleet_ids = np.array([f[0] for f in fleets])
    fleet_froms = np.array([f[5] for f in fleets])
    fleet_ships = np.array([f[6] for f in fleets])
    fleet_xs = np.array([f[2] for f in fleets], dtype=np.float32)
    fleet_ys = np.array([f[3] for f in fleets], dtype=np.float32)
    fleet_angles = np.array([f[4] for f in fleets], dtype=np.float32)

    fleet_speeds = np.ones(N_fleets, dtype=np.float32)
    mask = fleet_ships > 1
    if np.any(mask):
        ratios = np.log(fleet_ships[mask]) / np.log(1000.0)
        speeds = 1.0 + (config_ship_speed - 1.0) * (ratios ** 1.5)
        fleet_speeds[mask] = np.minimum(speeds, config_ship_speed)

    k_arr = np.arange(60, dtype=np.float32)

    fx = fleet_xs[:, None] + np.cos(fleet_angles)[:, None] * fleet_speeds[:, None] * k_arr[None, :]
    fy = fleet_ys[:, None] + np.sin(fleet_angles)[:, None] * fleet_speeds[:, None] * k_arr[None, :]

    oob_mask = (fx < 0.0) | (fx > 100.0) | (fy < 0.0) | (fy > 100.0)
    sun_mask = (fx - 50.0)**2 + (fy - 50.0)**2 < 100.0
    invalid_mask = oob_mask | sun_mask

    first_invalid = np.argmax(invalid_mask, axis=1)
    no_invalid = ~np.any(invalid_mask, axis=1)
    first_invalid[no_invalid] = 60

    steps_grid = np.arange(60)[None, :]
    inactive_mask = steps_grid >= first_invalid[:, None]
    fx[inactive_mask] = 9999.0
    fy[inactive_mask] = 9999.0

    planet_pos = np.zeros((N_planets, 60, 2), dtype=np.float32)
    planet_radii = np.array([p.radius for p in planets], dtype=np.float32)
    planet_ids = np.array([p.id for p in planets])

    for idx, p in enumerate(planets):
        planet_pos[idx, 0] = (p.x, p.y)
        for k in range(1, 60):
            planet_pos[idx, k] = predict_planet_position(p, k, angular_velocity, comets, comet_planet_ids)

    dx = fx[:, None, :] - planet_pos[None, :, :, 0]
    dy = fy[:, None, :] - planet_pos[None, :, :, 1]
    dist_sq = dx**2 + dy**2

    from_mask = (planet_ids[None, :, None] == fleet_froms[:, None, None]) & (steps_grid[:, None, :] <= 2)
    dist_sq[from_mask] = 999999.0

    is_collision = dist_sq <= (planet_radii[None, :, None] + 0.5)**2
    is_collision[:, :, 0] = False

    any_col = np.any(is_collision, axis=1)
    has_col = np.any(any_col, axis=1)
    first_col_step = np.argmax(any_col, axis=1)

    for i in range(N_fleets):
        if has_col[i]:
            k = first_col_step[i]
            planet_idx = np.argmax(is_collision[i, :, k])
            target_pid = planet_ids[planet_idx]
            destinations[int(fleet_ids[i])] = (int(target_pid), int(k))

    return destinations


def get_global_features(player_id, planets, fleets):
    my_planets = [p for p in planets if p.owner == player_id]
    enemy_planets = [p for p in planets if p.owner != player_id and p.owner != -1]
    neutral_planets = [p for p in planets if p.owner == -1]

    total_owned_planets = len(my_planets)
    total_enemy_planets = len(enemy_planets)
    total_neutral_planets = len(neutral_planets)

    my_planet_ships = sum(p.ships for p in my_planets)
    enemy_planet_ships = sum(p.ships for p in enemy_planets)

    my_fleet_ships = sum(f[6] for f in fleets if f[1] == player_id)
    enemy_fleet_ships = sum(f[6] for f in fleets if f[1] != player_id)

    my_total_ships = my_planet_ships + my_fleet_ships
    enemy_total_ships = enemy_planet_ships + enemy_fleet_ships

    player_ships_ratio = my_total_ships / (my_total_ships + enemy_total_ships + 1e-5)

    my_production = sum(p.production for p in my_planets)
    enemy_production = sum(p.production for p in enemy_planets)

    player_production_ratio = my_production / (my_production + enemy_production + 1e-5)

    return (
        total_owned_planets,
        total_enemy_planets,
        total_neutral_planets,
        player_ships_ratio,
        player_production_ratio
    )


def get_incoming_target_features(to_p, player_id, fleets, destinations, est_time):
    inc_enemy_pre = 0
    inc_enemy_post = 0
    inc_friend_pre = 0
    inc_friend_post = 0

    for f in fleets:
        f_id = f[0]
        f_owner = f[1]
        f_ships = f[6]

        dest_info = destinations.get(f_id)
        if dest_info and dest_info[0] == to_p.id:
            arr_time = dest_info[1]
            if f_owner == player_id:
                if arr_time < est_time:
                    inc_friend_pre += f_ships
                else:
                    inc_friend_post += f_ships
            else:
                if arr_time < est_time:
                    inc_enemy_pre += f_ships
                else:
                    inc_enemy_post += f_ships

    return inc_enemy_pre, inc_enemy_post, inc_friend_pre, inc_friend_post


def get_incoming_source_features(from_p, player_id, fleets, destinations):
    inc_enemy = 0
    inc_friend = 0

    for f in fleets:
        f_id = f[0]
        f_owner = f[1]
        f_ships = f[6]

        dest_info = destinations.get(f_id)
        if dest_info and dest_info[0] == from_p.id:
            if f_owner == player_id:
                inc_friend += f_ships
            else:
                inc_enemy += f_ships

    return inc_enemy, inc_friend


def get_nearby_planet_features(mine, player_id, planets, fleets, angular_velocity=0.0, comets=None, comet_planet_ids=None, ship_speed=6.0, orbit_cache=None):
    my_planets = [p for p in planets if p.owner == player_id]
    enemy_planets = [p for p in planets if p.owner != player_id and p.owner != -1]
    other_friends = [p for p in planets if p.owner == player_id and p.id != mine.id]

    _static_physics_cache = get_static_physics_cache()

    # Friendly centroid
    if my_planets:
        friendly_x = sum(p.x for p in my_planets) / len(my_planets)
        friendly_y = sum(p.y for p in my_planets) / len(my_planets)
        dist_to_friendly_centroid = math.hypot(mine.x - friendly_x, mine.y - friendly_y)
    else:
        dist_to_friendly_centroid = 0.0

    # Enemy centroid
    if enemy_planets:
        enemy_x = sum(p.x for p in enemy_planets) / len(enemy_planets)
        enemy_y = sum(p.y for p in enemy_planets) / len(enemy_planets)
        dist_to_enemy_centroid = math.hypot(mine.x - enemy_x, mine.y - enemy_y)
    else:
        dist_to_enemy_centroid = math.hypot(mine.x - 50.0, mine.y - 50.0)

    # Nearest static/orbiting friends and enemies
    dist_to_nearest_friendly_static = 150.0
    dist_to_nearest_friendly_orbiting = 150.0
    dist_to_nearest_enemy_static = 150.0
    dist_to_nearest_enemy_orbiting = 150.0

    for f_p in other_friends + enemy_planets:
        if (_static_physics_cache and
            "distances" in _static_physics_cache and
            (mine.id, f_p.id) in _static_physics_cache["distances"]):
            d = _static_physics_cache["distances"][(mine.id, f_p.id)]
        else:
            d = math.hypot(mine.x - f_p.x, mine.y - f_p.y)

        if _static_physics_cache and "is_orbiting" in _static_physics_cache:
            is_orbit = _static_physics_cache["is_orbiting"].get(f_p.id, False)
        else:
            is_orbit = is_planet_orbiting(f_p, angular_velocity)

        if f_p.owner == player_id:
            if is_orbit:
                dist_to_nearest_friendly_orbiting = min(dist_to_nearest_friendly_orbiting, d)
            else:
                dist_to_nearest_friendly_static = min(dist_to_nearest_friendly_static, d)
        else:
            if is_orbit:
                dist_to_nearest_enemy_orbiting = min(dist_to_nearest_enemy_orbiting, d)
            else:
                dist_to_nearest_enemy_static = min(dist_to_nearest_enemy_static, d)

    # Circle counts
    enemy_ships_20 = 0.0
    friendly_ships_20 = 0.0
    enemy_ships_40 = 0.0
    friendly_ships_40 = 0.0

    for p in planets:
        if (_static_physics_cache and
            "distances" in _static_physics_cache and
            (mine.id, p.id) in _static_physics_cache["distances"]):
            d = _static_physics_cache["distances"][(mine.id, p.id)]
        else:
            d = math.hypot(mine.x - p.x, mine.y - p.y)

        if p.owner == player_id:
            if p.id != mine.id:
                if d <= 20.0:
                    friendly_ships_20 += p.ships
                if d <= 40.0:
                    friendly_ships_40 += p.ships
        elif p.owner != -1: # Enemy planet
            if d <= 20.0:
                enemy_ships_20 += p.ships
            if d <= 40.0:
                enemy_ships_40 += p.ships

    for f in fleets:
        f_owner = f[1]
        f_x, f_y = f[2], f[3]
        f_ships = f[6]
        d = math.hypot(mine.x - f_x, mine.y - f_y)
        if f_owner == player_id:
            if d <= 20.0:
                friendly_ships_20 += f_ships
            if d <= 40.0:
                friendly_ships_40 += f_ships
        else:
            if d <= 20.0:
                enemy_ships_20 += f_ships
            if d <= 40.0:
                enemy_ships_40 += f_ships

    return (
        dist_to_friendly_centroid,
        dist_to_enemy_centroid,
        dist_to_nearest_friendly_static,
        dist_to_nearest_friendly_orbiting,
        dist_to_nearest_enemy_static,
        dist_to_nearest_enemy_orbiting,
        enemy_ships_20,
        friendly_ships_20,
        enemy_ships_40,
        friendly_ships_40
    )


def generate_candidates_for_planet(mine, planets, player_id, val_before, ship_speed=6.0,
                                   angular_velocity=0.0, comets=None, comet_planet_ids=None,
                                   destinations=None, glob_stats=None, fleets=None, orbit_cache=None,
                                   step=0, include_noop=False, episode_steps=500):
    candidates = []

    other_planets = [p for p in planets if p.owner != player_id]
    neutral_planets = [p for p in planets if p.owner == -1]
    enemy_planets = [p for p in planets if p.owner != player_id and p.owner != -1]
    my_planets = [p for p in planets if p.owner == player_id]

    glob_owned_p, glob_enemy_p, glob_neutral_p, glob_ships_ratio, glob_prod_ratio = glob_stats

    # Calculate incoming to source and nearby features
    inc_enemy_src, inc_friend_src = get_incoming_source_features(
        mine, player_id, fleets, destinations
    ) if fleets and destinations else (0.0, 0.0)

    nearby_feats = get_nearby_planet_features(
        mine, player_id, planets, fleets, angular_velocity, comets, comet_planet_ids, ship_speed, orbit_cache
    )
    dist_to_friendly_centroid, dist_to_enemy_centroid, dist_to_nearest_friendly_static, dist_to_nearest_friendly_orbiting, dist_to_nearest_enemy_static, dist_to_nearest_enemy_orbiting, enemy_ships_20, friendly_ships_20, enemy_ships_40, friendly_ships_40 = nearby_feats

    # Pre-classify static vs. orbiting targets
    ROTATION_RADIUS_LIMIT = 50.0
    CENTER = 50.0
    static_enemy = []
    orbiting_enemy = []
    static_neutral = []
    orbiting_neutral = []

    for p in enemy_planets:
        if is_planet_orbiting(p, angular_velocity):
            orbiting_enemy.append(p)
        else:
            static_enemy.append(p)

    for p in neutral_planets:
        if is_planet_orbiting(p, angular_velocity):
            orbiting_neutral.append(p)
        else:
            static_neutral.append(p)

    remaining_neutral_static = len(static_neutral)
    remaining_neutral_orbiting = len(orbiting_neutral)

    # Top-K sorted efficiency calculations
    enemy_static_effs = []
    enemy_orbit_effs = []
    friend_static_effs = []
    friend_orbit_effs = []
    neutral_static_effs = []
    neutral_orbit_effs = []

    _static_physics_cache = get_static_physics_cache()

    for p in planets:
        if p.id == mine.id:
            continue

        ships_rep = max(1, int(mine.ships * 0.5))
        angle, est_time, dist = calculate_lead_angle_and_time(
            mine, p, ships_rep, angular_velocity, comets, comet_planet_ids, max_speed=ship_speed, orbit_cache=orbit_cache
        )

        if est_time > 30.0 or check_sun_collision_cached(mine.id, p.id, mine.x, mine.y, mine.x + math.cos(angle)*dist, mine.y + math.sin(angle)*dist):
            eff = 0.0
        else:
            if p.owner == player_id:
                # Defensive efficiency
                threat = sum(f[6] for f in fleets if f[1] != player_id and destinations.get(f[0], (None,))[0] == p.id) if fleets and destinations else 0.0
                friend_def = p.ships + (sum(f[6] for f in fleets if f[1] == player_id and destinations.get(f[0], (None,))[0] == p.id) if fleets and destinations else 0.0)
                vuln = threat / (friend_def + 1.0)
                eff = (p.production * vuln) / max(1.0, est_time)
            else:
                # Offensive efficiency (Enemy or Neutral)
                eff = p.production / (max(1.0, p.ships) * max(1.0, est_time))

        if _static_physics_cache and "is_orbiting" in _static_physics_cache:
            orbiting = _static_physics_cache["is_orbiting"].get(p.id, False)
        else:
            orbiting = is_planet_orbiting(p, angular_velocity)

        if p.owner == player_id:
            if orbiting:
                friend_orbit_effs.append(eff)
            else:
                friend_static_effs.append(eff)
        elif p.owner == -1:
            if orbiting:
                neutral_orbit_effs.append(eff)
            else:
                neutral_static_effs.append(eff)
        else:
            if orbiting:
                enemy_orbit_effs.append(eff)
            else:
                enemy_static_effs.append(eff)

    enemy_static_effs.sort(reverse=True)
    enemy_orbit_effs.sort(reverse=True)
    friend_static_effs.sort(reverse=True)
    friend_orbit_effs.sort(reverse=True)
    neutral_static_effs.sort(reverse=True)
    neutral_orbit_effs.sort(reverse=True)

    top_enemy_static = (enemy_static_effs[:3] + [0.0]*3)[:3]
    top_enemy_orbit = (enemy_orbit_effs[:3] + [0.0]*3)[:3]
    top_friend_static = (friend_static_effs[:3] + [0.0]*3)[:3]
    top_friend_orbit = (friend_orbit_effs[:3] + [0.0]*3)[:3]
    top_neutral_static = neutral_static_effs[0] if neutral_static_effs else 0.0
    top_neutral_orbit = neutral_orbit_effs[0] if neutral_orbit_effs else 0.0

    progress = min(1.0, max(0.0, float(step) / max(1.0, float(episode_steps))))

    # Helper to compile the 59 features
    def compile_features(target_p, ships_sent, est_time, dist, is_noop=False):
        t_ships = target_p.ships if not is_noop else 0
        t_prod = target_p.production if not is_noop else 0
        t_owner = target_p.owner if not is_noop else -2
        t_dist = dist if not is_noop else 0.0
        t_sent = ships_sent if not is_noop else 0
        t_ratio = (ships_sent / mine.ships) if (not is_noop and mine.ships > 0) else 0.0
        t_diff = (ships_sent - target_p.ships) if not is_noop else 0
        t_est = est_time if not is_noop else 0.0

        if not is_noop:
            inc_enemy_pre, inc_enemy_post, inc_friend_pre, inc_friend_post = get_incoming_target_features(
                target_p, player_id, fleets, destinations, est_time
            )
            target_nearby_feats = get_nearby_planet_features(
                target_p, player_id, planets, fleets, angular_velocity, comets, comet_planet_ids, ship_speed, orbit_cache
            )
        else:
            inc_enemy_pre, inc_enemy_post, inc_friend_pre, inc_friend_post = 0.0, 0.0, 0.0, 0.0
            target_nearby_feats = (0.0, 0.0, 150.0, 150.0, 150.0, 150.0, 0.0, 0.0, 0.0, 0.0)

        (
            target_dist_to_friendly_centroid,
            target_dist_to_enemy_centroid,
            target_dist_to_nearest_friendly_static,
            target_dist_to_nearest_friendly_orbiting,
            target_dist_to_nearest_enemy_static,
            target_dist_to_nearest_enemy_orbiting,
            target_enemy_ships_20,
            target_friendly_ships_20,
            target_enemy_ships_40,
            target_friendly_ships_40,
        ) = target_nearby_feats

        return [
            mine.ships,                          # 0
            t_ships,                             # 1
            t_prod,                              # 2
            t_dist,                              # 3
            t_owner,                             # 4
            t_sent,                              # 5
            t_ratio,                             # 6
            t_diff,                              # 7
            t_est,                               # 8
            val_before,                          # 9
            inc_enemy_pre,                       # 10
            inc_enemy_post,                      # 11
            inc_friend_pre,                      # 12
            inc_friend_post,                     # 13
            inc_enemy_src,                       # 14
            inc_friend_src,                      # 15
            mine.production,                     # 16
            glob_owned_p,                        # 17
            glob_enemy_p,                        # 18
            glob_neutral_p,                      # 19
            glob_ships_ratio,                    # 20
            glob_prod_ratio,                     # 21
            dist_to_friendly_centroid,           # 22
            dist_to_enemy_centroid,              # 23
            dist_to_nearest_friendly_static,     # 24
            dist_to_nearest_friendly_orbiting,   # 25
            dist_to_nearest_enemy_static,        # 26
            dist_to_nearest_enemy_orbiting,      # 27
            enemy_ships_20,                      # 28
            friendly_ships_20,                   # 29
            enemy_ships_40,                      # 30
            friendly_ships_40,                   # 31
            target_dist_to_friendly_centroid,    # 32
            target_dist_to_enemy_centroid,       # 33
            target_dist_to_nearest_friendly_static,   # 34
            target_dist_to_nearest_friendly_orbiting, # 35
            target_dist_to_nearest_enemy_static,      # 36
            target_dist_to_nearest_enemy_orbiting,    # 37
            target_enemy_ships_20,               # 38
            target_friendly_ships_20,            # 39
            target_enemy_ships_40,               # 40
            target_friendly_ships_40,            # 41
            remaining_neutral_static,            # 42
            remaining_neutral_orbiting,          # 43
            top_enemy_static[0],                 # 44
            top_enemy_static[1],                 # 45
            top_enemy_static[2],                 # 46
            top_enemy_orbit[0],                  # 47
            top_enemy_orbit[1],                  # 48
            top_enemy_orbit[2],                  # 49
            top_friend_static[0],                # 50
            top_friend_static[1],                # 51
            top_friend_static[2],                # 52
            top_friend_orbit[0],                 # 53
            top_friend_orbit[1],                 # 54
            top_friend_orbit[2],                 # 55
            top_neutral_static,                  # 56
            top_neutral_orbit,                   # 57
            progress                             # 58
        ]

    # 0. No-Op Candidate
    if include_noop:
        candidates.append({
            "from_planet": mine,
            "target_planet": None,
            "move": [],
            "features": compile_features(None, 0, 0.0, 0.0, is_noop=True),
            "is_reinforcement": False,
        })

    if mine.ships <= 0:
        return candidates

    our_x = sum(p.x for p in my_planets) / len(my_planets)
    our_y = sum(p.y for p in my_planets) / len(my_planets)

    if enemy_planets:
        enemy_x = sum(p.x for p in enemy_planets) / len(enemy_planets)
        enemy_y = sum(p.y for p in enemy_planets) / len(enemy_planets)
    else:
        enemy_x, enemy_y = 50.0, 50.0

    tactics_targets = []

    # 1. Nearest Static Enemy
    if static_enemy:
        t = min(static_enemy, key=lambda p: math.hypot(mine.x - p.x, mine.y - p.y))
        tactics_targets.append(t)

    # 2. Nearest Orbiting Enemy
    if orbiting_enemy:
        t = min(orbiting_enemy, key=lambda p: math.hypot(mine.x - p.x, mine.y - p.y))
        tactics_targets.append(t)

    # Helper to compute efficiency target
    def get_efficiency_target(planet_list):
        best_t = None
        best_eff = -1.0
        for p in planet_list:
            ships_rep = max(1, int(mine.ships * 0.5))
            angle, est_time, dist = calculate_lead_angle_and_time(
                mine, p, ships_rep, angular_velocity, comets, comet_planet_ids, max_speed=ship_speed, orbit_cache=orbit_cache
            )
            if est_time > 30.0 or check_sun_collision_cached(mine.id, p.id, mine.x, mine.y, mine.x + math.cos(angle)*dist, mine.y + math.sin(angle)*dist):
                continue
            eff = p.production / (max(1.0, p.ships) * max(1.0, est_time))
            if eff > best_eff:
                best_eff = eff
                best_t = p
        if best_t is not None:
            tactics_targets.append(best_t)

    # 3. Highest Efficiency Static Enemy
    get_efficiency_target(static_enemy)

    # 4. Highest Efficiency Orbiting Enemy
    get_efficiency_target(orbiting_enemy)

    # 5. Highest Efficiency Static Neutral (only if remaining > 0)
    if remaining_neutral_static > 0:
        get_efficiency_target(static_neutral)

    # 6. Highest Efficiency Orbiting Neutral (only if remaining > 0)
    if remaining_neutral_orbiting > 0:
        get_efficiency_target(orbiting_neutral)

    # 7. Frontier Target
    if other_planets:
        t = min(other_planets, key=lambda p: math.hypot(our_x - p.x, our_y - p.y))
        tactics_targets.append(t)

    # 8. Deep Target
    if other_planets:
        t = min(other_planets, key=lambda p: math.hypot(enemy_x - p.x, enemy_y - p.y))
        tactics_targets.append(t)

    # Contextual Reinforcements
    other_owned = [p for p in planets if p.owner == player_id and p.id != mine.id]
    if other_owned:
        # 9. Reinforce Frontline Bottleneck
        t = min(other_owned, key=lambda p: math.hypot(enemy_x - p.x, enemy_y - p.y))
        tactics_targets.append(t)

        # 10. Highest Efficiency Defend (Reactive, Vulnerability-Weighted)
        best_t = None
        best_eff = -1.0
        for p in other_owned:
            ships_rep = max(1, int(mine.ships * 0.5))
            angle, est_time, dist = calculate_lead_angle_and_time(
                mine, p, ships_rep, angular_velocity, comets, comet_planet_ids, max_speed=ship_speed, orbit_cache=orbit_cache
            )
            if est_time > 30.0 or check_sun_collision_cached(mine.id, p.id, mine.x, mine.y, mine.x + math.cos(angle)*dist, mine.y + math.sin(angle)*dist):
                continue
            threat = sum(f[6] for f in fleets if f[1] != player_id and destinations.get(f[0], (None,))[0] == p.id) if fleets and destinations else 0.0
            friend_def = p.ships + (sum(f[6] for f in fleets if f[1] == player_id and destinations.get(f[0], (None,))[0] == p.id) if fleets and destinations else 0.0)
            vuln = threat / (friend_def + 1.0)
            eff = (p.production * vuln) / max(1.0, est_time)
            if eff > best_eff:
                best_eff = eff
                best_t = p
        if best_t is not None:
            tactics_targets.append(best_t)

        # 11. Reinforce Closest Orbiting
        orbiting_owned = []
        for p in other_owned:
            if _static_physics_cache and "is_orbiting" in _static_physics_cache:
                orb = _static_physics_cache["is_orbiting"].get(p.id, False)
            else:
                orb = is_planet_orbiting(p, angular_velocity)
            if orb:
                orbiting_owned.append(p)
        if orbiting_owned:
            t = min(orbiting_owned, key=lambda p: math.hypot(mine.x - p.x, mine.y - p.y))
            tactics_targets.append(t)

    # Deduplicate unique targets
    seen_ids = set()
    unique_targets = []
    for t in tactics_targets:
        if t.id not in seen_ids:
            seen_ids.add(t.id)
            unique_targets.append(t)

    # Evaluate options for unique targets
    for target in unique_targets:
        is_reinforcement = (target.owner == player_id)

        # Apply Source Accumulation Gate: if attack, source must have enough ships
        if PRUNE_CANDIDATES and not is_reinforcement:
            min_source_ships = min(SOURCE_ACCUMULATION_LIMIT, mine.production * 3)
            if mine.ships < min_source_ships:
                continue

        ships_options = set()
        ships_options.add(max(1, int(mine.ships * 0.25)))
        ships_options.add(max(1, int(mine.ships * 0.50)))
        ships_options.add(max(1, int(mine.ships * 0.75)))
        ships_options.add(mine.ships)

        if target.owner != player_id:
            needed = target.ships + 1
            if 0 < needed <= mine.ships:
                ships_options.add(needed)

        for ships in sorted(ships_options):
            if 0 < ships <= mine.ships:
                angle, est_time, dist = calculate_lead_angle_and_time(
                    mine, target, ships, angular_velocity, comets, comet_planet_ids, max_speed=ship_speed, orbit_cache=orbit_cache
                )

                if est_time > 30.0:
                    continue
                tx = mine.x + math.cos(angle) * dist
                ty = mine.y + math.sin(angle) * dist
                if check_sun_collision_cached(mine.id, target.id, mine.x, mine.y, tx, ty):
                    continue

                speed = compute_fleet_speed(ships, max_speed=ship_speed)
                expected_defenders = 0.0

                if not is_reinforcement:
                    if fleets and destinations:
                        inc_enemy_pre, _, inc_friend_pre, _ = get_incoming_target_features(
                            target, player_id, fleets, destinations, est_time
                        )
                    else:
                        inc_enemy_pre, inc_friend_pre = 0.0, 0.0
                    expected_defenders = (
                        target.ships
                        + (target.production * est_time if target.owner != -1 else 0.0)
                        + inc_enemy_pre
                        - inc_friend_pre
                    )

                if PRUNE_CANDIDATES:
                    if not is_reinforcement:
                        # Attack constraints
                        if est_time > MAX_TRAVEL_TIME:
                            continue

                        # Capture Feasibility Check
                        is_feasible_capture = (ships >= expected_defenders)

                        # Minimum Fleet Speed Limit
                        min_speed = min(3.5, 1.5 + 2.0 * (step / 200.0))
                        is_fast_enough = (speed >= min_speed or dist <= 15.0)

                        if not (is_feasible_capture or is_fast_enough):
                            continue
                    else:
                        # Reinforcement constraints: avoid single-ship crawl (speed 1.0)
                        if speed < 1.2:
                            continue
                else:
                    if target.owner != player_id and est_time > 13.0:
                        continue

                candidates.append({
                    "from_planet": mine,
                    "target_planet": target,
                    "move": [mine.id, angle, ships],
                    "features": compile_features(target, ships, est_time, dist),
                    "is_reinforcement": is_reinforcement,
                    "ships_sent": ships,
                    "estimated_travel_time": est_time,
                    "distance": dist,
                    "expected_defenders": expected_defenders,
                    "source_orbiting": is_planet_orbiting(mine, angular_velocity),
                    "target_orbiting": is_planet_orbiting(target, angular_velocity),
                    "source_dist_to_enemy_centroid": dist_to_enemy_centroid,
                })

    return candidates


def agent(obs, config=None):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    raw_fleets = obs.get("fleets", []) if isinstance(obs, dict) else obs.fleets

    # Extract orbital velocities and comets if available
    angular_velocity = obs.get("angular_velocity", 0.0) if isinstance(obs, dict) else getattr(obs, "angular_velocity", 0.0)
    comets = obs.get("comets", []) if isinstance(obs, dict) else getattr(obs, "comets", [])
    comet_planet_ids = obs.get("comet_planet_ids", []) if isinstance(obs, dict) else getattr(obs, "comet_planet_ids", [])

    # Parse planets and fleets
    planets = [Planet(*p) for p in raw_planets]
    my_planets = [p for p in planets if p.owner == player]

    if not my_planets:
        return []

    # Get environment configuration parameters
    ship_speed = 6.0
    if config:
        ship_speed = getattr(config, "shipSpeed", 6.0)

    # Initialize static physics cache on step 0
    step = obs.get("step", 0) if isinstance(obs, dict) else obs.step
    if step == 0:
        initialize_static_physics_cache(planets, angular_velocity)

    # Compute strength/value before action
    val_before = compute_value(player, planets, raw_fleets)

    # Precalculate orbits for all planets
    orbit_cache = {}
    for p in planets:
        for k in range(1, 100):
            orbit_cache[(p.id, k)] = predict_planet_position(p, k, angular_velocity, comets, comet_planet_ids)

    # Precompute incoming threats & global stats
    destinations = get_fleet_destinations(
        raw_fleets, planets, angular_velocity, comets, comet_planet_ids, ship_speed
    )
    glob_stats = get_global_features(player, planets, raw_fleets)
    glob_owned_p, glob_enemy_p, glob_neutral_p, glob_ships_ratio, glob_prod_ratio = glob_stats

    # 1. Epsilon exploration
    if random.random() < EPSILON:
        # Construct all possible candidate actions across owned planets
        all_candidates = []
        for mine in my_planets:
            candidates = generate_candidates_for_planet(
                mine, planets, player, val_before, ship_speed,
                angular_velocity, comets, comet_planet_ids,
                destinations, glob_stats, raw_fleets, orbit_cache=orbit_cache,
                step=step, include_noop=False
            )
            cands_no_noop = [c for c in candidates if c["move"]]
            all_candidates.extend(cands_no_noop)

        all_candidates.append({"move": [], "from_planet": None})
        chosen = random.choice(all_candidates)
        return [chosen["move"]] if chosen["move"] else []

    # 2. Exploitation (Greedy Per-Planet Move Selection with Batch Prediction)
    predictor = get_predictor()

    final_moves = []
    planet_candidates = {}
    all_cands_list = []

    for mine in my_planets:
        candidates = generate_candidates_for_planet(
            mine, planets, player, val_before, ship_speed,
            angular_velocity, comets, comet_planet_ids,
            destinations, glob_stats, raw_fleets, orbit_cache=orbit_cache
        )
        if candidates:
            planet_candidates[mine.id] = candidates
            all_cands_list.extend(candidates)

    if not all_cands_list:
        return []

    X = np.array([c["features"] for c in all_cands_list])
    all_scores = predictor.predict(X)

    is_chosen_target = getattr(predictor, "target", None) == "is_chosen"

    idx = 0
    for mine in my_planets:
        if mine.id not in planet_candidates:
            continue
        cands = planet_candidates[mine.id]
        n_cands = len(cands)
        scores = all_scores[idx : idx + n_cands]
        idx += n_cands

        best_idx = np.argmax(scores)
        best_cand = cands[best_idx]
        if best_cand["move"]:
            final_moves.append(best_cand["move"])

    return final_moves
