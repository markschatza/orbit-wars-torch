import math

def get_planet_info(p):
    """Helper to extract id, x, y, and radius from Planet object, dict, or list/tuple."""
    try:
        return p.id, p.x, p.y, p.radius
    except AttributeError:
        if isinstance(p, dict):
            return p.get("id", 0), p.get("x", 0.0), p.get("y", 0.0), p.get("radius", 1.0)
        else:
            # Assuming list/tuple: [id, owner, x, y, radius, ships, production]
            return p[0], p[2], p[3], p[4]


def predict_planet_position(planet, k, angular_velocity=0.0, comets=None, comet_planet_ids=None):
    """Predicts a planet's (x, y) coordinates k steps in the future."""
    p_id, x, y, radius = get_planet_info(planet)

    # 1. Check if the planet is a comet
    if comet_planet_ids and p_id in comet_planet_ids and comets:
        for group in comets:
            # Handle both SimpleNamespace and dict for group
            planet_ids = getattr(group, "planet_ids", None) or group.get("planet_ids", [])
            if p_id in planet_ids:
                try:
                    idx_in_group = list(planet_ids).index(p_id)
                    paths = getattr(group, "paths", None) or group.get("paths", [])
                    p_path = paths[idx_in_group]
                    path_index = getattr(group, "path_index", None)
                    if path_index is None:
                        path_index = group.get("path_index", -1)

                    target_idx = path_index + k
                    if target_idx < 0:
                        return (x, y)
                    elif target_idx >= len(p_path):
                        return tuple(p_path[-1])
                    else:
                        return tuple(p_path[target_idx])
                except (ValueError, IndexError):
                    pass

    # 2. Check if the planet is orbiting the sun
    if angular_velocity == 0.0:
        return (x, y)

    CENTER = 50.0
    ROTATION_RADIUS_LIMIT = 50.0
    dx = x - CENTER
    dy = y - CENTER
    r = math.sqrt(dx**2 + dy**2)

    if r + radius < ROTATION_RADIUS_LIMIT:
        # Orbiting planet
        curr_angle = math.atan2(dy, dx)
        future_angle = curr_angle + angular_velocity * k
        return (
            CENTER + r * math.cos(future_angle),
            CENTER + r * math.sin(future_angle)
        )

    # 3. Static planet (remains at current position)
    return (x, y)


def compute_fleet_speed(ships, max_speed=6.0):
    """Calculates fleet speed based on ship count."""
    if ships <= 1:
        return 1.0
    ratio = math.log(ships) / math.log(1000)
    speed = 1.0 + (max_speed - 1.0) * (ratio ** 1.5)
    return min(speed, max_speed)


_static_physics_cache = {}

def get_static_physics_cache():
    global _static_physics_cache
    return _static_physics_cache

def is_planet_orbiting(p, angular_velocity):
    p_id, x, y, radius = get_planet_info(p)
    CENTER = 50.0
    ROTATION_RADIUS_LIMIT = 50.0
    dx = x - CENTER
    dy = y - CENTER
    r = math.sqrt(dx**2 + dy**2)
    return (r + radius < ROTATION_RADIUS_LIMIT) and (angular_velocity != 0.0)

def initialize_static_physics_cache(planets, angular_velocity):
    global _static_physics_cache
    _static_physics_cache = {
        "distances": {},
        "sun_collisions": {},
        "is_orbiting": {}
    }
    for p in planets:
        p_id = p.id if hasattr(p, "id") else p[0]
        _static_physics_cache["is_orbiting"][p_id] = is_planet_orbiting(p, angular_velocity)

    for p1 in planets:
        p1_id = p1.id if hasattr(p1, "id") else p1[0]
        p1_x = p1.x if hasattr(p1, "x") else p1[2]
        p1_y = p1.y if hasattr(p1, "y") else p1[3]
        if _static_physics_cache["is_orbiting"][p1_id]:
            continue
        for p2 in planets:
            p2_id = p2.id if hasattr(p2, "id") else p2[0]
            p2_x = p2.x if hasattr(p2, "x") else p2[2]
            p2_y = p2.y if hasattr(p2, "y") else p2[3]
            if _static_physics_cache["is_orbiting"][p2_id]:
                continue
            dist = math.hypot(p2_x - p1_x, p2_y - p1_y)
            sun_coll = check_sun_collision(p1_x, p1_y, p2_x, p2_y)
            _static_physics_cache["distances"][(p1_id, p2_id)] = dist
            _static_physics_cache["sun_collisions"][(p1_id, p2_id)] = sun_coll

def check_sun_collision_cached(mine_id, target_id, sx, sy, tx, ty):
    global _static_physics_cache
    if (_static_physics_cache and
        "sun_collisions" in _static_physics_cache and
        (mine_id, target_id) in _static_physics_cache["sun_collisions"]):
        return _static_physics_cache["sun_collisions"][(mine_id, target_id)]
    return check_sun_collision(sx, sy, tx, ty)

def calculate_lead_angle_and_time(mine, target, ships, angular_velocity=0.0, comets=None, comet_planet_ids=None, max_speed=6.0, orbit_cache=None):
    """Calculates lead angle, arrival step k, and predicted travel distance."""
    m_id, m_x, m_y, _ = get_planet_info(mine)
    t_id, t_x, t_y, t_radius = get_planet_info(target)

    speed = compute_fleet_speed(ships, max_speed)

    global _static_physics_cache
    if (_static_physics_cache and
        "distances" in _static_physics_cache and
        (m_id, t_id) in _static_physics_cache["distances"]):
        dist = _static_physics_cache["distances"][(m_id, t_id)]
        k_req = math.ceil((dist - t_radius) / speed)
        k_req = max(1, k_req)
        if k_req < 100:
            angle = math.atan2(t_y - m_y, t_x - m_x)
            return angle, float(k_req), dist

    # 1. Comet check
    is_comet = comet_planet_ids and t_id in comet_planet_ids

    CENTER = 50.0
    ROTATION_RADIUS_LIMIT = 50.0
    dx = t_x - CENTER
    dy = t_y - CENTER
    r = math.sqrt(dx**2 + dy**2)

    is_orbiting = (r + t_radius < ROTATION_RADIUS_LIMIT) and (angular_velocity != 0.0)

    if is_orbiting or is_comet:
        curr_angle = math.atan2(dy, dx) if is_orbiting else None

        comet_path = None
        path_index = -1
        if is_comet and comets and orbit_cache is None:
            for group in comets:
                planet_ids = getattr(group, "planet_ids", None) or group.get("planet_ids", [])
                if t_id in planet_ids:
                    try:
                        idx_in_group = list(planet_ids).index(t_id)
                        paths = getattr(group, "paths", None) or group.get("paths", [])
                        comet_path = paths[idx_in_group]
                        path_index = getattr(group, "path_index", None)
                        if path_index is None:
                            path_index = group.get("path_index", -1)
                        break
                    except (ValueError, IndexError):
                        pass

        for k in range(1, 100):
            if orbit_cache is not None and (t_id, k) in orbit_cache:
                px, py = orbit_cache[(t_id, k)]
            elif is_orbiting:
                future_angle = curr_angle + angular_velocity * k
                px = CENTER + r * math.cos(future_angle)
                py = CENTER + r * math.sin(future_angle)
            else:
                if comet_path is not None:
                    target_idx = path_index + k
                    if target_idx < 0:
                        px, py = t_x, t_y
                    elif target_idx >= len(comet_path):
                        px, py = comet_path[-1]
                    else:
                        px, py = comet_path[target_idx]
                else:
                    px, py = t_x, t_y

            dist = math.hypot(px - m_x, py - m_y)
            if speed * k >= dist - t_radius:
                angle = math.atan2(py - m_y, px - m_x)
                return angle, float(k), dist
    else:
        # 3. Static planet: compute analytically, NO LOOP!
        dist = math.hypot(t_x - m_x, t_y - m_y)
        k_req = math.ceil((dist - t_radius) / speed)
        k_req = max(1, k_req)
        if k_req < 100:
            angle = math.atan2(t_y - m_y, t_x - m_x)
            return angle, float(k_req), dist

    # Fallback to straight-line aiming if target is unreachable
    angle = math.atan2(t_y - m_y, t_x - m_x)
    dist = math.hypot(t_x - m_x, t_y - m_y)
    return angle, dist / speed, dist


def calculate_lead_angle(mine, target, ships, angular_velocity=0.0, comets=None, comet_planet_ids=None, max_speed=6.0, orbit_cache=None):
    """Finds the angle to lead target so that a launched fleet intersects the moving planet."""
    angle, _, _ = calculate_lead_angle_and_time(mine, target, ships, angular_velocity, comets, comet_planet_ids, max_speed, orbit_cache)
    return angle


def check_sun_collision(sx, sy, tx, ty):
    """Checks if the segment from (sx, sy) to (tx, ty) intersects the sun (center 50.0, 50.0, radius 10.0)
    using an analytical point-to-segment distance calculation with squared distances.
    """
    dx = tx - sx
    dy = ty - sy
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        dist_sq = (sx - 50.0) ** 2 + (sy - 50.0) ** 2
        return dist_sq < 100.0

    t = ((50.0 - sx) * dx + (50.0 - sy) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0

    proj_x = sx + t * dx
    proj_y = sy + t * dy
    dist_sq = (proj_x - 50.0) ** 2 + (proj_y - 50.0) ** 2
    return dist_sq < 100.0
