"""Pure geometry helpers (no simulator access), so they can be unit-tested."""
import numpy as np


def box_corners(x, y, yaw, length, width):
    """Corners (4x2) of an oriented rectangle centred at (x, y)."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([1, 1, -1, -1]) * length / 2
    dy = np.array([1, -1, -1, 1]) * width / 2
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy], axis=1)


def boxes_overlap(a, b, margin=0.0):
    """Separating-axis test for two convex quads (4x2 corner arrays), each inflated by `margin` metres."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            axis = axis / (np.linalg.norm(axis) + 1e-12)
            pa, pb = a @ axis, b @ axis
            if pa.max() + margin < pb.min() - margin or pb.max() + margin < pa.min() - margin:
                return False
    return True


def ctrv_rollout(x, y, yaw, speed, yaw_rate, horizon, dt):
    """Constant-turn-rate-and-velocity prediction. Returns (T, 3) array of x, y, yaw for t = dt..horizon."""
    n = int(round(horizon / dt))
    out = np.empty((n, 3))
    for k in range(n):
        yaw = yaw + yaw_rate * dt
        x = x + speed * np.cos(yaw) * dt
        y = y + speed * np.sin(yaw) * dt
        out[k] = (x, y, yaw)
    return out


def time_to_collision(ego, others, horizon=3.0, dt=0.1, margin=0.3):
    """First predicted time at which the ego box overlaps any other box.

    ego: dict x, y, yaw, speed, yaw_rate, length, width (current state only).
    others: list of dicts x, y, yaw, vx, vy, length, width (current state, constant-velocity forecast).
    Returns (ttc_seconds or inf, index of the conflicting actor or -1).
    """
    if not others:
        return np.inf, -1
    traj = ctrv_rollout(ego["x"], ego["y"], ego["yaw"], ego["speed"], ego["yaw_rate"], horizon, dt)
    # t = 0: current overlap counts as immediate conflict
    states = np.vstack([[ego["x"], ego["y"], ego["yaw"]], traj])
    for k, (ex, ey, eyaw) in enumerate(states):
        t = k * dt
        eb = box_corners(ex, ey, eyaw, ego["length"], ego["width"])
        for j, o in enumerate(others):
            ox, oy = o["x"] + o["vx"] * t, o["y"] + o["vy"] * t
            # quick reject by distance
            if np.hypot(ox - ex, oy - ey) > (ego["length"] + o["length"]) / 2 + 2 * margin + 1.0:
                continue
            ob = box_corners(ox, oy, o["yaw"], o["length"], o["width"])
            if boxes_overlap(eb, ob, margin):
                return t, j
    return np.inf, -1


def lateral_half_extent(length, width, rel_heading):
    """Half of the footprint's extent across the lane for a car yawed by rel_heading to the lane."""
    return 0.5 * width * abs(np.cos(rel_heading)) + 0.5 * length * abs(np.sin(rel_heading))


def gap_nearest(ego, others):
    """Current-state baseline signal: smallest centre distance minus half lengths (crude bumper gap)."""
    if not others:
        return np.inf
    return min(np.hypot(o["x"] - ego["x"], o["y"] - ego["y"]) - (ego["length"] + o["length"]) / 2 for o in others)
