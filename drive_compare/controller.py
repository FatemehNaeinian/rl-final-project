"""NumPy MPPI with optional constant-velocity traffic prediction.

Units: metres, seconds, radians. Actions: normalized steering, throttle/brake.
The rollout model approximates MetaDrive's Bullet physics; it is not a clone.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np


@dataclass
class MPPIConfig:
    samples: int = 128
    horizon: int = 40
    dt: float = 0.1
    target_speed: float = 6.0
    temperature: float = 5.0
    steering_noise: float = 0.12
    throttle_noise: float = 0.35
    wheelbase: float = 2.46894
    max_steering: float = np.deg2rad(40)
    acceleration: float = 2.9
    braking: float = 5.0  # approximate; verify before traffic experiments
    seed: int = 0
    ego_length: float = 4.515
    ego_width: float = 1.852
    clearance_margin: float = 0.8
    time_headway: float = 1.2
    clearance_checks: bool = True
    prediction_uncertainty: float = 0.2  # metres per second of lookahead
    speed_weight: float = 3.0
    guide_empty_traffic: bool = True
    lateral_weight: float = 24.0
    heading_weight: float = 18.0


def rectangle_gap(states, obstacles, ego_length, ego_width):
    """Signed separating-axis gap, shape (K,N), in metres.

    Obstacles: [x,y,vx,vy,yaw,length,width]. Positive means separated;
    negative means overlap. Positive values are a conservative lower bound on
    Euclidean rectangle distance, NOT an exact bumper clearance.
    """
    dx = obstacles[None, :, 0] - states[:, None, 0]
    dy = obstacles[None, :, 1] - states[:, None, 1]
    ce, se = np.cos(states[:, 2])[:, None], np.sin(states[:, 2])[:, None]
    co, so = np.cos(obstacles[:, 4])[None], np.sin(obstacles[:, 4])[None]
    ca, sa = abs(ce*co + se*so), abs(se*co - ce*so)
    le, we = ego_length/2, ego_width/2
    lo, wo = obstacles[None, :, 5]/2, obstacles[None, :, 6]/2
    # Four scalar projections replace a K x N x 4 x 2 temporary tensor.
    gap = abs(dx*ce + dy*se) - le - lo*ca - wo*sa
    np.maximum(gap, abs(-dx*se + dy*ce) - we - lo*sa - wo*ca, out=gap)
    np.maximum(gap, abs(dx*co + dy*so) - lo - le*ca - we*sa, out=gap)
    np.maximum(gap, abs(-dx*so + dy*co) - wo - le*sa - we*ca, out=gap)
    return gap



def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class MPPIController:
    def __init__(self, config=None):
        self.cfg = config or MPPIConfig()
        c = self.cfg
        if c.samples < 2 or c.horizon < 1 or min(c.dt, c.temperature, c.wheelbase,
                                                c.steering_noise, c.throttle_noise) <= 0:
            raise ValueError("Invalid MPPI configuration")
        self.rng = np.random.default_rng(c.seed)
        self.plan = np.zeros((c.horizon, 2))
        self.previous_action = np.zeros(2)
        self.sigma = np.array([c.steering_noise, c.throttle_noise])
        self.brake_fallbacks = 0
        self.plan_replacements = 0
        self.last_feasible_rollouts = c.samples

    def plan_clearance(self, state, plan, predictions, speed_limit=None):
        """Check final weighted plan, since averaging need not preserve clearance."""
        states = np.asarray(state, dtype=float)[None].copy()
        for t, action in enumerate(plan):
            states = self.predict(states, action[None])
            gap = rectangle_gap(states, predictions[t], self.cfg.ego_length, self.cfg.ego_width)
            if np.any(gap < self.cfg.clearance_margin):
                return False
            if speed_limit is not None and states[0,3]>max(speed_limit,state[3]-self.cfg.braking*(t+1)*self.cfg.dt)+.05:
                return False
        return True

    def predict(self, states, actions):
        """Vectorized kinematic bicycle step, state = [x, y, yaw, speed]."""
        c = self.cfg
        result = np.array(states, dtype=float, copy=True)
        yaw, speed = states[:, 2], states[:, 3]
        result[:, 0] += speed * np.cos(yaw) * c.dt
        result[:, 1] += speed * np.sin(yaw) * c.dt
        result[:, 2] = wrap(yaw + speed / c.wheelbase *
                           np.tan(actions[:, 0] * c.max_steering) * c.dt)
        accel = np.where(actions[:, 1] >= 0,
                         c.acceleration * actions[:, 1], c.braking * actions[:, 1])
        result[:, 3] = np.clip(speed + accel * c.dt, 0, 15)
        return result

    def act(self, state, reference, obstacles=None, stop_line=None, speed_limit=None):
        """Reference rows: x, y, tangent yaw, allowed lane-centre error.

        A soft boundary penalty is used, not a hard safety constraint. MPPI uses
        Gaussian perturbations with projected action bounds and a warm start.
        """
        c = self.cfg
        if speed_limit is not None and (not np.isfinite(speed_limit) or speed_limit<=0):
            raise ValueError('Speed limit must be finite and positive')
        obstacles = np.empty((0, 7)) if obstacles is None else np.asarray(obstacles, dtype=float)
        if obstacles.ndim != 2 or obstacles.shape[1] not in (7, 8):
            raise ValueError('Expected obstacle rows [x,y,vx,vy,yaw,length,width,(yaw_rate)]')
        if not np.isfinite(obstacles).all() or np.any(obstacles[:, 5:7] <= 0):
            raise ValueError('Obstacle states must be finite with positive footprint dimensions')
        noise = self.rng.normal(size=(c.samples, c.horizon, 2)) * self.sigma
        noise[0] = 0  # include the unperturbed warm start
        candidates = np.clip(self.plan[None] + noise, -1, 1)
        if len(obstacles) or speed_limit is not None:
            # Explicit stopping trajectory helps exploration when the warm start
            # is accelerating. This is a candidate, not an emergency override.
            candidates[1, :, 0] = 0
            candidates[1, :, 1] = -1
            # This extra deterministic candidate is not drawn from the Gaussian
            # proposal. Exclude its cross term to avoid artificially rewarding
            # a full brake sequence when the nominal plan accelerates.
            noise[1] = 0
            if speed_limit is not None:candidates[1,:,0]=self.plan[:,0]
        if len(obstacles) or c.guide_empty_traffic:
            # Smooth route-following proposals complement independent Gaussian
            # noise. They are heuristic deterministic proposals, not exact MPPI.
            for index, speed_target in enumerate([2., 4., c.target_speed], start=2):
                if index >= c.samples:
                    break
                guided = np.asarray(state, dtype=float)[None].copy()
                for t in range(c.horizon):
                    nearest = np.argmin(np.sum((reference[:, :2]-guided[0, :2])**2, axis=1))
                    distances = np.linalg.norm(reference[:, :2]-reference[nearest, :2], axis=1)
                    choices = np.flatnonzero((np.arange(len(reference)) >= nearest) & (distances >= max(3., guided[0,3])))
                    target = reference[choices[0] if len(choices) else -1, :2]
                    delta = target-guided[0,:2]
                    angle = wrap(np.arctan2(delta[1],delta[0])-guided[0,2])
                    steer = np.arctan2(2*c.wheelbase*np.sin(angle), max(np.linalg.norm(delta), 1.))/c.max_steering
                    throttle = .8*(speed_target-guided[0,3])/c.acceleration
                    candidates[index,t] = np.clip([steer, throttle], -1, 1)
                    guided = self.predict(guided,candidates[index,t][None])
                noise[index] = 0
        states = np.repeat(np.asarray(state, dtype=float)[None], c.samples, axis=0)
        costs = np.zeros(c.samples)
        feasible = np.ones(c.samples, dtype=bool)
        predictions = []
        for t in range(c.horizon):
            predicted = obstacles[:, :7].copy()
            tau = (t+1)*c.dt
            omega = obstacles[:, 7] if obstacles.shape[1] == 8 else np.zeros(len(obstacles))
            turn = omega*tau
            a = np.full(len(obstacles), tau)
            b = np.zeros(len(obstacles))
            np.divide(np.sin(turn), omega, out=a, where=abs(omega)>1e-5)
            np.divide(1-np.cos(turn), omega, out=b, where=abs(omega)>1e-5)
            vx, vy = obstacles[:, 2], obstacles[:, 3]
            predicted[:, 0] += a*vx - b*vy
            predicted[:, 1] += b*vx + a*vy
            predicted[:, 2] = vx*np.cos(turn)-vy*np.sin(turn)
            predicted[:, 3] = vx*np.sin(turn)+vy*np.cos(turn)
            predicted[:, 4] += turn
            # Inflate predicted footprints for growing motion uncertainty.
            predicted[:, 5:7] += 2*c.prediction_uncertainty*tau
            predictions.append(predicted)
        last = np.repeat(self.previous_action[None], c.samples, axis=0)
        rollout_start = perf_counter()
        # Standard nominal-control / perturbation term; bounds make this an
        # approximate, projected MPPI implementation.
        costs += c.temperature * np.sum(self.plan[None] * noise / self.sigma**2, axis=(1, 2))
        for t in range(c.horizon):
            action = candidates[:, t]
            states = self.predict(states, action)
            if speed_limit is not None:
                permitted=max(speed_limit,state[3]-c.braking*(t+1)*c.dt)+.05
                feasible &= states[:,3]<=permitted
            dist2 = ((states[:, None, 0] - reference[None, :, 0])**2
                     + (states[:, None, 1] - reference[None, :, 1])**2)
            nearest = np.argmin(dist2, axis=1)
            error2 = dist2[np.arange(c.samples), nearest]
            heading_error = wrap(states[:, 2] - reference[nearest, 2])
            outside = np.maximum(np.sqrt(error2) - reference[nearest, 3], 0)
            if stop_line is not None:
                normal = np.array([np.cos(stop_line[2]), np.sin(stop_line[2])])
                past_line = (states[:, :2]-stop_line[:2]) @ normal
                costs += 100000*np.maximum(past_line,0)**2
                feasible &= past_line <= 0
            costs += (c.lateral_weight * error2 + c.heading_weight * heading_error**2
                      + c.speed_weight * (states[:, 3] - c.target_speed)**2
                      + 1500 * outside**2
                      + 0.2 * np.sum(action**2, axis=1)
                      + 2 * (action[:, 0] - last[:, 0])**2
                      + 0.2 * (action[:, 1] - last[:, 1])**2)
            if len(obstacles):
                predicted = predictions[t]
                gaps = rectangle_gap(states, predicted, c.ego_length, c.ego_width)
                feasible &= np.all(gaps >= c.clearance_margin, axis=1)
                costs += np.sum(100000 * (gaps <= 0)
                                + 2000 * np.maximum(c.clearance_margin - gaps, 0)**2, axis=1)
                # Speed-dependent following distance, including closing-speed
                # stopping distance. This is also a soft penalty.
                delta = predicted[None, :, :2] - states[:, None, :2]
                forward = np.stack([np.cos(states[:, 2]), np.sin(states[:, 2])], axis=1)
                side = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
                along = np.sum(delta * forward[:, None], axis=2)
                across = abs(np.sum(delta * side[:, None], axis=2))
                angle = predicted[None, :, 4] - states[:, None, 2]
                other_long = predicted[None, :, 5]/2 * abs(np.cos(angle)) + predicted[None, :, 6]/2 * abs(np.sin(angle))
                other_side = predicted[None, :, 5]/2 * abs(np.sin(angle)) + predicted[None, :, 6]/2 * abs(np.cos(angle))
                bumper_gap = along - c.ego_length/2 - other_long
                ahead = (along > 0) & (across < c.ego_width/2 + other_side + 0.2)
                other_speed = np.sum(predicted[None, :, 2:4] * forward[:, None], axis=2)
                closing = np.maximum(states[:, None, 3] - other_speed, 0)
                desired = 2 + c.time_headway * states[:, None, 3] + closing**2/(2*c.braking)
                costs += 12 * np.sum(np.where(ahead, np.maximum(desired - bumper_gap, 0)**2, 0), axis=1)
            last = action
        self.last_rollout_ms = 1000 * (perf_counter() - rollout_start)
        checked = (len(obstacles) or stop_line is not None or speed_limit is not None) and c.clearance_checks
        self.last_feasible_rollouts = int(feasible.sum())
        if checked and not feasible.any():
            # Preserve the planned steering while applying full braking. This is
            # a heuristic fallback, not an MPC/QP or a formal safety guarantee.
            self.brake_fallbacks += 1
            action = np.array([self.plan[0, 0], -1.])
            self.plan[:, 1] = -1.
            self.previous_action = action.copy()
            return action
        if checked:
            costs = np.where(feasible, costs, np.inf)
        weights = np.exp(-(costs - costs.min()) / c.temperature)
        weights /= weights.sum()
        self.plan = np.einsum('k,kth->th', weights, candidates)
        if checked and not self.plan_clearance(state, self.plan, predictions, speed_limit):
            self.plan_replacements += 1
            self.plan = candidates[np.argmin(costs)].copy()
        action = self.plan[0].copy()
        self.plan[:-1] = self.plan[1:]
        self.plan[-1] = self.plan[-2] if c.horizon > 1 else action
        self.previous_action = action.copy()
        return action
