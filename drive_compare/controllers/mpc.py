"""Nonlinear MPC with CasADi (Opti stack + IPOPT) on the shared vehicle model and traffic prediction.

The optimization problem is built once; each step only updates its parameters (current state, reference,
predicted traffic) and warm-starts from the previous solution shifted by one step. The first action of the
optimal sequence is applied (receding horizon). See predictive.py for the stage cost.
"""
from __future__ import annotations

import os

import numpy as np

from ..state import wrap_angle
from ..vehicle_model import NU, NX, load_params, step
from .base import Controller
from .predictive import (CostWeights, build_reference, padded_actor_costs, padded_traffic_prediction,
                         reference_curvature, road_band)


def _limit_solver_threads():
    """One linear-algebra thread for IPOPT/MUMPS: worker threads competing with the simulator roughly doubled
    the rare >100 ms decision-time spikes in testing. Called before casadi is first imported, and only when an
    MPC controller is created, so other code in the process is unaffected. setdefault keeps any user choice."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _relu(z, eps):
    """max(z, 0), smoothed with width eps when eps > 0."""
    import casadi as ca
    return ca.fmax(z, 0) if eps <= 0 else 0.5 * (z + ca.sqrt(z * z + eps * eps))


class MPCController(Controller):
    name = "mpc"
    route_lane = "middle"  # dashed lines on both sides; the outer lanes border solid lines (see build_route)

    def __init__(self, weights: CostWeights | None = None, max_iter: int = 60, max_time: float = 0.5,
                 time_limit: str = "wall", smooth: float = 0.02, warm_start_duals: bool = False,
                 ipopt_options: dict | None = None, actor_costs: bool = False):
        """
        max_iter: IPOPT iteration cap per decision; with the default max_time it is the binding limit, so results
            are reproducible (same seed -> same episode).
        max_time / time_limit: IPOPT time cap in seconds, measured as "wall" (wall-clock) or "cpu" time. A safety
            net only: a tight wall-clock cap (e.g. 0.08) made results depend on machine load. With 0.5, ~0.1% of
            decisions exceeded the 100 ms control period on 400 dev episodes.
        smooth: smoothing width for the model's kinks (throttle/brake switch, speed clamp) and the road-edge
            penalty; 0 = exact non-smooth model. With 0.02, IPOPT converged on 99.6-99.9% of steps instead of
            92.6-94.9%, and the 95th-percentile decision time fell from ~43 ms to ~11 ms (20 dev seeds).
        warm_start_duals: also warm-start IPOPT's constraint multipliers (tested: no benefit; off).
        actor_costs: give each traffic entry its own proximity weight and shape (WorldState.traffic_weight /
            traffic_hinge; used by the city benchmark for pedestrians). Off = the problem used on the procedural maps.
        """
        self.p = load_params()
        self.w = weights or CostWeights()
        self.max_iter = max_iter
        self.max_time = max_time
        self.time_limit = time_limit
        self.smooth = smooth
        self.warm_start_duals = warm_start_duals
        self.ipopt_options = ipopt_options or {}
        self.actor_costs = actor_costs
        self._lam_g = None
        _limit_solver_threads()
        self._build()
        self.stats = {"solves": 0, "failures": 0}

    # ------------------------------------------------------------------ problem construction
    def _build(self):
        import casadi as ca
        p, w = self.p, self.w
        H, M = w.horizon, w.max_vehicles
        opti = ca.Opti()
        X = opti.variable(NX, H + 1)
        U = opti.variable(NU, H)
        x0 = opti.parameter(NX)
        u_prev = opti.parameter(NU)
        ref_xy = opti.parameter(2, H)
        ref_yaw = opti.parameter(1, H)
        v_des = opti.parameter(1, H)
        kappa = opti.parameter(1, H)
        tr_x = opti.parameter(M, H)
        tr_y = opti.parameter(M, H)
        tr_c = opti.parameter(M)
        tr_w = opti.parameter(M) if self.actor_costs else None  # per-actor proximity weight
        tr_h = opti.parameter(M) if self.actor_costs else None  # per-actor shape: 1 hinge, 0 Gaussian
        tr_s = opti.parameter(M)
        tr_a = opti.parameter(M)
        tr_b = opti.parameter(M)
        lat_lo = opti.parameter()
        lat_hi = opti.parameter()

        opti.subject_to(X[:, 0] == x0)
        cost = 0
        for k in range(H):
            opti.subject_to(X[:, k + 1] == step(p, X[:, k], U[:, k], backend="casadi", smooth=self.smooth))
            xk = X[:, k + 1]
            # contouring-style lateral error w.r.t. the reference point
            dx, dy = xk[0] - ref_xy[0, k], xk[1] - ref_xy[1, k]
            e_lat = -ca.sin(ref_yaw[k]) * dx + ca.cos(ref_yaw[k]) * dy
            e_lag = ca.cos(ref_yaw[k]) * dx + ca.sin(ref_yaw[k]) * dy
            if w.curvature_correction:
                # a point e_lag along the tangent is off the curved route by ~kappa * e_lag^2 / 2 (to the outside)
                e_lat = e_lat - 0.5 * kappa[k] * e_lag**2
            cost += w.w_lateral * e_lat**2 + w.w_lag * e_lag**2
            # road edges: lat_lo/lat_hi already include the half-width and margin; when the car is yawed by
            # `he` relative to the road, its front corner reaches a further (L/2)|sin he| sideways
            he = xk[2] - ref_yaw[k]
            corner = 0.5 * p.length * ca.sqrt(ca.sin(he)**2 + 1e-4)
            cost += w.w_road * (_relu(e_lat + corner - lat_hi, self.smooth)**2 +
                                _relu(lat_lo - (e_lat - corner), self.smooth)**2)
            cost += w.w_heading * (xk[2] - ref_yaw[k])**2
            cost += w.w_speed * (xk[3] - v_des[k])**2
            cost += w.w_steer * U[0, k]**2 + w.w_throttle * U[1, k]**2
            du = U[:, k] - (u_prev if k == 0 else U[:, k - 1])
            cost += w.w_steer_rate * du[0]**2 + w.w_throttle_rate * du[1]**2
            # proximity to each predicted traffic vehicle (ellipse in that vehicle's frame)
            rx, ry = xk[0] - tr_x[:, k], xk[1] - tr_y[:, k]
            lon = (tr_c * rx + tr_s * ry) / tr_a
            lat = (-tr_s * rx + tr_c * ry) / tr_b
            q = lon**2 + lat**2  # < 1 inside the safety ellipse
            if self.actor_costs:
                # hinge actors use a squarer region (power 4): an ellipse inscribed in the car + actor rectangle cuts
                # deep inside its corners, so an actor off the car's front corner could be 0.4 m away at zero cost
                q4 = lon**4 + lat**4
                cost += ca.sum1(tr_w * (tr_h * _relu(1 - q4, self.smooth)**2 + (1 - tr_h) * ca.exp(-0.5 * q)))
            elif w.proximity == "hinge":
                cost += w.w_proximity * ca.sum1(_relu(1 - q, self.smooth)**2)
            else:
                cost += w.w_proximity * ca.sum1(ca.exp(-0.5 * q))
            if k == H - 1 and w.w_terminal > 0:
                # terminal cost l_f on the final predicted state: extra weight on ending the plan on the route,
                # aligned with it and at the desired speed
                cost += w.w_terminal * (w.w_lateral * e_lat**2 + w.w_heading * he**2 + w.w_speed * (xk[3] - v_des[k])**2)
        opti.subject_to(opti.bounded(-1, U, 1))
        opti.minimize(cost)
        ipopt = {
            "print_level": 0,
            "sb": "yes",
            "max_iter": self.max_iter,
            f"max_{self.time_limit}_time": self.max_time,
            "tol": 1e-4,
            "acceptable_tol": 1e-2,
            "warm_start_init_point": "yes",
        }
        ipopt.update(self.ipopt_options)
        opti.solver("ipopt", {"print_time": False, "expand": True}, ipopt)
        self.opti, self.X, self.U = opti, X, U
        self.par = dict(x0=x0, u_prev=u_prev, ref_xy=ref_xy, ref_yaw=ref_yaw, v_des=v_des, tr_x=tr_x, tr_y=tr_y,
                        tr_c=tr_c, tr_s=tr_s, tr_a=tr_a, tr_b=tr_b, lat_lo=lat_lo, lat_hi=lat_hi, kappa=kappa)
        if self.actor_costs:
            self.par.update(tr_w=tr_w, tr_h=tr_h)

    # ------------------------------------------------------------------ control loop
    def reset(self, env, ws):
        H = self.w.horizon
        self.U_guess = np.tile([0.0, 0.3], (H, 1))
        self.X_guess = None
        self.v_plan = None
        self.u_prev = np.zeros(NU)
        self._lam_g = None

    def act(self, obs, ws):
        p, w, H = self.p, self.w, self.w.horizon
        x0 = ws.ego_state
        ref_xy, ref_yaw, v_des = build_reference(ws, w, p.dt, self.v_plan)
        txy, tc, ts, ta, tb = padded_traffic_prediction(ws, w, p.dt)
        opti, par = self.opti, self.par
        opti.set_value(par["x0"], x0)
        opti.set_value(par["u_prev"], self.u_prev)
        opti.set_value(par["ref_xy"], ref_xy.T)
        opti.set_value(par["ref_yaw"], ref_yaw[None])
        opti.set_value(par["v_des"], v_des[None])
        opti.set_value(par["kappa"], reference_curvature(ws, w, p.dt, self.v_plan)[None])
        opti.set_value(par["tr_x"], txy[:, :, 0].T)
        opti.set_value(par["tr_y"], txy[:, :, 1].T)
        lo, hi = road_band(ws, w)
        for name, val in (("tr_c", tc), ("tr_s", ts), ("tr_a", ta), ("tr_b", tb), ("lat_lo", lo), ("lat_hi", hi)):
            opti.set_value(par[name], val)
        if self.actor_costs:
            weight, hinge = padded_actor_costs(ws, w)
            opti.set_value(par["tr_w"], weight)
            opti.set_value(par["tr_h"], hinge)
        # warm start: previous solution shifted by one step (or a rollout of the guess at the start)
        if self.X_guess is None:
            xs = [x0]
            for k in range(H):
                xs.append(step(p, xs[-1], self.U_guess[k]))
            self.X_guess = np.array(xs)
        X_init = self.X_guess.copy()
        # the simulator reports yaw wrapped to [-pi, pi]: when it wraps (driving along +-pi), shift the warm start
        # onto the same branch as x0. Otherwise it starts 2*pi away, IPOPT fails, and the following solves
        # warm-started from that failure can settle on a wrong plan (seen as full steering on a straight road)
        X_init[:, 2] += (x0[2] - X_init[0, 2]) - wrap_angle(x0[2] - X_init[0, 2])
        X_init[0] = x0
        opti.set_initial(self.X, X_init.T)
        opti.set_initial(self.U, self.U_guess.T)
        if self.warm_start_duals and self._lam_g is not None:
            opti.set_initial(opti.lam_g, self._lam_g)

        self.stats["solves"] += 1
        try:
            sol = opti.solve()
            U_opt, X_opt = np.array(sol.value(self.U)).T, np.array(sol.value(self.X)).T
            self._lam_g = sol.value(opti.lam_g)
        except RuntimeError:
            # IPOPT hit max_iter / max_cpu_time: its last iterate is usually still a usable plan
            self.stats["failures"] += 1
            U_opt, X_opt = np.array(opti.debug.value(self.U)).T, np.array(opti.debug.value(self.X)).T
            self._lam_g = None
            if not np.all(np.isfinite(U_opt)):
                U_opt = np.tile([0.0, -1.0], (H, 1))
                X_opt = self.X_guess
        U_opt = np.clip(U_opt, -1.0, 1.0)
        self.U_guess = np.vstack([U_opt[1:], U_opt[-1:]])
        self.X_guess = np.vstack([X_opt[1:], X_opt[-1:]])
        self.v_plan = X_opt[1:, 3]
        self.u_prev = U_opt[0]
        return U_opt[0].copy()
