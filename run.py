"""Run from this directory: .\.venv\Scripts\python.exe run.py --controller mppi.

Stage 1 = --controller smoke (fixed throttle). Stage 2 = --controller mppi.
Traffic is optional. Current simulator state and map geometry are privileged
inputs; document this information access when comparing with PPO later.
"""
import argparse
import csv
import json
import logging
from pathlib import Path
from time import perf_counter
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from controller import MPPIConfig, MPPIController, rectangle_gap, wrap


def nearby_vehicles(env, radius=50, history=None, *, active_only=True):
    """Current privileged vehicle states only; no future trajectory access.

    The radius is not a simulated LiDAR/occlusion model. Include every
    vehicle in range rather than truncating to a fixed neighbor count.
    """
    ego = env.agent
    rows = []
    manager = env.engine.traffic_manager
    for other in (manager.traffic_vehicles if active_only else manager.vehicles):
        if other is ego or np.linalg.norm(other.position - ego.position) > radius:
            continue
        row = [*other.position, *other.velocity, other.heading_theta, other.LENGTH, other.WIDTH]
        if history is not None:
            previous = history.get(other.name)
            step = env.episode_step
            omega = 0.
            dt = env.config['decision_repeat']*env.config['physics_world_step_size']
            if previous is not None and step > previous[0] and other.speed > 0.5:
                omega = float(np.clip(wrap(other.heading_theta-previous[1])/((step-previous[0])*dt), -0.8, 0.8))
            history[other.name] = (step, other.heading_theta)
            row.append(omega)
        rows.append(row)
    return np.asarray(rows, dtype=float).reshape(-1, 8 if history is not None else 7)


def reference_for(vehicle):
    nav = vehicle.navigation
    # Follow the current route lane, retaining its lane index across block joins.
    lanes = nav.current_ref_lanes
    lane = min(lanes, key=lambda l: abs(l.local_coordinates(vehicle.position)[1]))
    lane_index = lane.index[-1]
    longitudinal, _ = lane.local_coordinates(vehicle.position)
    rows = []
    start = max(0, longitudinal - 3)
    end = min(lane.length, longitudinal + 45)
    def append_segment(segment, low, high):
        count = max(2, int(np.ceil(max(high - low, 0) / 0.5)) + 1)
        for s in np.linspace(low, high, count):
            x, y = segment.position(s, 0)
            # Centre must leave room for the vehicle half-width and a margin.
            allowance = max(0.05, segment.width_at(s) / 2 - vehicle.WIDTH / 2 - 0.15)
            rows.append((x, y, segment.heading_theta_at(s), allowance))
    append_segment(lane, start, end)
    if lane.length - longitudinal < 45 and nav.next_ref_lanes:
        next_lane = nav.next_ref_lanes[min(lane_index, len(nav.next_ref_lanes) - 1)]
        append_segment(next_lane, 0, min(next_lane.length, 45 - (lane.length - longitudinal)))
    return np.asarray(rows)


def junction_stop_line(vehicle, obstacles):
    """Yield before a junction sweep area, using current state + predictions only.

    This is an explicit map-based yield heuristic, not part of pure MPPI and not
    a traffic-light/right-of-way implementation. No seed-specific coordinates.
    """
    from metadrive.component.road_network import Road
    nav = vehicle.navigation
    if not nav.next_ref_lanes or not len(obstacles):
        return None
    current = nav.current_ref_lanes[0]
    lane = min(nav.current_ref_lanes, key=lambda l: abs(l.local_coordinates(vehicle.position)[1]))
    following = nav.next_ref_lanes[min(lane.index[-1], len(nav.next_ref_lanes)-1)]
    if Road(*current.index[:2]).block_ID() in ('O','X','T') or Road(*following.index[:2]).block_ID() not in ('O','X','T'):
        return None
    longitudinal, _ = lane.local_coordinates(vehicle.position)
    hold_s = lane.length-10
    if longitudinal > hold_s+0.3 or lane.length-longitudinal > 45:
        return None
    # Check a corridor from the hold point through the first junction segment.
    poses = []
    for s in np.arange(max(0,hold_s), lane.length+.1, 2):
        poses.append([*lane.position(s,0),lane.heading_theta_at(s),0])
    for s in np.arange(0,min(20,following.length),2):
        poses.append([*following.position(s,0),following.heading_theta_at(s),0])
    poses = np.asarray(poses)
    for tau in np.arange(0, 5.1, .5):
        predicted = obstacles[:,:7].copy()
        predicted[:,:2] += obstacles[:,2:4]*tau
        # Corridor occupancy is conservative; all local vehicles are included.
        if np.any(rectangle_gap(poses,predicted,vehicle.LENGTH,vehicle.WIDTH) < 1.0):
            return np.array([*lane.position(hold_s,0),lane.heading_theta_at(hold_s)])
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--controller', choices=['smoke', 'mppi'], default='mppi')
    p.add_argument('--render', action='store_true', help='Open an interactive 3D window')
    p.add_argument('--capture', type=Path, help='Save final 3D view; requires --render')
    p.add_argument('--map', default='S', help='Block sequence: S straight, C curve, X intersection, O roundabout (e.g. SC)')
    p.add_argument('--benchmark', type=Path, help='Load shared, policy-independent environment specification')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int)
    p.add_argument('--samples', type=int, default=128)
    p.add_argument('--target-speed', type=float, default=6, help='metres per second')
    p.add_argument('--speed-weight', type=float, default=3, help='Speed-tracking cost weight; stage-5 baseline used 1')
    p.add_argument('--no-clear-road-proposals', action='store_true', help='Stage-5 ablation: omit guided proposals when traffic is empty')
    p.add_argument('--output', type=Path, default=Path('results'))
    p.add_argument('--traffic-density', type=float)
    p.add_argument('--ignore-traffic', action='store_true', help='Ablation: disable MPPI traffic costs')
    p.add_argument('--soft-traffic-costs-only', action='store_true', help='Ablation: disable predicted-clearance rejection and brake fallback')
    p.add_argument('--diagnostics', action='store_true', help='Save pre-action obstacle states and action decisions')
    p.add_argument('--no-junction-yield', action='store_true', help='Ablation: disable early junction yielding')
    p.add_argument('--lead-speed', type=float, help='Controlled straight-road lead vehicle speed in m/s (0 = stopped)')
    p.add_argument('--lead-distance', type=float, default=25, help='Initial centre-to-centre gap in metres')
    args = p.parse_args()
    benchmark_spec = None
    if args.benchmark:
        from shared_benchmark import load_spec, make_env_config
        benchmark_spec = load_spec(args.benchmark)
        if args.steps is not None and args.steps != benchmark_spec['env_config']['horizon']:
            p.error('Use the shared benchmark horizon; edit the agreed specification to change it')
        if args.lead_speed is not None:
            p.error('Controlled lead tests are separate from the shared benchmark')
        args.steps = benchmark_spec['env_config']['horizon']
        args.map = benchmark_spec['layout']
        args.traffic_density = benchmark_spec['default_density'] if args.traffic_density is None else args.traffic_density
    else:
        args.steps = 1000 if args.steps is None else args.steps
        args.traffic_density = 0.0 if args.traffic_density is None else args.traffic_density
    if args.steps < 1 or args.target_speed <= 0 or args.speed_weight <= 0:
        p.error('steps, target-speed and speed-weight must be positive')
    if args.capture and not args.render:
        p.error('--capture requires --render')
    if not 0 <= args.traffic_density <= 1:
        p.error('traffic-density must be between 0 and 1')
    if args.lead_speed is not None and (args.map != 'S' or args.traffic_density or args.lead_speed < 0 or args.lead_distance < 10):
        p.error('lead test requires map S, zero random traffic, nonnegative speed, and distance >= 10')
    config = dict(map=args.map, traffic_density=args.traffic_density, accident_prob=0.0,
                  use_render=args.render, start_seed=args.seed, num_scenarios=1,
                  random_spawn_lane_index=False, horizon=args.steps,
                  vehicle_config=dict(enable_reverse=False), log_level=logging.WARNING)
    if args.benchmark:
        config = make_env_config(args.seed, args.traffic_density, args.render, args.benchmark)
        config['log_level'] = logging.WARNING
    env = MetaDriveEnv(config)
    records, times, gaps_seen = [], [], []
    max_neighbors = 0
    history, diagnostics = {}, []
    try:
        obs, info = env.reset(seed=args.seed)
        initial_scenario = None
        if args.benchmark:
            from shared_benchmark import scenario_signature
            initial_scenario = scenario_signature(env)
        v = env.agent
        lead = None
        if args.lead_speed is not None:
            from metadrive.component.vehicle.vehicle_type import DefaultVehicle
            lane = v.lane
            s, _ = lane.local_coordinates(v.position)
            spawn_s = s + args.lead_distance
            if spawn_s >= lane.length and v.navigation.next_ref_lanes:
                spawn_s -= lane.length
                lane = v.navigation.next_ref_lanes[min(lane.index[-1], len(v.navigation.next_ref_lanes)-1)]
            if spawn_s >= lane.length - 5:
                raise ValueError('Lead spawn is beyond next road segment; reduce --lead-distance')
            lead = env.engine.spawn_object(DefaultVehicle, vehicle_config=dict(
                spawn_lane_index=lane.index, spawn_longitude=spawn_s,
                enable_reverse=False))
            lead.set_velocity(lead.heading, args.lead_speed)
            from metadrive.policy.idm_policy import IDMPolicy
            lead_policy = IDMPolicy(lead, args.seed)
        dt = env.config['decision_repeat'] * env.config['physics_world_step_size']
        ctrl = MPPIController(MPPIConfig(samples=args.samples, seed=args.seed, dt=dt,
                              target_speed=args.target_speed,
                              speed_weight=args.speed_weight, guide_empty_traffic=not args.no_clear_road_proposals,
                              wheelbase=v.FRONT_WHEELBASE + v.REAR_WHEELBASE,
                              max_steering=np.deg2rad(v.max_steering),
                              ego_length=v.LENGTH, ego_width=v.WIDTH,
                              clearance_checks=not args.soft_traffic_costs_only,
                              acceleration=4 * v.config['max_engine_force'] / v.MASS))
        print(f'Running {args.controller}: map={args.map}, traffic={args.traffic_density}, lead={args.lead_speed}, dt={dt:.3f}s', flush=True)
        terminated = truncated = False
        for step in range(args.steps):
            tic = perf_counter()
            obstacles = nearby_vehicles(env, history=history)
            max_neighbors = max(max_neighbors, len(obstacles))
            if args.controller == 'smoke':
                action = np.array([0.0, 0.15])
            else:
                state = np.array([*v.position, v.heading_theta, v.speed])
                stop_line = None if args.ignore_traffic or args.no_junction_yield else junction_stop_line(v,obstacles)
                action = ctrl.act(state, reference_for(v), None if args.ignore_traffic else obstacles, stop_line)
            elapsed = perf_counter() - tic
            if args.diagnostics:
                diagnostics.append(dict(step=step, state=[*map(float,v.position),float(v.heading_theta),float(v.speed)],
                                        obstacles=obstacles.tolist(), action=action.tolist(),
                                        feasible_rollouts=ctrl.last_feasible_rollouts,
                                        brake_fallbacks=ctrl.brake_fallbacks))
            times.append(elapsed)
            if lead is not None:
                if args.lead_speed == 0:
                    lead_action = [0., -1.]
                else:
                    lead_action = [lead_policy.steering_control(lead.lane),
                                   float(np.clip(0.8*(args.lead_speed-lead.speed), -1, 1))]
                lead.before_step(lead_action)
            obs, reward, terminated, truncated, info = env.step(action)
            if lead is not None:
                lead.after_step()
            measured = nearby_vehicles(env)
            state_after = np.array([[*v.position, v.heading_theta, v.speed]])
            clearance = float(rectangle_gap(state_after, measured, v.LENGTH, v.WIDTH).min()) if len(measured) else None
            if clearance is not None:
                gaps_seen.append(clearance)
            records.append(dict(step=step + 1, time_s=(step + 1) * dt,
                                x=float(v.position[0]), y=float(v.position[1]),
                                yaw=float(v.heading_theta), speed_m_s=float(v.speed),
                                steering=float(action[0]), throttle_brake=float(action[1]),
                                controller_ms=1000 * elapsed, nearby_vehicles=len(measured),
                                rectangle_gap_m=clearance,
                                route_completion=float(info.get('route_completion', 0))))
            if (step + 1) % 100 == 0:
                print(f'Step {step + 1}: speed={v.speed:.2f} m/s, completion={info.get("route_completion", 0):.2f}', flush=True)
            if terminated or truncated:
                break
        summary = dict(controller=args.controller, map=args.map, seed=args.seed,
                       benchmark_spec=benchmark_spec,
                       initial_scenario=initial_scenario,
                       traffic_density=args.traffic_density, lead_speed_m_s=args.lead_speed,
                       lead_distance_m=args.lead_distance if lead is not None else None,
                       traffic_costs_enabled=not args.ignore_traffic,
                       brake_fallbacks=ctrl.brake_fallbacks,
                       weighted_plan_replacements=ctrl.plan_replacements,
                       early_junction_yield=not args.no_junction_yield,
                       max_nearby_vehicles=max_neighbors,
                       min_rectangle_gap_m=min(gaps_seen) if gaps_seen else None,
                       steps=len(records), simulation_time_s=len(records)*dt,
                       path_length_m=float(np.sum(np.linalg.norm(np.diff(np.array([[r['x'], r['y']] for r in records]), axis=0), axis=1))),
                       stopped_steps=sum(r['speed_m_s'] < 0.2 for r in records),
                       close_vehicle_steps=sum(r['rectangle_gap_m'] is not None and r['rectangle_gap_m'] < 10 for r in records),
                       controller_over_budget_steps=sum(t > dt for t in times),
                       arrive_dest=bool(info.get('arrive_dest', False)),
                       crash_vehicle=bool(info.get('crash_vehicle', False)),
                       crash=bool(info.get('crash', False)),
                       out_of_road=bool(info.get('out_of_road', False)),
                       route_completion=float(info.get('route_completion', 0)),
                       terminated=bool(terminated), truncated=bool(truncated),
                       controller_mean_ms=float(np.mean(times)*1000),
                       controller_p95_ms=float(np.percentile(times,95)*1000),
                       environment_config=config,
                       controller_config=vars(ctrl.cfg),
                       information='Privileged current ego/route/nearby vehicles; observed turn-rate prediction with uncertainty; heuristic clearance checks, braking fallback and optional early junction yielding; no safety guarantee')
        args.output.mkdir(parents=True, exist_ok=True)
        stem = f'{args.controller}_{args.map}_seed{args.seed}'
        if args.traffic_density or lead is not None:
            stem += f'_traffic{args.traffic_density:g}'
            if lead is not None:
                stem += f'_lead{args.lead_speed:g}'
            if args.ignore_traffic:
                stem += '_unaware'
        with (args.output / f'{stem}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        (args.output / f'{stem}.json').write_text(json.dumps(summary, indent=2))
        if args.diagnostics:
            (args.output / f'{stem}.diagnostics').write_text(json.dumps(diagnostics))
        if args.capture:
            from panda3d.core import Filename
            args.capture.parent.mkdir(parents=True, exist_ok=True)
            env.capture(Filename.from_os_specific(str(args.capture.resolve())))
            if not args.capture.exists():
                raise RuntimeError(f'Screenshot was not saved: {args.capture}')
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
