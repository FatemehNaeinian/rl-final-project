"""Policy-independent common MetaDrive setup for PPO, MPC, MPPI and IDM."""
from copy import deepcopy
import json
from pathlib import Path
import hashlib
import numpy as np


DEFAULT_SPEC = Path(__file__).with_suffix('.json')


def load_spec(path=DEFAULT_SPEC):
    return json.loads(Path(path).read_text())


def make_env_config(seed=0, density=None, render=False, path=DEFAULT_SPEC):
    spec = load_spec(path)
    density = spec['default_density'] if density is None else density
    if not 0 <= density <= 1:
        raise ValueError('Traffic density must be between 0 and 1')
    config = deepcopy(spec['env_config'])
    # Use identical seed/config for every policy. A seed range is one shared
    # set of scenarios, not permission to independently sample each episode.
    config.update(start_seed=int(seed), num_scenarios=1, traffic_density=float(density),
                  use_render=bool(render))
    return config


def scenario_signature(env):
    """Sampled lane-geometry and initial-state fingerprints for team checks.

    Compute immediately after reset, before any controller action. This checks
    sampled map geometry/start/route/spawned traffic, not every physics setting.
    """
    lanes = []
    for start, edges in sorted(env.current_map.road_network.graph.items()):
        for end, road_lanes in sorted(edges.items()):
            for index, lane in enumerate(road_lanes):
                samples = [[*lane.position(float(s),0),lane.heading_theta_at(float(s)),lane.width_at(float(s))]
                           for s in np.linspace(0,lane.length,21)]
                lanes.append([start,end,index,round(float(lane.length),6),np.round(samples,6).tolist()])
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    traffic = []
    for other in env.engine.traffic_manager.vehicles:
        if other is not env.agent:
            traffic.append(np.round([*other.position,*other.velocity,other.heading_theta,other.LENGTH,other.WIDTH],6).tolist())
    traffic.sort()
    return dict(sampled_lane_geometry_sha256=digest(lanes),
                initial_traffic_sha256=digest(traffic), initial_spawned_vehicles=len(traffic),
                ego_state=np.round([*env.agent.position,env.agent.heading_theta,env.agent.speed],6).tolist(),
                route_checkpoints=list(env.agent.navigation.checkpoints))
