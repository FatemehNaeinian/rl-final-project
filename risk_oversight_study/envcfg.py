"""Shared primary-benchmark MetaDrive config (copied from the team's ppo/env.py contract)."""
import copy
EXPERT_SENSOR_CONFIG = {
    "lidar": {"num_lasers": 240, "distance": 50, "num_others": 4, "gaussian_noise": 0.0, "dropout_prob": 0.0},
    "side_detector": {"num_lasers": 0, "distance": 50, "gaussian_noise": 0.0, "dropout_prob": 0.0},
    "lane_line_detector": {"num_lasers": 0, "distance": 20, "gaussian_noise": 0.0, "dropout_prob": 0.0},
}
def project_env_config(start, n, density, horizon=1000):
    return {
        "map": 3, "map_config": {"lane_num": 3, "lane_width": 3.5},
        "random_lane_width": False, "random_lane_num": False, "random_agent_model": False,
        "traffic_density": float(density), "traffic_mode": "trigger", "random_traffic": False,
        "accident_prob": 0.0, "physics_world_step_size": 0.02, "decision_repeat": 5,
        "discrete_action": False, "manual_control": False, "horizon": int(horizon),
        "truncate_as_terminate": False, "crash_vehicle_done": True, "crash_object_done": True,
        "crash_human_done": True, "out_of_road_done": True, "on_continuous_line_done": True,
        "start_seed": start, "num_scenarios": n, "use_render": False, "store_map": False,
        "log_level": 50, "vehicle_config": copy.deepcopy(EXPERT_SENSOR_CONFIG),
    }
