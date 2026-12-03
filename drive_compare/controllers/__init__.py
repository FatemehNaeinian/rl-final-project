from __future__ import annotations

from .base import Controller
from .baselines import ExpertController, IDMController, TrackerController
from .mpc import MPCController
from .predictive import CostWeights


# name -> controller class. To evaluate another method (e.g. PPO or MPPI) on the same harness, subclass
# Controller, add it here, and pass its name to `drive_compare.evaluate --controller` / `run_parallel.py`.
REGISTRY = {
    "idm": IDMController,
    "expert": ExpertController,
    "tracker": TrackerController,
    "mpc": MPCController,
}


def make_controller(name: str, **kwargs) -> Controller:
    """Factory used by drive_compare.evaluate."""
    return REGISTRY[name](**kwargs)


__all__ = ["Controller", "CostWeights", "REGISTRY", "make_controller"]
