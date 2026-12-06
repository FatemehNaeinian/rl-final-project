"""Public adapter for the evaluated 8 m/s MPPI controller."""
import json
from pathlib import Path

from project9_policy import Candidate, TeamMPPI


FREEZE = json.loads((Path(__file__).resolve().parent / "results" / "val" / "end" / "frozen.json").read_text())
POLICY = Candidate(**FREEZE["selected"])


def make_controller(env):
    """Create a fresh controller after resetting the shared MetaDrive environment."""
    return TeamMPPI(env, POLICY)
