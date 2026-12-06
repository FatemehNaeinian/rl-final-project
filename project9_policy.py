"""Compatibility entry point for team harnesses importing the frozen MPPI adapter."""
from pathlib import Path
import sys

# The fingerprinted modules retain their original sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parent / "drive_compare"))
from drive_compare import project9_policy as implementation

sys.modules[__name__] = implementation
