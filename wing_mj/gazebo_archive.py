"""Read-only archived Gazebo runtime; all scenario writes use independent run directories."""
from pathlib import Path

ARCHIVE = Path.home() / "wing_tournament"
