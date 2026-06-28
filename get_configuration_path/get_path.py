from pathlib import Path

# Resolve paths from this file instead of the current working directory.
# This keeps PyCharm run configurations stable on Windows.
project_dir = Path(__file__).resolve().parents[1]
config_dir = project_dir / "configuration"
filename = str(config_dir / "new_config" / "lanemerge.sumocfg")
