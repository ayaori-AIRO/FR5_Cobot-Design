"""Calibrate the stationary D435i behind the object worktable."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eye_in_hand"))
from wrist_handeye import main


if __name__ == "__main__":
    main(fixed_camera=True, camera="worktable", result_dir=HERE / "result")
