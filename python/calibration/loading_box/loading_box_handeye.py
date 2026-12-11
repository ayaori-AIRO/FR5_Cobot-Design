"""Eye-to-hand calibration for the stationary D435i, serial 263622079687."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eye_in_hand"))
from wrist_handeye import main


if __name__ == "__main__":
    main(fixed_camera=True, result_dir=HERE / "result")
