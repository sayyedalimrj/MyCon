"""Compatibility entry point. Production code lives in pipeline/r8."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2] / "pipeline" / "r8"
    sys.path.insert(0, str(base))
    runpy.run_path(str(base / "test_monitor.py"), run_name="__main__")
