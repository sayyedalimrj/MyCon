"""Entry point for python -m pipeline.r8."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name("pipeline_r8.py")),*sys.argv[1:]]))
