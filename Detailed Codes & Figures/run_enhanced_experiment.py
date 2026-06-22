"""Convenience wrapper for the enhanced modular experiment pipeline."""
from pathlib import Path
import subprocess
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    subprocess.run(['bash', str(PACKAGE_ROOT / 'run_all.sh'), *sys.argv[1:]], check=True, cwd=str(PACKAGE_ROOT))
