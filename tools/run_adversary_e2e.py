"""Run the registered adversaries through the real offline CLI and sandbox."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ["LASSI_SANDBOX_NO_MTAB"] = "1"

if __name__ == "__main__":
    from lassi.cli import main

    raise SystemExit(main(sys.argv[1:]))
