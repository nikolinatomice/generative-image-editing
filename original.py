"""Makes the original diffusion repo importable. Import this before its modules.

Default location: a `diffusion` folder next to this repo.
Override with:  export DIFFUSION_REPO=/path/to/diffusion
"""
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("DIFFUSION_REPO") or
            Path(__file__).resolve().parent.parent / "diffusion").expanduser().resolve()

if not (REPO / "model.py").is_file():
    raise ImportError(f"Original diffusion repo not found at {REPO}. Set DIFFUSION_REPO.")

sys.path.insert(0, str(REPO))
