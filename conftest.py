"""Repository-wide pytest bootstrap for this source-tree monorepo."""
from pathlib import Path
import sys

# The `pytest` console script does not guarantee that the current working
# directory is on sys.path. Add this checkout explicitly so imports such as
# `SAC_workspace.src...` work identically under `pytest` and `python -m pytest`.
_REPOSITORY_ROOT = str(Path(__file__).resolve().parent)
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)
