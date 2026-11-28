"""pytest: put the shared code and every analysis folder on sys.path, as the scripts do."""
import sys
from pathlib import Path

_ROB = Path(__file__).resolve().parent
for _d in [_ROB / "common", *sorted(p for p in _ROB.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))]:
    for _p in (_d, _d / "tests"):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.append(str(_p))
