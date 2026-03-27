from __future__ import annotations

import sys
from pathlib import Path


def ensure_overlay() -> None:
    root = Path(__file__).resolve().parents[1]
    for overlay in (root / ".pydeps", root / ".fastdeps"):
        if overlay.exists():
            overlay_str = str(overlay)
            if overlay_str not in sys.path:
                sys.path.insert(0, overlay_str)
