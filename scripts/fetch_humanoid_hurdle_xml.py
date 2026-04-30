#!/usr/bin/env python3
"""
Fetch Gymnasium's default Humanoid-v4 MuJoCo model (humanoid.xml) and write
``envs/assets/humanoid_hurdle.xml`` with a static box hurdle injected at X=3.

This script only copies and edits XML on disk; it does not require the
``mujoco`` Python package. Run from any working directory:

    python scripts/fetch_humanoid_hurdle_xml.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _framework_root() -> Path:
    """``llm_rl_framework/`` directory (parent of ``scripts/``)."""
    return Path(__file__).resolve().parent.parent


def _gymnasium_humanoid_xml_path() -> Path:
    """
    Resolve ``humanoid.xml`` shipped with Gymnasium (Humanoid-v4).

    We only ``import gymnasium`` (not ``gymnasium.envs.mujoco.*``) so this
    script runs even when the ``mujoco`` wheel is not installed yet.
    """
    try:
        import gymnasium  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "gymnasium is required to locate the default humanoid.xml. "
            "Install with: pip install gymnasium"
        ) from exc

    src = (
        Path(gymnasium.__file__).resolve().parent
        / "envs"
        / "mujoco"
        / "assets"
        / "humanoid.xml"
    )
    if not src.is_file():
        raise SystemExit(f"Expected Gymnasium asset missing: {src}")
    return src


# Injected after the named floor geom so the hurdle participates in the same
# MuJoCo worldbody and collides with the humanoid under default contype rules.
HURDLE_GEOM_SNIPPET = """
        <!-- Box hurdle: center at x=3 on the track; size = half-lengths (hx, hy, hz) -->
        <geom name="hurdle" type="box" pos="3 0 0.45" size="0.15 2.5 0.45" condim="3" friction="1 .1 .1" rgba="0.15 0.25 0.85 1"/>
"""


def inject_hurdle(xml_text: str) -> str:
    """
    Insert the hurdle ``<geom>`` immediately after the floor plane definition.

    We key off the unique ``name="floor"`` attribute to avoid brittle line
    matching on unrelated geoms.
    """
    floor_pattern = re.compile(
        r'(<geom[^>]*name="floor"[^>]*/>)',
        re.DOTALL,
    )
    match = floor_pattern.search(xml_text)
    if not match:
        raise ValueError('Could not find <geom ... name="floor" .../> in humanoid.xml')

    insert_at = match.end()
    return xml_text[:insert_at] + HURDLE_GEOM_SNIPPET + xml_text[insert_at:]


def main() -> int:
    root = _framework_root()
    out_dir = root / "envs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "humanoid_hurdle.xml"

    src_path = _gymnasium_humanoid_xml_path()
    raw = src_path.read_text(encoding="utf-8")
    modified = inject_hurdle(raw)
    out_path.write_text(modified, encoding="utf-8")

    print(f"Read:  {src_path}")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
