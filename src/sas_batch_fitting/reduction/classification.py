"""
Sample classification heuristics based on dataset naming conventions.
"""

from __future__ import annotations

from pathlib import Path


def get_sample_type(filename: Path) -> str:
    """Classify sample condition based on filename tokens."""
    name = filename.name.upper()
    if "FCREMOUNT" in name or "FC REMOUNT" in name:
        return "FCremount"
    elif "FC" in name:
        return "FC"
    elif "WQ" in name:
        return "WQ"
    return "Sample"
