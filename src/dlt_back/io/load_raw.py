from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def resolve_source_file(root_dir: Path, source_file: str | None, pattern: str) -> Path:
    if source_file:
        path = Path(source_file)
        if not path.is_absolute():
            path = root_dir / path
        if not path.exists():
            raise FileNotFoundError(f"source file not found: {path}")
        return path

    matches = sorted(
        root_dir.glob(pattern),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"no source files matched: {pattern}")
    return matches[0]


def load_clean_rows(source_file: Path) -> list[dict[str, Any]]:
    rows = json.loads(source_file.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("clean source file must contain a list")
    return rows
