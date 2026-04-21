from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class AppConfig:
    def __init__(self, root_dir: Path | None = None):
        self.root_dir = Path(root_dir or Path(__file__).resolve().parents[2])
        self.config_dir = self.root_dir / "config"
        self.primary_config_path = self.config_dir / "app.yaml"
        self._config: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.config_dir.exists():
            return
        for path in sorted(self.config_dir.glob("*.yaml")):
            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            self._config = self._deep_merge(self._config, data)

    def get(self, key: str, default: Any = None) -> Any:
        value: Any = self._config
        for part in key.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default
        return value

    def set(self, key: str, value: Any) -> None:
        node = self._config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self._config)

    def save(self, path: Path | None = None) -> Path:
        target = Path(path or self.primary_config_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                self._config,
                handle,
                allow_unicode=True,
                sort_keys=False,
            )
        return target

    def _deep_merge(self, base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = self._deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged


class PathManager:
    def __init__(self, config: AppConfig):
        self.config = config
        self.root_dir = config.root_dir
        self.data_dir = self.root_dir / self.config.get("paths.data_dir", "data")
        self.db_path = self.root_dir / self.config.get("paths.db_path", "data/lottery.db")
        self.raw_dir = self.root_dir / self.config.get("paths.raw_dir", "data/raw")
        self.processed_dir = self.root_dir / self.config.get("paths.processed_dir", "data/processed")
        self.reports_dir = self.root_dir / self.config.get("paths.reports_dir", "data/reports")
        self.models_dir = self.root_dir / self.config.get("paths.models_dir", "data/models")
        self.logs_dir = self.root_dir / self.config.get("paths.logs_dir", "data/logs")
        self.backups_dir = self.root_dir / self.config.get("paths.backups_dir", "data/backups")

    def ensure_dirs(self) -> None:
        for path in [
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.reports_dir,
            self.models_dir,
            self.logs_dir,
            self.backups_dir,
            self.reports_dir / "predictions",
            self.reports_dir / "training",
            self.reports_dir / "backtests",
            self.reports_dir / "system",
        ]:
            path.mkdir(parents=True, exist_ok=True)
