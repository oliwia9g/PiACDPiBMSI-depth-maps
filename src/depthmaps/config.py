"""Wczytywanie konfiguracji YAML i rozwiązywanie ścieżek względem katalogu repozytorium."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def path(self, key: str) -> Path:
        """Ścieżka z sekcji ``paths`` jako ścieżka absolutna."""
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def output(self) -> Path:
        return self.path("output")

    @property
    def results(self) -> Path:
        return self.path("results")

    @property
    def sequences(self) -> list[str]:
        return list(self.raw["sequences"])


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, root=REPO_ROOT)
