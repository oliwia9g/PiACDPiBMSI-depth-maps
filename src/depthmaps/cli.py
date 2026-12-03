"""Wspólne argumenty linii poleceń dla skryptów w katalogu ``scripts/``."""

from __future__ import annotations

import argparse
import logging

from .config import Config, load_config


def make_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="plik YAML (domyślnie configs/default.yaml)")
    p.add_argument("--sequences", nargs="*", default=None, help="podzbiór sekwencji")
    p.add_argument("--limit", type=int, default=None, help="maks. liczba klatek na sekwencję (do testów)")
    p.add_argument("--overwrite", action="store_true", help="licz ponownie nawet jeśli wynik istnieje")
    return p


def setup(args: argparse.Namespace) -> Config:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.sequences:
        cfg.raw["sequences"] = args.sequences
    return cfg
