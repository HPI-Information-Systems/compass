"""Download of Raha benchmark datasets (github.com/BigDaMa/raha)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

RAHA_RAW_BASE = "https://raw.githubusercontent.com/BigDaMa/raha/master/datasets"

# folder names in the raha repo
RAHA_DATASETS = ("beers", "flights", "hospital", "movies_1", "rayyan", "tax", "toy")


def download_dataset(name: str, dest_dir: Path) -> Path:
    if name not in RAHA_DATASETS:
        raise ValueError(f"Unknown raha dataset '{name}'. Known: {RAHA_DATASETS}")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / "clean.csv"
    with urllib.request.urlopen(f"{RAHA_RAW_BASE}/{name}/clean.csv") as response:
        dest_path.write_bytes(response.read())
    return dest_path
