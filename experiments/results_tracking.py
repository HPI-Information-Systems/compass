"""Pollution ids and the results log.

- `data/polluted/<pollution_id>/`: cached polluted table and ground truth; the id hashes
  the full pollution config, so the same config always reuses the same folder.
- `experiments/results.csv`: one self-contained row per run, appended.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from filelock import FileLock

RESULTS_PATH = Path("experiments/results.csv")
POLLUTED_ROOT = Path("data/polluted")


def pollution_id(dataset: str, seed: int, pollution_config) -> str:
    """`<dataset>_seed<seed>_rate<rate>_<hash8>`, hash over the full pollution config."""

    poll = _to_plain(pollution_config)
    rate = poll.get("rate")
    digest = hashlib.sha1(
        json.dumps({"dataset": dataset, "seed": seed, "pollution": poll}, sort_keys=True).encode()
    ).hexdigest()[:8]
    return f"{dataset}_seed{seed}_rate{rate}_{digest}"


def make_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"run_{ts}_{uuid.uuid4().hex[:6]}"


def polluted_dir(pid: str) -> Path:
    return POLLUTED_ROOT / pid


def find_polluted(pid: str) -> Path | None:
    d = polluted_dir(pid)
    if (d / "polluted.csv").exists() and (d / "pollution_log.csv").exists():
        return d
    return None


def log_run(
    *,
    run_id: str | None = None,
    pid: str,
    dataset: str,
    seed: int,
    pollution_config,
    detector: str,
    detector_params: dict,
    metrics: dict,
    predictions_path: str,
    notes: str = "",
) -> str:
    """Append one row to results.csv and return its run_id."""

    run_id = run_id or make_run_id()
    poll = _to_plain(pollution_config)
    row = {
        "run_id": run_id,
        "pollution_id": pid,
        "dataset": dataset,
        "seed": seed,
        "rate": poll.get("rate"),
        "mechanisms": _as_cell(poll.get("mechanisms")),
        "shift_width": poll.get("shift_width"),
        "shift_offset": poll.get("shift_offset"),
        "detector": detector,
        **detector_params,
        **metrics,
        "predictions_path": predictions_path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    lock = FileLock(str(RESULTS_PATH) + ".lock")
    with lock:
        if RESULTS_PATH.exists():
            existing = pd.read_csv(RESULTS_PATH)
            combined = pd.concat([existing, new_row], ignore_index=True)
            combined.to_csv(RESULTS_PATH, index=False)
        else:
            new_row.to_csv(RESULTS_PATH, index=False)
    return run_id


def _to_plain(config) -> dict:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return config
    raise TypeError(f"Cannot serialize pollution config of type {type(config)!r}.")


def _as_cell(value):
    if isinstance(value, (list, tuple)):
        return ",".join(map(str, value))
    return value
