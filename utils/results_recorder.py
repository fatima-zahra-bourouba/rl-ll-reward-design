"""
Persist training configuration, aggregate metrics, and append a CSV ledger.

Changes vs original:
- Added "reward_type" string column ("vanilla", "manual_phased", "eureka", "deepmimic")
- Kept "manual_phased_reward" boolean column for backwards compatibility with
  existing CSV files and analysis scripts.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def framework_root() -> Path:
    """llm_rl_framework/ directory (parent of utils/)."""
    return Path(__file__).resolve().parent.parent


def new_run_dir(algo: str, seed: int) -> Path:
    """results/runs/<timestamp>_<algo>_seed<seed>/"""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_algo = algo.lower().replace(" ", "_")
    run = framework_root() / "results" / "runs" / f"{ts}_{safe_algo}_seed{seed}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(dict(payload), f, indent=2, sort_keys=True, default=str)


# Fixed column order so repeated appends stay readable in spreadsheets / pandas.
# "reward_type" added after "n_envs"; "manual_phased_reward" kept for compat.
TRAINING_SUMMARY_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "run_dir",
    "algorithm",
    "total_timesteps",
    "seed",
    "n_envs",
    "reward_type",           # NEW: "vanilla" | "manual_phased" | "eureka" | "deepmimic"
    "manual_phased_reward",  # LEGACY: boolean kept for old CSV readers
    "learning_rate",
    "eval_mean_return",
    "eval_std_return",
    "eval_success_rate",
    "eval_n_episodes",
    "notes",
)


def append_training_summary_row(row: Mapping[str, Any]) -> Path:
    """
    Append one row to results/training_summary.csv (creates header if needed).

    Only TRAINING_SUMMARY_COLUMNS are written; extra keys in row are ignored.
    """
    results_dir = framework_root() / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "training_summary.csv"

    write_header = not csv_path.is_file()
    out_row = {k: row.get(k, "") for k in TRAINING_SUMMARY_COLUMNS}

    # Auto-derive reward_type from manual_phased_reward if not explicitly set
    if not out_row.get("reward_type"):
        if out_row.get("manual_phased_reward") is True or out_row.get("manual_phased_reward") == "True":
            out_row["reward_type"] = "manual_phased"
        else:
            out_row["reward_type"] = "vanilla"

    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TRAINING_SUMMARY_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(out_row)

    return csv_path