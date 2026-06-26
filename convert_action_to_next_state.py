#!/usr/bin/env python3
"""Replace LeRobot action targets with next-step state targets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def _as_float32_array(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _next_state_actions(df: pd.DataFrame) -> pd.Series:
    if "observation.state" not in df.columns or "action" not in df.columns:
        raise KeyError("Expected columns 'observation.state' and 'action'")
    if "episode_index" not in df.columns:
        raise KeyError("Expected column 'episode_index'")

    out = pd.Series(index=df.index, dtype=object)
    for _, group in df.groupby("episode_index", sort=False):
        states = [_as_float32_array(v) for v in group["observation.state"].to_list()]
        if not states:
            continue
        shifted = states[1:] + [states[-1]]
        out.loc[group.index] = shifted
    return out


def _stats(values: np.ndarray) -> dict[str, list]:
    if values.ndim != 2:
        raise ValueError(f"Expected 2D values for stats, got shape {values.shape}")
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q10": np.quantile(values, 0.10, axis=0).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).tolist(),
        "q90": np.quantile(values, 0.90, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def _rewrite_parquet(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def convert_dataset(root: Path) -> None:
    data_files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet files found under {root / 'data'}")

    global_actions: list[np.ndarray] = []
    per_episode_stats: dict[int, dict[str, list]] = {}

    for i, path in enumerate(data_files, start=1):
        df = pd.read_parquet(path)
        df["action"] = _next_state_actions(df)
        _rewrite_parquet(path, df)

        for episode_index, group in df.groupby("episode_index", sort=False):
            actions = np.stack([_as_float32_array(v) for v in group["action"].to_list()])
            per_episode_stats[int(episode_index)] = _stats(actions)
            global_actions.append(actions)

        print(f"[{i}/{len(data_files)}] rewrote {path}")

    all_actions = np.concatenate(global_actions, axis=0)
    global_stats = _stats(all_actions)

    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats["action"] = global_stats
    tmp_stats = stats_path.with_suffix(".json.tmp")
    tmp_stats.write_text(json.dumps(stats, indent=2) + "\n")
    os.replace(tmp_stats, stats_path)

    episode_files = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    for path in episode_files:
        df = pd.read_parquet(path)
        if "episode_index" not in df.columns:
            raise KeyError(f"Expected episode_index in {path}")
        touched = False
        for idx, episode_index in df["episode_index"].items():
            episode_index = int(episode_index)
            if episode_index not in per_episode_stats:
                continue
            action_stats = per_episode_stats[episode_index]
            for key in STAT_KEYS:
                df.at[idx, f"stats/action/{key}"] = action_stats[key]
            touched = True
        if touched:
            _rewrite_parquet(path, df)
            print(f"updated metadata {path}")

    print(f"updated global action stats in {stats_path}")


def verify_dataset(root: Path) -> None:
    for path in sorted((root / "data").glob("chunk-*/*.parquet")):
        df = pd.read_parquet(path)
        for episode_index, group in df.groupby("episode_index", sort=False):
            states = [_as_float32_array(v) for v in group["observation.state"].to_list()]
            actions = [_as_float32_array(v) for v in group["action"].to_list()]
            expected = states[1:] + [states[-1]]
            for offset, (actual, target) in enumerate(zip(actions, expected, strict=True)):
                if not np.allclose(actual, target, atol=1e-6):
                    raise AssertionError(
                        f"Mismatch in {path}, episode {episode_index}, row offset {offset}: "
                        f"action={actual}, expected={target}"
                    )
    print("verification passed: action[t] == state[t+1], last action == last state")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/test/dataset/feed_old_people_process"),
        help="LeRobot dataset root to rewrite.",
    )
    args = parser.parse_args()

    convert_dataset(args.root)
    verify_dataset(args.root)


if __name__ == "__main__":
    main()
