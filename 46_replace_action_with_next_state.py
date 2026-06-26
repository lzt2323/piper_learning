#!/usr/bin/env python3
"""Replace action with the next observation.state in a LeRobot parquet dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/test/dataset/feed_old_people_task_segments_csv1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def listify(value: object) -> list[object]:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def to_numeric_matrix(series: pd.Series) -> np.ndarray:
    values = []
    for item in series:
        if isinstance(item, np.ndarray):
            values.append(item.tolist())
        else:
            values.append(item)
    return np.asarray(values, dtype=np.float64)


def stat_for_array(array: np.ndarray) -> dict[str, list[object]]:
    data = array[:, None] if array.ndim == 1 else array
    return {
        "min": listify(np.min(data, axis=0)),
        "max": listify(np.max(data, axis=0)),
        "mean": listify(np.mean(data, axis=0)),
        "std": listify(np.std(data, axis=0)),
        "count": [int(data.shape[0])],
        "q01": listify(np.quantile(data, 0.01, axis=0)),
        "q10": listify(np.quantile(data, 0.10, axis=0)),
        "q50": listify(np.quantile(data, 0.50, axis=0)),
        "q90": listify(np.quantile(data, 0.90, axis=0)),
        "q99": listify(np.quantile(data, 0.99, axis=0)),
    }


def update_episode_numeric_stats(row: dict, episode_df: pd.DataFrame) -> dict:
    numeric_columns = {
        "observation.state": to_numeric_matrix(episode_df["observation.state"]),
        "action": to_numeric_matrix(episode_df["action"]),
        "timestamp": episode_df["timestamp"].to_numpy(dtype=np.float64),
        "frame_index": episode_df["frame_index"].to_numpy(dtype=np.float64),
        "episode_index": episode_df["episode_index"].to_numpy(dtype=np.float64),
        "index": episode_df["index"].to_numpy(dtype=np.float64),
        "task_index": episode_df["task_index"].to_numpy(dtype=np.float64),
    }
    for column, array in numeric_columns.items():
        for stat_name, value in stat_for_array(array).items():
            row[f"stats/{column}/{stat_name}"] = value
    return row


def update_global_stats(root: Path, all_episode_frames: list[pd.DataFrame]) -> None:
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    merged = pd.concat(all_episode_frames, ignore_index=True)
    numeric_columns = {
        "observation.state": to_numeric_matrix(merged["observation.state"]),
        "action": to_numeric_matrix(merged["action"]),
        "timestamp": merged["timestamp"].to_numpy(dtype=np.float64),
        "frame_index": merged["frame_index"].to_numpy(dtype=np.float64),
        "episode_index": merged["episode_index"].to_numpy(dtype=np.float64),
        "index": merged["index"].to_numpy(dtype=np.float64),
        "task_index": merged["task_index"].to_numpy(dtype=np.float64),
    }
    for column, array in numeric_columns.items():
        stats[column] = stat_for_array(array)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")


def make_backup(root: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = root.with_name(f"{root.name}.backup_before_next_state_action_{stamp}")
    shutil.copytree(root, backup)
    return backup


def main() -> int:
    args = parse_args()
    root = args.root
    if not root.exists():
        raise FileNotFoundError(root)
    if args.backup and not args.write:
        raise ValueError("--backup only makes sense with --write")

    episodes_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pd.read_parquet(episodes_path).sort_values("episode_index").reset_index(drop=True)

    if args.write and args.backup:
        backup = make_backup(root)
        print(f"backup created: {backup}")
    if not args.write:
        print("dry run only; add --write to modify the dataset")

    global_index = 0
    updated_rows = []
    updated_frames = []
    total_removed = 0

    for _, meta_row in episodes.iterrows():
        episode_index = int(meta_row["episode_index"])
        chunk_index = int(meta_row["data/chunk_index"])
        file_index = int(meta_row["data/file_index"])
        parquet_path = root / f"data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        episode_df = pd.read_parquet(parquet_path)
        if len(episode_df) < 2:
            raise ValueError(f"episode {episode_index} has fewer than 2 frames")

        next_states = episode_df["observation.state"].iloc[1:].reset_index(drop=True)
        updated = episode_df.iloc[:-1].copy().reset_index(drop=True)
        updated["action"] = next_states
        updated["frame_index"] = np.arange(len(updated), dtype=np.int64)
        updated["index"] = np.arange(global_index, global_index + len(updated), dtype=np.int64)
        updated["episode_index"] = episode_index

        old_length = len(episode_df)
        new_length = len(updated)
        total_removed += old_length - new_length
        print(
            f"episode={episode_index:03d} file={parquet_path.name} "
            f"frames {old_length}->{new_length} index {global_index}->{global_index + new_length}"
        )

        row = meta_row.to_dict()
        row["length"] = int(new_length)
        row["dataset_from_index"] = int(global_index)
        row["dataset_to_index"] = int(global_index + new_length)
        row = update_episode_numeric_stats(row, updated)
        updated_rows.append(row)
        updated_frames.append(updated)

        if args.write:
            updated.to_parquet(parquet_path, index=False)
        global_index += new_length

    print(f"total frames removed: {total_removed}")
    print(f"new total frames: {global_index}")

    if args.write:
        pd.DataFrame(updated_rows).to_parquet(episodes_path, index=False)
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_frames"] = int(global_index)
        info["total_episodes"] = int(len(updated_rows))
        info["splits"] = {"train": f"0:{len(updated_rows)}"}
        info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        update_global_stats(root, updated_frames)
        print("updated action columns, episode metadata, info.json, and stats.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
