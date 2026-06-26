#!/usr/bin/env python3
"""Split each feeding episode into feed/return task_index phases from joint motion."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_ROOT = Path("/data/test/dataset/feed_old_people_process")
TASKS = ["喂食阶段", "回归阶段"]
FEED_INDEX = 0
RETURN_INDEX = 1


@dataclass(frozen=True)
class Boundary:
    frame: int
    time_s: float
    transition: str


@dataclass(frozen=True)
class EpisodeLabels:
    episode: int
    path: Path
    labels: np.ndarray
    boundaries: list[Boundary]
    segment_counts: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--episodes", default="all", help="'all', '0-4', or '0,2,5'.")
    parser.add_argument("--write", action="store_true", help="Modify parquet files and metadata.")
    parser.add_argument("--backup", action="store_true", help="Create a full dataset backup before --write.")
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=None,
        help="Optional CSV path for detected segment boundaries.",
    )
    return parser.parse_args()


def parse_episode_spec(spec: str, available: list[int]) -> list[int]:
    if spec.strip().lower() == "all":
        return available
    episodes: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            episodes.update(range(int(start), int(end) + 1))
        else:
            episodes.add(int(part))
    return sorted(episodes)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def contiguous_intervals(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    index = 0
    while index < len(mask):
        if not bool(mask[index]):
            index += 1
            continue
        end = index
        while end < len(mask) and bool(mask[end]):
            end += 1
        if end - index >= min_len:
            intervals.append((index, end - 1))
        index = end
    return intervals


def infer_fps(timestamps: np.ndarray, fallback: float) -> float:
    if len(timestamps) < 3:
        return fallback
    deltas = np.diff(timestamps)
    deltas = deltas[deltas > 0]
    if len(deltas) == 0:
        return fallback
    return float(round(1.0 / float(np.median(deltas))))


def detect_feed_to_return(timestamps: np.ndarray, states: np.ndarray, fps: float) -> list[int]:
    """Detect three mouth-pose dwell endings, followed by a retreat motion."""
    joint_2 = states[:, 1]
    joint_3 = states[:, 2]
    speed = np.r_[0.0, np.linalg.norm(np.diff(states[:, :6], axis=0), axis=1)]

    low_speed = moving_average(speed, max(1, int(round(0.30 * fps)))) < 0.0045
    mouth_pose = (joint_2 > 1.62) & (joint_3 < -0.72)
    dwell_intervals = contiguous_intervals(
        low_speed & mouth_pose,
        min_len=max(1, int(round(0.35 * fps))),
    )

    candidates: list[tuple[int, int]] = []
    for start, end in dwell_intervals:
        if timestamps[end] < 5.0 or timestamps[start] > timestamps[-1] - 0.5:
            continue
        post = min(len(timestamps) - 1, end + int(round(1.10 * fps)))
        joint_2_drop = joint_2[post] - joint_2[end]
        joint_3_rise = joint_3[post] - joint_3[end]
        if joint_2_drop < -0.05 and joint_3_rise > 0.03:
            candidates.append((start, end))

    merged: list[tuple[int, int]] = []
    for start, end in candidates:
        if merged and timestamps[start] - timestamps[merged[-1][1]] < 2.0:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    if len(merged) > 3:
        ranked = sorted(merged, key=lambda item: item[1] - item[0], reverse=True)
        chosen: list[tuple[int, int]] = []
        for item in ranked:
            if all(abs(timestamps[item[1]] - timestamps[other[1]]) > 5.0 for other in chosen):
                chosen.append(item)
            if len(chosen) == 3:
                break
        merged = sorted(chosen, key=lambda item: item[1])

    boundaries = [end for _, end in merged[:3]]
    if len(boundaries) != 3:
        raise ValueError(
            f"expected 3 feed->return boundaries, found {len(boundaries)}; "
            f"candidate_intervals={[(float(timestamps[s]), float(timestamps[e])) for s, e in merged]}"
        )
    return boundaries


def detect_return_to_feed(timestamps: np.ndarray, states: np.ndarray, f2r: list[int], fps: float) -> list[int]:
    """Detect two bowl-side turn points after the return has lifted into a new feed motion."""
    joint_2 = states[:, 1]
    smooth_joint_2 = moving_average(joint_2, max(1, int(round(0.25 * fps))))

    boundaries: list[int] = []
    for left, right in zip(f2r[:-1], f2r[1:]):
        start = left + int(round(1.20 * fps))
        end = right - int(round(1.60 * fps))
        if end <= start:
            start = left + 1
            end = right - 1
        if end <= start:
            raise ValueError(f"invalid return search interval between frames {left} and {right}")

        valley = start + int(np.argmin(smooth_joint_2[start : end + 1]))
        valley_value = float(smooth_joint_2[valley])
        chosen = valley
        for frame in range(valley, min(end, valley + int(round(2.50 * fps)))):
            future = min(len(timestamps) - 1, frame + int(round(0.40 * fps)))
            lifted_from_bowl = smooth_joint_2[frame] - valley_value >= 0.08
            still_moving_forward = smooth_joint_2[future] - smooth_joint_2[frame] >= 0.025
            if lifted_from_bowl and still_moving_forward:
                chosen = frame
                break
        boundaries.append(chosen)

    if len(boundaries) != 2:
        raise ValueError(f"expected 2 return->feed boundaries, found {len(boundaries)}")
    return boundaries


def build_labels(timestamps: np.ndarray, boundaries: list[Boundary]) -> tuple[np.ndarray, list[int]]:
    labels = np.full(len(timestamps), FEED_INDEX, dtype=np.int64)
    for boundary in sorted(boundaries, key=lambda item: item.frame):
        if boundary.transition == "feed_to_return":
            labels[boundary.frame :] = RETURN_INDEX
        elif boundary.transition == "return_to_feed":
            labels[boundary.frame :] = FEED_INDEX
        else:
            raise ValueError(f"unknown boundary transition: {boundary.transition}")

    starts = [0] + [boundary.frame for boundary in sorted(boundaries, key=lambda item: item.frame)] + [len(labels)]
    counts = [end - start for start, end in zip(starts[:-1], starts[1:])]
    if len(counts) != 6 or any(count <= 0 for count in counts):
        raise ValueError(f"expected 6 non-empty segments, got {counts}")
    return labels, counts


def find_episode_files(root: Path) -> dict[int, Path]:
    episode_files: dict[int, Path] = {}
    for path in sorted((root / "data").glob("chunk-*/*.parquet")):
        table = pq.read_table(path, columns=["episode_index"])
        episode = int(table.column("episode_index")[0].as_py())
        episode_files[episode] = path
    return episode_files


def detect_episode(path: Path, fallback_fps: float) -> EpisodeLabels:
    table = pq.read_table(path, columns=["timestamp", "episode_index", "observation.state"])
    timestamps = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
    episodes = table.column("episode_index").to_pylist()
    episode = int(episodes[0])
    if any(int(value) != episode for value in episodes):
        raise ValueError(f"{path} contains multiple episode_index values")
    states = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    fps = infer_fps(timestamps, fallback=fallback_fps)

    f2r_frames = detect_feed_to_return(timestamps, states, fps)
    r2f_frames = detect_return_to_feed(timestamps, states, f2r_frames, fps)

    boundaries = sorted(
        [Boundary(frame, float(timestamps[frame]), "feed_to_return") for frame in f2r_frames]
        + [Boundary(frame, float(timestamps[frame]), "return_to_feed") for frame in r2f_frames],
        key=lambda item: item.frame,
    )
    labels, counts = build_labels(timestamps, boundaries)
    return EpisodeLabels(episode=episode, path=path, labels=labels, boundaries=boundaries, segment_counts=counts)


def replace_task_index(path: Path, labels: np.ndarray) -> None:
    table = pq.read_table(path)
    if table.num_rows != len(labels):
        raise ValueError(f"{path}: label length {len(labels)} != parquet rows {table.num_rows}")
    task_col = pa.array(labels.tolist(), type=pa.int64())
    col_index = table.schema.get_field_index("task_index")
    if col_index < 0:
        raise KeyError(f"{path}: missing task_index column")
    table = table.set_column(col_index, "task_index", task_col)
    tmp = path.with_name(path.name + ".tmp_task_split")
    pq.write_table(table, tmp, compression="snappy")
    check = pq.read_table(tmp, columns=["task_index"])
    values = np.asarray(check.column("task_index").to_pylist(), dtype=np.int64)
    if not np.array_equal(values, labels):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{path}: written task_index does not match labels")
    os.replace(tmp, path)


def stat_for_vector(values: np.ndarray) -> dict[str, list[float | int]]:
    data = np.asarray(values, dtype=np.float64)
    return {
        "min": [int(np.min(data))],
        "max": [int(np.max(data))],
        "mean": [float(np.mean(data))],
        "std": [float(np.std(data))],
        "count": [int(len(data))],
        "q01": [float(np.quantile(data, 0.01))],
        "q10": [float(np.quantile(data, 0.10))],
        "q50": [float(np.quantile(data, 0.50))],
        "q90": [float(np.quantile(data, 0.90))],
        "q99": [float(np.quantile(data, 0.99))],
    }


def update_tasks(root: Path) -> None:
    tasks = pd.DataFrame({"task": TASKS, "task_index": [FEED_INDEX, RETURN_INDEX]}).set_index("task")
    tasks.to_parquet(root / "meta/tasks.parquet")


def update_info(root: Path) -> None:
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_tasks"] = len(TASKS)
    info.pop("subtasks", None)
    info.get("features", {}).pop("subtask", None)
    info.get("features", {}).pop("subtask_index", None)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def update_stats(root: Path, labels_by_episode: dict[int, np.ndarray]) -> None:
    all_labels = np.concatenate([labels_by_episode[episode] for episode in sorted(labels_by_episode)])
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    stats["task_index"] = stat_for_vector(all_labels)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")


def update_episode_metadata(root: Path, labels_by_episode: dict[int, np.ndarray]) -> None:
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        frame = pd.read_parquet(path)
        changed = False
        for row_index, row in frame.iterrows():
            episode = int(row["episode_index"])
            if episode not in labels_by_episode:
                continue
            labels = labels_by_episode[episode]
            frame.at[row_index, "tasks"] = TASKS
            for stat_name, value in stat_for_vector(labels).items():
                frame.at[row_index, f"stats/task_index/{stat_name}"] = value
            changed = True
        if changed:
            frame.to_parquet(path, index=False)


def make_backup(root: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = root.with_name(f"{root.name}.backup_before_feed_return_task_{stamp}")
    shutil.copytree(root, backup)
    return backup


def write_report(report_csv: Path, results: list[EpisodeLabels]) -> None:
    rows = []
    for result in sorted(results, key=lambda item: item.episode):
        starts = [0] + [boundary.frame for boundary in result.boundaries]
        ends = [boundary.frame - 1 for boundary in result.boundaries] + [len(result.labels) - 1]
        task_indices = [FEED_INDEX, RETURN_INDEX, FEED_INDEX, RETURN_INDEX, FEED_INDEX, RETURN_INDEX]
        for segment_index, (start, end, task_index) in enumerate(zip(starts, ends, task_indices)):
            rows.append(
                {
                    "episode_index": result.episode,
                    "segment_index": segment_index,
                    "task": TASKS[task_index],
                    "task_index": task_index,
                    "start_frame": start,
                    "end_frame": end,
                    "start_s": start / 30.0,
                    "end_s": end / 30.0,
                }
            )
    pd.DataFrame(rows).to_csv(report_csv, index=False)


def print_result(result: EpisodeLabels) -> None:
    boundary_text = ", ".join(
        f"{boundary.transition}@{boundary.time_s:.2f}s/f{boundary.frame}" for boundary in result.boundaries
    )
    feed_frames = int((result.labels == FEED_INDEX).sum())
    return_frames = int((result.labels == RETURN_INDEX).sum())
    print(
        f"episode={result.episode:03d} file={result.path.name} "
        f"boundaries=[{boundary_text}] segments={result.segment_counts} "
        f"feed={feed_frames} return={return_frames}"
    )


def main() -> int:
    args = parse_args()
    root = args.root
    if not root.exists():
        raise FileNotFoundError(root)
    if args.backup and not args.write:
        raise ValueError("--backup only makes sense with --write")

    info = json.loads((root / "meta/info.json").read_text())
    fallback_fps = float(info.get("fps", 30))

    episode_files = find_episode_files(root)
    episodes = parse_episode_spec(args.episodes, sorted(episode_files))
    missing = [episode for episode in episodes if episode not in episode_files]
    if missing:
        raise FileNotFoundError(f"missing episode data files: {missing}")

    results = [detect_episode(episode_files[episode], fallback_fps) for episode in episodes]
    for result in results:
        print_result(result)

    if args.report_csv is not None:
        write_report(args.report_csv, results)
        print(f"report written: {args.report_csv}")

    if not args.write:
        print("dry run only; add --write to update task_index and metadata")
        return 0

    if set(episodes) != set(episode_files):
        raise ValueError("--write requires all episodes so dataset-level task metadata stays consistent")

    if args.backup:
        backup = make_backup(root)
        print(f"backup created: {backup}")

    labels_by_episode = {result.episode: result.labels for result in results}
    for result in results:
        replace_task_index(result.path, result.labels)

    update_tasks(root)
    update_info(root)
    update_stats(root, labels_by_episode)
    update_episode_metadata(root, labels_by_episode)
    print(f"updated {len(results)} episodes, meta/tasks.parquet, meta/info.json, meta/stats.json, and episode stats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
