#!/usr/bin/env python3
import argparse
import shutil
from datetime import datetime
from pathlib import Path

from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def copy_preview_videos_except_deleted(backup_root: Path, new_root: Path, deleted_episode: int) -> None:
    src_dir = backup_root / "preview_videos"
    if not src_dir.is_dir():
        return
    dst_dir = new_root / "preview_videos"
    dst_dir.mkdir(parents=True, exist_ok=True)
    deleted_prefix = f"episode_{deleted_episode:06d}_"
    for src in src_dir.iterdir():
        if src.name.startswith(deleted_prefix):
            continue
        if src.is_file():
            shutil.copy2(src, dst_dir / src.name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Delete one episode from a local LeRobot dataset.")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument(
        "--replace-root",
        action="store_true",
        help="Replace ROOT in-place after creating a timestamped backup next to it.",
    )
    parser.add_argument(
        "--allow-middle-delete",
        action="store_true",
        help="Allow deleting an episode that is not the last one. This renumbers later episodes.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(root)

    dataset = LeRobotDataset(args.repo_id, root=root)
    total = dataset.meta.total_episodes
    print(f"Dataset: {root}")
    print(f"Total episodes before delete: {total}")

    if args.episode_index < 0 or args.episode_index >= total:
        raise ValueError(f"--episode-index must be in [0, {total - 1}], got {args.episode_index}")

    if args.episode_index != total - 1 and not args.allow_middle_delete:
        raise RuntimeError(
            f"Episode {args.episode_index} is not the last episode ({total - 1}). "
            "Deleting a middle episode renumbers all later episodes. "
            "Pass --allow-middle-delete only if you understand that."
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = root.with_name(f"{root.name}.delete_ep_{args.episode_index:06d}.{stamp}.tmp")
    if output_root.exists():
        raise FileExistsError(output_root)

    print(f"Writing edited dataset to: {output_root}")
    delete_episodes(dataset, [args.episode_index], output_dir=output_root, repo_id=args.repo_id)

    edited = LeRobotDataset(args.repo_id, root=output_root)
    print(f"Total episodes after delete: {edited.meta.total_episodes}")

    if args.replace_root:
        backup_root = root.with_name(f"{root.name}.backup_before_delete_ep_{args.episode_index:06d}.{stamp}")
        print(f"Moving original dataset to backup: {backup_root}")
        shutil.move(str(root), str(backup_root))
        print(f"Moving edited dataset into original root: {root}")
        shutil.move(str(output_root), str(root))
        copy_preview_videos_except_deleted(backup_root, root, args.episode_index)
        print(f"Replaced root. Backup kept at: {backup_root}")
        print(f"Next episode index is now {edited.meta.total_episodes}")
    else:
        print("Original dataset was not modified. Re-run with --replace-root to replace it after backup.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
