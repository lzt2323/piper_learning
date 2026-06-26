#!/usr/bin/env python3
"""Train pi0.5 in openpi/JAX with VLM LoRA and full action expert tuning."""

from __future__ import annotations

import argparse
import dataclasses
from io import BytesIO
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import numpy as np
import pandas as pd
from PIL import Image
import torch
import tqdm


ROOT = Path("/data/test")
OPENPI_DIR = ROOT / "openpi"
OPENPI_SRC = OPENPI_DIR / "src"
os.environ.setdefault("OPENPI_DATA_HOME", str(ROOT / "openpi_cache"))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / ".hf_cache" / "datasets"))
if str(OPENPI_SRC) not in sys.path:
    sys.path.insert(0, str(OPENPI_SRC))

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset_module  # noqa: E402
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402

import openpi.models.model as _model  # noqa: E402
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.shared.normalize as normalize  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402


TRAINABLE_REGEX = (
    r"(.*lora.*|"
    r"PaliGemma/llm/.*_1(/.*)?|"
    r"action_in_proj/.*|"
    r"action_out_proj/.*|"
    r"time_mlp_in/.*|"
    r"time_mlp_out/.*)"
)


@dataclasses.dataclass(frozen=True)
class EnsureOpenPIImageKeys(_transforms.DataTransformFn):
    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        images = data["image"]
        if "base_0_rgb" not in images or "left_wrist_0_rgb" not in images:
            raise KeyError(f"Expected base_0_rgb and left_wrist_0_rgb images, got {list(images)}")
        if "right_wrist_0_rgb" not in images:
            images["right_wrist_0_rgb"] = images["left_wrist_0_rgb"]
        data["image_mask"] = {
            "base_0_rgb": np.asarray(True, dtype=np.bool_),
            "left_wrist_0_rgb": np.asarray(True, dtype=np.bool_),
            "right_wrist_0_rgb": np.asarray(False, dtype=np.bool_),
        }
        return data


@dataclasses.dataclass(frozen=True)
class PiperRuntimeDataConfig(_config.DataConfig):
    dataset_root: str | None = None


def hf_transform_to_torch_with_v3_images(items_dict: dict[str, list[Any]]) -> dict[str, list[Any]]:
    for key in items_dict:
        first_item = items_dict[key][0]
        if isinstance(first_item, dict) and "bytes" in first_item:
            items_dict[key] = [
                np.asarray(Image.open(BytesIO(item["bytes"])).convert("RGB"))
                for item in items_dict[key]
            ]
        elif isinstance(first_item, Image.Image):
            items_dict[key] = [np.asarray(item.convert("RGB")) for item in items_dict[key]]
        elif first_item is None:
            pass
        else:
            items_dict[key] = [
                x if isinstance(x, str) else torch.tensor(x)
                for x in items_dict[key]
            ]
    return items_dict


@dataclasses.dataclass(frozen=True)
class LeRobotPiperDataConfig(_config.DataConfigFactory):
    repo_id: str = "lzt/feed-demo"
    dataset_root: str = "/data/test/outputs/openpi_lerobot_compat/feed_old_people_task_segments_csv1"
    default_prompt: str = "Feed this elderly person"
    use_relative_actions: bool = True
    camera1_key: str = "observation.images.camera1"
    camera2_key: str = "observation.images.camera2"
    state_key: str = "observation.state"
    action_key: str = "action"

    def create(self, assets_dirs: Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        base = self.create_base_config(assets_dirs, model_config)
        data_transforms: list[_transforms.DataTransformFn] = [EnsureOpenPIImageKeys()]
        output_transforms: list[_transforms.DataTransformFn] = []
        if self.use_relative_actions:
            relative_mask = _transforms.make_bool_mask(6, -1)
            data_transforms.append(_transforms.DeltaActions(relative_mask))
            output_transforms.append(_transforms.AbsoluteActions(relative_mask))

        return PiperRuntimeDataConfig(
            repo_id=base.repo_id,
            asset_id=base.asset_id,
            norm_stats=base.norm_stats,
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "image": {
                                "base_0_rgb": self.camera1_key,
                                "left_wrist_0_rgb": self.camera2_key,
                            },
                            "state": self.state_key,
                            "actions": self.action_key,
                        }
                    )
                ]
            ),
            data_transforms=_transforms.Group(inputs=tuple(data_transforms), outputs=tuple(output_transforms)),
            model_transforms=_config.ModelTransformFactory(default_prompt=self.default_prompt)(model_config),
            use_quantile_norm=base.use_quantile_norm,
            action_sequence_keys=(self.action_key,),
            prompt_from_task=False,
            dataset_root=self.dataset_root,
        )


def _import_openpi_train_module():
    path = OPENPI_DIR / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("openpi_jax_train", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import openpi train module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_lerobot_v2_view(dataset_root: Path, compat_root: Path) -> Path:
    info_path = dataset_root / "meta" / "info.json"
    tasks_path = dataset_root / "meta" / "tasks.parquet"
    stats_path = dataset_root / "meta" / "stats.json"
    if not info_path.exists():
        raise FileNotFoundError(info_path)
    if not tasks_path.exists():
        raise FileNotFoundError(tasks_path)
    if not stats_path.exists():
        raise FileNotFoundError(stats_path)

    compat_meta = compat_root / "meta"
    compat_meta.mkdir(parents=True, exist_ok=True)
    compat_data = compat_root / "data"
    if compat_data.exists() or compat_data.is_symlink():
        if compat_data.resolve() != (dataset_root / "data").resolve():
            compat_data.unlink()
    if not compat_data.exists():
        compat_data.symlink_to(dataset_root / "data")

    info = json.loads(info_path.read_text())
    info["codebase_version"] = "v2.0"
    info["data_path"] = "data/chunk-{episode_chunk:03d}/file-{episode_index:03d}.parquet"
    info["video_path"] = None
    (compat_meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (compat_meta / "stats.json").write_text(stats_path.read_text())

    tasks = pd.read_parquet(tasks_path).reset_index()
    with (compat_meta / "tasks.jsonl").open("w") as f:
        for row in tasks.sort_values("task_index").to_dict("records"):
            f.write(json.dumps({"task_index": int(row["task_index"]), "task": str(row["task"])}) + "\n")

    episode_rows = []
    data_files = sorted((dataset_root / "data" / "chunk-000").glob("file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files under {dataset_root / 'data' / 'chunk-000'}")
    for file in data_files:
        df = pd.read_parquet(file, columns=["episode_index", "task_index"])
        episode_index = int(df["episode_index"].iloc[0])
        episode_rows.append(
            {
                "episode_index": episode_index,
                "length": int(len(df)),
                "tasks": sorted(int(x) for x in df["task_index"].unique()),
            }
        )
    with (compat_meta / "episodes.jsonl").open("w") as f:
        for row in sorted(episode_rows, key=lambda item: item["episode_index"]):
            f.write(json.dumps(row) + "\n")

    return compat_root


def ensure_paligemma_tokenizer_cache() -> None:
    cache_path = Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision" / "paligemma_tokenizer.model"
    if cache_path.is_symlink():
        cache_path.unlink()
    if cache_path.exists():
        return
    local_tokenizer = ROOT / "paligemma-3b-pt-224" / "tokenizer.model"
    if not local_tokenizer.exists():
        raise FileNotFoundError(
            "Missing PaliGemma tokenizer cache. Expected either "
            f"{cache_path} or {local_tokenizer}."
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_tokenizer, cache_path)
    print(f"Copied PaliGemma tokenizer cache: {local_tokenizer} -> {cache_path}")


def patch_lerobot_dataset_root() -> None:
    lerobot_dataset_module.hf_transform_to_torch = hf_transform_to_torch_with_v3_images

    def create_torch_dataset(
        data_config: _config.DataConfig,
        action_horizon: int,
        model_config: _model.BaseModelConfig,
    ) -> _data_loader.Dataset:
        repo_id = data_config.repo_id
        if repo_id is None:
            raise ValueError("Repo ID is not set. Cannot create dataset.")
        if repo_id == "fake":
            return _data_loader.FakeDataset(model_config, num_samples=1024)

        root = getattr(data_config, "dataset_root", None)
        dataset_meta = LeRobotDatasetMetadata(repo_id, root=root, revision="v2.0")
        dataset = LeRobotDataset(
            repo_id,
            root=root,
            revision="v2.0",
            delta_timestamps={
                key: [t / dataset_meta.fps for t in range(action_horizon)]
                for key in data_config.action_sequence_keys
            },
            download_videos=False,
        )

        if data_config.prompt_from_task:
            dataset = _data_loader.TransformedDataset(
                dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)]
            )
        return dataset

    _data_loader.create_torch_dataset = create_torch_dataset


def compute_norm_stats_if_needed(
    config: _config.TrainConfig,
    *,
    force: bool,
    max_frames: int | None,
) -> None:
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.asset_id is None:
        raise ValueError("Data config must have an asset_id to save norm stats.")

    output_dir = config.assets_dirs / data_config.asset_id
    norm_path = output_dir / "norm_stats.json"
    if norm_path.exists() and not force:
        print(f"Using existing norm stats: {norm_path}")
        return

    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data_loader.transform_dataset(data_config=data_config, dataset=dataset, skip_norm_stats=True)

    batch_size = min(config.batch_size, len(dataset))
    if batch_size < 2:
        raise ValueError("Need at least two samples to compute normalization statistics.")
    if max_frames is None:
        num_batches = max(1, len(dataset) // batch_size)
        shuffle = False
    else:
        num_batches = max(1, min(max_frames, len(dataset)) // batch_size)
        shuffle = max_frames < len(dataset)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=config.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
        seed=config.seed,
    )

    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    for batch in tqdm.tqdm(loader, total=num_batches, desc="Computing openpi norm stats"):
        for key in stats:
            stats[key].update(np.asarray(batch[key]))

    normalize.save(output_dir, {key: value.get_statistics() for key, value in stats.items()})
    print(f"Wrote norm stats: {norm_path}")


def build_config(args: argparse.Namespace, compat_root: Path) -> _config.TrainConfig:
    model = pi0_config.Pi0Config(
        pi05=True,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        max_token_len=args.max_token_len,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m",
        discrete_state_input=True,
    )
    trainable_filter = nnx_utils.PathRegex(TRAINABLE_REGEX)
    return _config.TrainConfig(
        name=args.config_name,
        project_name=args.wandb_project,
        exp_name=args.exp_name,
        model=model,
        data=LeRobotPiperDataConfig(
            repo_id=args.dataset_repo_id,
            dataset_root=str(compat_root),
            default_prompt=args.task_name,
            use_relative_actions=args.use_relative_actions,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(Path(args.base_params))),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps,
            peak_lr=args.lr,
            decay_steps=args.decay_steps,
            decay_lr=args.decay_lr,
        ),
        optimizer=_optimizer.AdamW(
            weight_decay=args.weight_decay,
            clip_gradient_norm=args.grad_clip_norm,
        ),
        ema_decay=None,
        freeze_filter=nnx.Not(trainable_filter),
        assets_base_dir=str(Path(args.assets_base_dir)),
        checkpoint_base_dir=str(Path(args.checkpoint_base_dir)),
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb_enabled,
        fsdp_devices=args.fsdp_devices,
    )


def print_trainable_summary(config: _config.TrainConfig) -> None:
    model = nnx.eval_shape(config.model.create, jax.random.key(config.seed))
    params = nnx.state(model, nnx.Param)
    trainable = params.filter(config.trainable_filter).to_pure_dict()
    frozen = params.filter(config.freeze_filter).to_pure_dict()
    flat_trainable = traverse_util.flatten_dict(trainable, sep="/")
    flat_frozen = traverse_util.flatten_dict(frozen, sep="/")
    print(f"Trainable parameter leaves: {len(flat_trainable)}")
    for key in sorted(flat_trainable):
        print(f"  trainable: {key}")
    print(f"Frozen parameter leaves: {len(flat_frozen)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="/data/test/dataset/feed_old_people_task_segments_csv1")
    parser.add_argument("--dataset-repo-id", default="lzt/feed-demo")
    parser.add_argument("--compat-root", default="/data/test/outputs/openpi_lerobot_compat/feed_old_people_task_segments_csv1")
    parser.add_argument("--base-params", default="/data/test/openpi_cache/openpi-assets/checkpoints/pi05_base/params")
    parser.add_argument("--task-name", default="Feed this elderly person")
    parser.add_argument("--config-name", default="pi05_piper_feed_lora_expert_jax")
    parser.add_argument("--exp-name", default="pi05_piper_feed_vlm_lora_expert_jax")
    parser.add_argument("--checkpoint-base-dir", default="/data/test/outputs/openpi_checkpoints")
    parser.add_argument("--assets-base-dir", default="/data/test/outputs/openpi_assets")
    parser.add_argument("--wandb-project", default="piper-openpi-pi05")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--keep-period", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7e-6)
    parser.add_argument("--decay-lr", type=float, default=1e-7)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--decay-steps", type=int, default=20_000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--max-token-len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fsdp-devices", type=int, default=1)
    parser.add_argument("--max-norm-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-norm-stats", action="store_true")
    parser.add_argument("--absolute-actions", dest="use_relative_actions", action="store_false")
    parser.add_argument("--no-wandb", dest="wandb_enabled", action="store_false")
    parser.add_argument("--prep-only", action="store_true")
    parser.set_defaults(wandb_enabled=True, use_relative_actions=True)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume cannot both be set.")

    ensure_paligemma_tokenizer_cache()
    patch_lerobot_dataset_root()
    compat_root = prepare_lerobot_v2_view(Path(args.dataset_root), Path(args.compat_root))
    config = build_config(args, compat_root)

    print(f"Dataset root: {args.dataset_root}")
    print(f"LeRobot compat root: {compat_root}")
    print(f"Base JAX params: {args.base_params}")
    print(f"Checkpoint dir: {config.checkpoint_dir}")
    print(f"Assets dir: {config.assets_dirs}")
    print(f"Trainable regex: {TRAINABLE_REGEX}")

    compute_norm_stats_if_needed(
        config,
        force=args.force_norm_stats,
        max_frames=args.max_norm_frames,
    )
    print_trainable_summary(config)

    if args.prep_only:
        print("PREP_ONLY set; preparation completed and training was not started.")
        return

    train_module = _import_openpi_train_module()
    train_module.main(config)


if __name__ == "__main__":
    main()
