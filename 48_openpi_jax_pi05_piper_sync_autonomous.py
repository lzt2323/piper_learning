#!/usr/bin/env python3
"""Run an openpi/JAX pi0.5 checkpoint on Piper with synchronous replanning."""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault("OPENPI_DATA_HOME", "/data/test/openpi_cache")
os.environ.setdefault("HF_HOME", "/data/test/.hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/data/test/.hf_cache/datasets")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

OPENPI_DIR = Path("/data/test/openpi")
OPENPI_SRC = OPENPI_DIR / "src"
if str(OPENPI_SRC) not in sys.path:
    sys.path.insert(0, str(OPENPI_SRC))
PIPER_SDK_SITE = Path("/data/test/.venv/lib/python3.12/site-packages")
if PIPER_SDK_SITE.exists() and str(PIPER_SDK_SITE) not in sys.path:
    sys.path.append(str(PIPER_SDK_SITE))

import numpy as np
import cv2
import torch

from openpi.policies import policy_config
from piper_sdk import C_PiperInterface_V2


THIS_DIR = Path(__file__).resolve().parent
CONFIG_SCRIPT = THIS_DIR / "47_train_openpi_jax_pi05_piper_vlm_lora_expert.py"
BASE_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._HD_USB_CAMERA_HD_USB_CAMERA-video-index0"
WRIST_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC1T353006S-video-index0"
DEFAULT_CHECKPOINT = (
    "/data/test/outputs/openpi_checkpoints/pi05_piper_feed_lora_expert_jax/"
    "pi05_piper_feed_vlm_lora_expert_jax_20000_bs16_lr7e-6/19999"
)
DEFAULT_TASK = "Feed this elderly person"
JOINT_FACTOR = 1000 * 180 / math.pi


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def image_chw_float_to_hwc_uint8(image: torch.Tensor) -> np.ndarray:
    image = image.detach().cpu().clamp(0.0, 1.0)
    return image.mul(255).byte().permute(1, 2, 0).numpy()


def rad_to_sdk(value: float) -> int:
    return round(value * JOINT_FACTOR)


def gripper_m_to_sdk(value_m: float) -> int:
    return round(value_m * 1_000_000)


def center_square_crop(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    side = min(height, width)
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    return frame[y0 : y0 + side, x0 : x0 + side]


def open_camera(path: str, width: int, height: int, fps: int):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {path}")
    return cap


def read_camera_rgb(cap, image_size: int, center_crop: bool, retries: int = 10) -> torch.Tensor:
    ok, frame = False, None
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None:
            break
        time.sleep(0.02)
    if not ok or frame is None:
        raise RuntimeError("Cannot read camera frame")
    if center_crop:
        frame = center_square_crop(frame)
    if frame.shape[0] != image_size or frame.shape[1] != image_size:
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0


def read_camera_rgb_reopen(
    name: str,
    path: str,
    cap,
    width: int,
    height: int,
    fps: int,
    image_size: int,
    center_crop: bool,
    retries: int,
):
    try:
        return read_camera_rgb(cap, image_size, center_crop, retries=retries), cap
    except RuntimeError:
        print(f"{name}: camera read failed, reopening {path}")
        cap.release()
        time.sleep(0.2)
        cap = open_camera(path, width, height, fps)
        return read_camera_rgb(cap, image_size, center_crop, retries=retries), cap


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    frame = image.detach().cpu().clamp(0.0, 1.0).mul(255).byte().permute(1, 2, 0).numpy()
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def get_piper_state(piper: C_PiperInterface_V2, piper_lock: threading.Lock) -> torch.Tensor:
    with piper_lock:
        msg = piper.GetArmJointMsgs().joint_state
        gripper = piper.GetArmGripperMsgs().gripper_state
    joints_deg = [
        msg.joint_1 * 1e-3,
        msg.joint_2 * 1e-3,
        msg.joint_3 * 1e-3,
        msg.joint_4 * 1e-3,
        msg.joint_5 * 1e-3,
        msg.joint_6 * 1e-3,
    ]
    joints_rad = [value * math.pi / 180.0 for value in joints_deg]
    gripper_m = gripper.grippers_angle * 1e-6
    return torch.tensor([*joints_rad, gripper_m], dtype=torch.float32)


def wait_for_valid_feedback(
    piper: C_PiperInterface_V2,
    piper_lock: threading.Lock,
    timeout_s: float,
) -> torch.Tensor:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        state = get_piper_state(piper, piper_lock)
        last = state
        if torch.any(state.abs() > 1e-8):
            return state
        time.sleep(0.05)
    raise RuntimeError(f"Piper feedback stayed all-zero. Refusing to run. last={last}")


def clamp_action(
    current: torch.Tensor,
    predicted: torch.Tensor,
    max_joint_delta: float,
    max_gripper_delta: float,
    max_gripper_m: float,
) -> torch.Tensor:
    if predicted.numel() != 7:
        raise ValueError(f"Expected 7D action, got shape {tuple(predicted.shape)}")
    target = predicted.float().clone()
    joint_delta = torch.clamp(target[:6] - current[:6], min=-max_joint_delta, max=max_joint_delta)
    gripper_delta = torch.clamp(target[6:7] - current[6:7], min=-max_gripper_delta, max=max_gripper_delta)
    target[:6] = current[:6] + joint_delta
    target[6:7] = current[6:7] + gripper_delta
    target[6] = torch.clamp(target[6], min=0.0, max=max_gripper_m)
    return target


def send_action(
    piper: C_PiperInterface_V2,
    piper_lock: threading.Lock,
    target: torch.Tensor,
    speed: int,
    gripper_effort: int,
) -> None:
    joints = [rad_to_sdk(float(value)) for value in target[:6]]
    gripper = gripper_m_to_sdk(float(target[6]))
    with piper_lock:
        piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
        piper.JointCtrl(*joints)
        piper.GripperCtrl(abs(gripper), gripper_effort, 0x01, 0)


def init_gripper(piper: C_PiperInterface_V2, piper_lock: threading.Lock, gripper_effort: int) -> None:
    with piper_lock:
        piper.GripperCtrl(0, gripper_effort, 0x03, 0x00)
    time.sleep(0.2)
    with piper_lock:
        piper.GripperCtrl(0, gripper_effort, 0x02, 0x00)
    time.sleep(0.2)
    with piper_lock:
        piper.GripperCtrl(0, gripper_effort, 0x01, 0x00)
    time.sleep(0.2)


def format_vec(tensor: torch.Tensor) -> list[float]:
    return np.round(tensor.detach().cpu().numpy(), 5).tolist()


def save_debug_images(debug_dir: Path, chunk_id: int, state: torch.Tensor, base_img: torch.Tensor, wrist_img: torch.Tensor):
    debug_dir.mkdir(parents=True, exist_ok=True)
    prefix = debug_dir / f"chunk_{chunk_id:04d}"
    cv2.imwrite(str(prefix) + "_camera1_base_224.jpg", tensor_to_bgr(base_img))
    cv2.imwrite(str(prefix) + "_camera2_wrist_224.jpg", tensor_to_bgr(wrist_img))
    with open(str(prefix) + "_state.txt", "w", encoding="utf-8") as f:
        f.write(f"state: {format_vec(state)}\n")


def move_to_finish_target(
    piper: C_PiperInterface_V2,
    piper_lock: threading.Lock,
    target: torch.Tensor,
    speed: int,
    gripper_effort: int,
    action_hz: float,
    send_hz: float,
    max_joint_delta: float,
    max_gripper_delta: float,
    max_gripper_m: float,
    timeout_s: float,
) -> torch.Tensor:
    interval = 1.0 / action_hz
    send_interval = 1.0 / send_hz
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        current = get_piper_state(piper, piper_lock)
        limited = clamp_action(current, target, max_joint_delta, max_gripper_delta, max_gripper_m)
        step_end = time.perf_counter() + interval
        while True:
            send_action(piper, piper_lock, limited, speed, gripper_effort)
            remaining_s = step_end - time.perf_counter()
            if remaining_s <= 0:
                break
            time.sleep(min(send_interval, remaining_s))
    return get_piper_state(piper, piper_lock)


def build_openpi_train_config(config_module, args: argparse.Namespace):
    config_module.ensure_paligemma_tokenizer_cache()
    config_module.patch_lerobot_dataset_root()
    compat_root = config_module.prepare_lerobot_v2_view(
        Path(args.dataset_root),
        Path(args.compat_root),
    )
    config_args = argparse.Namespace(
        action_dim=32,
        action_horizon=args.action_horizon,
        max_token_len=args.max_token_len,
        config_name="pi05_piper_feed_lora_expert_jax",
        wandb_project="piper-openpi-pi05",
        exp_name="openpi_jax_inference",
        dataset_repo_id=args.dataset_repo_id,
        task_name=args.task,
        use_relative_actions=not args.absolute_actions,
        base_params="/data/test/openpi_cache/openpi-assets/checkpoints/pi05_base/params",
        lr=7e-6,
        decay_lr=1e-7,
        warmup_steps=1000,
        decay_steps=20000,
        weight_decay=0.01,
        grad_clip_norm=1.0,
        assets_base_dir=args.assets_base_dir,
        checkpoint_base_dir="/data/test/outputs/openpi_checkpoints",
        seed=args.seed,
        batch_size=1,
        num_workers=0,
        steps=1,
        log_interval=1,
        save_interval=1,
        keep_period=5000,
        overwrite=True,
        resume=False,
        wandb_enabled=False,
        fsdp_devices=1,
    )
    return config_module.build_config(config_args, compat_root)


def load_openpi_policy(config_module, args: argparse.Namespace):
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    train_config = build_openpi_train_config(config_module, args)
    sample_kwargs = {"num_steps": args.diffusion_steps}
    policy = policy_config.create_trained_policy(
        train_config,
        checkpoint,
        default_prompt=args.task,
        sample_kwargs=sample_kwargs,
    )
    return policy


def compute_action_chunk(policy, state: torch.Tensor, base_img: torch.Tensor, wrist_img: torch.Tensor, task: str) -> tuple[torch.Tensor, dict]:
    obs = {
        "image": {
            "base_0_rgb": image_chw_float_to_hwc_uint8(base_img),
            "left_wrist_0_rgb": image_chw_float_to_hwc_uint8(wrist_img),
        },
        "state": state.detach().cpu().numpy().astype(np.float32),
        "prompt": task,
    }
    outputs = policy.infer(obs)
    actions = np.asarray(outputs["actions"], dtype=np.float32)
    if actions.ndim != 2:
        raise RuntimeError(f"Expected 2D action chunk, got {actions.shape}")
    if actions.shape[-1] < 7:
        raise RuntimeError(f"Expected at least 7 action dims, got {actions.shape}")
    return torch.from_numpy(actions[:, :7]).float(), outputs.get("policy_timing", {})


def main() -> int:
    config_module = load_module(CONFIG_SCRIPT, "openpi_piper_train_config_for_inference")

    parser = argparse.ArgumentParser(description="Run an openpi/JAX pi0.5 checkpoint on Piper synchronously.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--can-name", default="can0")
    parser.add_argument("--base-camera", default=BASE_CAMERA)
    parser.add_argument("--wrist-camera", default=WRIST_CAMERA)
    parser.add_argument("--swap-cameras", action="store_true")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--dataset-root", default="/data/test/dataset/feed_old_people_task_segments_csv1")
    parser.add_argument("--dataset-repo-id", default="lzt/feed-demo")
    parser.add_argument("--compat-root", default="/data/test/outputs/openpi_lerobot_compat/feed_old_people_task_segments_csv1")
    parser.add_argument("--assets-base-dir", default="/data/test/outputs/openpi_assets")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--center-square-crop-before-resize", action="store_true", default=True)
    parser.add_argument("--no-center-square-crop-before-resize", dest="center_square_crop_before_resize", action="store_false")
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-read-retries", type=int, default=30)
    parser.add_argument("--camera-warmup-frames", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300, help="Total executed control steps.")
    parser.add_argument(
        "--chunk-exec-steps",
        type=int,
        default=20,
        help="Execute this many actions from each generated chunk, then synchronously infer a fresh chunk.",
    )
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--diffusion-steps", type=int, default=10, help="Flow matching denoising steps per inference.")
    parser.add_argument("--max-token-len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-hz", type=float, default=10.0)
    parser.add_argument("--send-hz", type=float, default=30.0)
    parser.add_argument("--speed", type=int, default=10)
    parser.add_argument("--gripper-effort", type=int, default=1200)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.2)
    parser.add_argument("--max-gripper-delta-m", type=float, default=0.05)
    parser.add_argument("--max-gripper-m", type=float, default=0.1)
    parser.add_argument("--ema-alpha", type=float, default=0.85)
    parser.add_argument("--feedback-timeout-s", type=float, default=5.0)
    parser.add_argument("--return-zero-after", action="store_true")
    parser.add_argument("--return-zero-timeout-s", type=float, default=12.0)
    parser.add_argument("--return-zero-speed", type=int, default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--absolute-actions", action="store_true", help="Disable relative-action output conversion.")
    parser.add_argument("--execute", action="store_true", help="Actually send commands to Piper.")
    args = parser.parse_args()

    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.chunk_exec_steps <= 0:
        raise ValueError("--chunk-exec-steps must be positive")
    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")
    if args.action_hz <= 0 or args.send_hz <= 0:
        raise ValueError("--action-hz and --send-hz must be positive")

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    piper_lock = threading.Lock()

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Task: {args.task}")
    print(f"camera1/base path: {args.base_camera}")
    print(f"camera2/wrist path: {args.wrist_camera}")
    print(f"JAX inference: chunk_horizon={args.action_horizon}, execute_first={args.chunk_exec_steps}, diffusion_steps={args.diffusion_steps}")
    print(f"Image preprocessing: center_crop={args.center_square_crop_before_resize}, image_size={args.image_size}")

    print("Opening cameras...")
    base_cap = open_camera(args.base_camera, args.width, args.height, args.camera_fps)
    wrist_cap = open_camera(args.wrist_camera, args.width, args.height, args.camera_fps)

    print("Connecting Piper...")
    piper = C_PiperInterface_V2(args.can_name)
    piper.ConnectPort()

    try:
        current = wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
        print("Initial state:", format_vec(current))

        print("Loading openpi/JAX policy...")
        policy = load_openpi_policy(config_module, args)

        print("Warming up cameras...")
        for _ in range(args.camera_warmup_frames):
            _, base_cap = read_camera_rgb_reopen(
                "base",
                args.base_camera,
                base_cap,
                args.width,
                args.height,
                args.camera_fps,
                args.image_size,
                args.center_square_crop_before_resize,
                args.camera_read_retries,
            )
            _, wrist_cap = read_camera_rgb_reopen(
                "wrist",
                args.wrist_camera,
                wrist_cap,
                args.width,
                args.height,
                args.camera_fps,
                args.image_size,
                args.center_square_crop_before_resize,
                args.camera_read_retries,
            )

        if args.execute:
            print("EXECUTE MODE. Keep your hand near emergency stop. Ctrl+C disables Piper.")
            while True:
                with piper_lock:
                    enabled = piper.EnablePiper()
                if enabled:
                    break
                time.sleep(0.01)
            init_gripper(piper, piper_lock, args.gripper_effort)
        else:
            print("DRY-RUN MODE. No commands will be sent. Add --execute to move the robot.")

        action_interval = 1.0 / args.action_hz
        send_interval = 1.0 / args.send_hz
        previous_target = None
        executed_steps = 0
        chunk_id = 0

        while executed_steps < args.steps:
            current = wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
            base_img, base_cap = read_camera_rgb_reopen(
                "base",
                args.base_camera,
                base_cap,
                args.width,
                args.height,
                args.camera_fps,
                args.image_size,
                args.center_square_crop_before_resize,
                args.camera_read_retries,
            )
            wrist_img, wrist_cap = read_camera_rgb_reopen(
                "wrist",
                args.wrist_camera,
                wrist_cap,
                args.width,
                args.height,
                args.camera_fps,
                args.image_size,
                args.center_square_crop_before_resize,
                args.camera_read_retries,
            )
            if args.swap_cameras:
                base_img, wrist_img = wrist_img, base_img
            if debug_dir is not None:
                save_debug_images(debug_dir, chunk_id, current, base_img, wrist_img)

            t0 = time.perf_counter()
            action_chunk, timing = compute_action_chunk(policy, current, base_img, wrist_img, args.task)
            inference_s = time.perf_counter() - t0
            exec_from_chunk = min(args.chunk_exec_steps, action_chunk.shape[0], args.steps - executed_steps)
            print(
                f"\nnew openpi/JAX sync chunk {chunk_id}: len={action_chunk.shape[0]} "
                f"execute={exec_from_chunk} inference_s={inference_s:.3f}s "
                f"model_ms={timing.get('infer_ms', float('nan')):.1f} "
                f"first={format_vec(action_chunk[0])} last={format_vec(action_chunk[-1])}"
            )
            chunk_id += 1

            for chunk_i in range(exec_from_chunk):
                step_start = time.perf_counter()
                current = wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
                predicted = action_chunk[chunk_i]
                target = clamp_action(
                    current,
                    predicted,
                    args.max_joint_delta_rad,
                    args.max_gripper_delta_m,
                    args.max_gripper_m,
                )
                if previous_target is not None and args.ema_alpha < 1.0:
                    target[:6] = args.ema_alpha * target[:6] + (1.0 - args.ema_alpha) * previous_target[:6]
                previous_target = target.clone()

                print(f"\nstep {executed_steps + 1}/{args.steps} chunk_i={chunk_i}")
                print("current:  ", format_vec(current))
                print("predicted:", format_vec(predicted))
                print("target:   ", format_vec(target))
                print("delta:    ", format_vec(target - current))

                end_t = step_start + action_interval
                if args.execute:
                    while True:
                        send_action(piper, piper_lock, target, args.speed, args.gripper_effort)
                        remaining_s = end_t - time.perf_counter()
                        if remaining_s <= 0:
                            break
                        time.sleep(min(send_interval, remaining_s))
                else:
                    remaining_s = end_t - time.perf_counter()
                    if remaining_s > 0:
                        time.sleep(remaining_s)
                executed_steps += 1

        if args.execute and args.return_zero_after:
            zero_target = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            return_speed = args.return_zero_speed if args.return_zero_speed is not None else args.speed
            print(f"Finished policy run. Returning to zero target: {zero_target.tolist()}")
            final_state = move_to_finish_target(
                piper=piper,
                piper_lock=piper_lock,
                target=zero_target,
                speed=return_speed,
                gripper_effort=args.gripper_effort,
                action_hz=args.action_hz,
                send_hz=args.send_hz,
                max_joint_delta=args.max_joint_delta_rad,
                max_gripper_delta=args.max_gripper_delta_m,
                max_gripper_m=args.max_gripper_m,
                timeout_s=args.return_zero_timeout_s,
            )
            print("Return finished/current:", format_vec(final_state))

        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. Disabling Piper.")
        with piper_lock:
            piper.DisablePiper()
        return 130
    finally:
        base_cap.release()
        wrist_cap.release()
        piper.DisconnectPort()


if __name__ == "__main__":
    raise SystemExit(main())
