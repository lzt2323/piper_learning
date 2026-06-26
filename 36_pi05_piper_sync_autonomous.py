#!/usr/bin/env python3
import argparse
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/test/.hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("PI0_TOKENIZER_NAME", "/data/test/paligemma-3b-pt-224")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, "/data/test/lerobot/src")

import torch

from piper_sdk import C_PiperInterface_V2


THIS_DIR = Path(__file__).resolve().parent
ASYNC_SCRIPT = THIS_DIR / "35_pi05_piper_async_autonomous.py"
DEFAULT_POLICY = (
    "/data/test/outputs/train/pi05_feed_2cam_vlm_lora_expert_rel_20000_bs16_lr7e-6_r16/"
    "checkpoints/last/pretrained_model"
)


def load_common():
    spec = importlib.util.spec_from_file_location("pi05_piper_common", ASYNC_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load common helpers from {ASYNC_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    common = load_common()

    parser = argparse.ArgumentParser(description="Run a fine-tuned PI0.5 policy on Piper with synchronous inference.")
    parser.add_argument("--policy-path", default=DEFAULT_POLICY)
    parser.add_argument("--can-name", default="can0")
    parser.add_argument("--base-camera", default=common.BASE_CAMERA)
    parser.add_argument("--wrist-camera", default=common.WRIST_CAMERA)
    parser.add_argument("--swap-cameras", action="store_true")
    parser.add_argument("--task", default=common.DEFAULT_TASK)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height.")
    parser.add_argument("--image-size", type=int, default=224, help="Square image size sent to the policy.")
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
        help="Execute this many steps from each 50-step chunk, then stop and synchronously infer again.",
    )
    parser.add_argument("--action-hz", type=float, default=10.0)
    parser.add_argument("--send-hz", type=float, default=30.0)
    parser.add_argument("--speed", type=int, default=10)
    parser.add_argument("--gripper-effort", type=int, default=1200)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.3)
    parser.add_argument("--max-gripper-delta-m", type=float, default=0.05)
    parser.add_argument("--max-gripper-m", type=float, default=0.20)
    parser.add_argument("--ema-alpha", type=float, default=0.85)
    parser.add_argument("--feedback-timeout-s", type=float, default=5.0)
    parser.add_argument("--return-zero-after", action="store_true", help="Return to zero after normal execution.")
    parser.add_argument("--return-zero-timeout-s", type=float, default=12.0)
    parser.add_argument("--return-zero-speed", type=int, default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--execute", action="store_true", help="Actually send commands to Piper.")
    args = parser.parse_args()

    policy_path = Path(args.policy_path)
    if not policy_path.exists():
        raise FileNotFoundError(policy_path)
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.chunk_exec_steps <= 0 or args.chunk_exec_steps > 50:
        raise ValueError("--chunk-exec-steps must be in [1, 50]")
    if args.action_hz <= 0 or args.send_hz <= 0:
        raise ValueError("--action-hz and --send-hz must be positive")

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    piper_lock = threading.Lock()

    print(f"Policy: {policy_path}")
    print(f"Task: {args.task}")
    print(f"camera1/base path: {args.base_camera}")
    print(f"camera2/wrist path: {args.wrist_camera}")
    print(
        "Sync mode: execute",
        args.chunk_exec_steps,
        "steps from each predicted chunk, then wait for the next inference.",
    )
    print(f"Image preprocessing: center_crop={args.center_square_crop_before_resize}, image_size={args.image_size}")

    print("Opening cameras...")
    base_cap = common.open_camera(args.base_camera, args.width, args.height, args.camera_fps)
    wrist_cap = common.open_camera(args.wrist_camera, args.width, args.height, args.camera_fps)

    print("Connecting Piper...")
    piper = C_PiperInterface_V2(args.can_name)
    piper.ConnectPort()

    try:
        current = common.wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
        print("Initial state:", common.format_vec(current))

        print("Loading PI0.5 policy...")
        policy, preprocess, postprocess = common.load_policy(policy_path, args.device)
        common.validate_policy_io(policy, args.image_size)

        print("Warming up cameras...")
        for _ in range(args.camera_warmup_frames):
            _, base_cap = common.read_camera_rgb_reopen(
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
            _, wrist_cap = common.read_camera_rgb_reopen(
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
            common.init_gripper(piper, piper_lock, args.gripper_effort)
        else:
            print("DRY-RUN MODE. No commands will be sent. Add --execute to move the robot.")

        action_interval = 1.0 / args.action_hz
        send_interval = 1.0 / args.send_hz
        previous_target = None
        executed_steps = 0
        chunk_id = 0

        while executed_steps < args.steps:
            current = common.wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
            base_img, base_cap = common.read_camera_rgb_reopen(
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
            wrist_img, wrist_cap = common.read_camera_rgb_reopen(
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
                common.save_debug_images(debug_dir, chunk_id, current, base_img, wrist_img)

            t0 = time.perf_counter()
            action_chunk = common.compute_action_chunk(policy, preprocess, postprocess, current, base_img, wrist_img, args.task)
            inference_s = time.perf_counter() - t0
            exec_from_chunk = min(args.chunk_exec_steps, action_chunk.shape[0], args.steps - executed_steps)
            print(
                f"\nnew sync chunk {chunk_id}: len={action_chunk.shape[0]} "
                f"execute={exec_from_chunk} inference_s={inference_s:.3f}s "
                f"first={common.format_vec(action_chunk[0])} last={common.format_vec(action_chunk[-1])}"
            )
            chunk_id += 1

            for chunk_i in range(exec_from_chunk):
                step_start = time.perf_counter()
                current = common.wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
                predicted = action_chunk[chunk_i]
                target = common.clamp_action(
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
                print("current:  ", common.format_vec(current))
                print("predicted:", common.format_vec(predicted))
                print("target:   ", common.format_vec(target))
                print("delta:    ", common.format_vec(target - current))

                end_t = step_start + action_interval
                if args.execute:
                    while True:
                        common.send_action(piper, piper_lock, target, args.speed, args.gripper_effort)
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
            final_state = common.move_to_finish_target(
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
            print("Return finished/current:", common.format_vec(final_state))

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
