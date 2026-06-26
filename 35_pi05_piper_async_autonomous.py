#!/usr/bin/env python3
import argparse
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/test/.hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("PI0_TOKENIZER_NAME", "/data/test/paligemma-3b-pt-224")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, "/data/test/lerobot/src")

import cv2
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: F401 - registers config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION
from piper_sdk import C_PiperInterface_V2


BASE_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._HD_USB_CAMERA_HD_USB_CAMERA-video-index0"
WRIST_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC1T353006S-video-index0"
DEFAULT_POLICY = (
    "/data/test/outputs/train/pi05_feed_2cam_vlm_lora_expert_rel_20000_bs16_lr7e-6_r16/"
    "checkpoints/last/pretrained_model"
)
DEFAULT_TASK = "Feed this elderly person"
JOINT_FACTOR = 1000 * 180 / math.pi


@dataclass(frozen=True)
class InferenceRequest:
    chunk_id: int
    start_step: int


@dataclass(frozen=True)
class InferenceResult:
    chunk_id: int
    start_step: int
    finish_step: int
    inference_s: float
    chunk: torch.Tensor


class SharedStep:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    def get(self) -> int:
        with self._lock:
            return self._value

    def set(self, value: int) -> None:
        with self._lock:
            self._value = value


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


def read_camera_rgb(
    cap,
    image_size: int,
    center_crop: bool,
    retries: int = 10,
) -> torch.Tensor:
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


def load_policy(policy_path: Path, device: str):
    config = PreTrainedConfig.from_pretrained(policy_path)
    config.device = device
    config.gradient_checkpointing = False

    adapter_config = policy_path / "adapter_config.json"
    if adapter_config.exists():
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(str(policy_path))
        base_policy_path = peft_config.base_model_name_or_path or getattr(config, "pretrained_path", None)
        if not base_policy_path:
            raise RuntimeError(f"{adapter_config} does not define base_model_name_or_path")
        print(f"Loading PI0.5 base policy for PEFT: {base_policy_path}")
        policy = PI05Policy.from_pretrained(base_policy_path, config=config, strict=False).to(device)
        print(f"Loading PEFT adapter: {policy_path}")
        policy = PeftModel.from_pretrained(policy, str(policy_path), config=peft_config, is_trainable=False)
        policy = policy.to(device).eval()
    else:
        policy = PI05Policy.from_pretrained(policy_path, config=config, strict=False).to(device).eval()

    preprocess, postprocess = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(policy_path),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    print("Policy image features:", list(policy.config.image_features.keys()))
    print("Policy input features:", list(policy.config.input_features.keys()))
    print("Policy chunk_size:", policy.config.chunk_size)
    return policy, preprocess, postprocess


def validate_policy_io(policy, image_size: int) -> None:
    image_features = dict(policy.config.image_features)
    input_features = dict(policy.config.input_features)
    output_features = dict(policy.config.output_features)
    expected_images = {"observation.images.camera1", "observation.images.camera2"}
    actual_images = set(image_features)
    if actual_images != expected_images:
        raise RuntimeError(f"Expected exactly 2 image inputs {sorted(expected_images)}, got {sorted(actual_images)}")
    for key in sorted(expected_images):
        shape = tuple(image_features[key].shape)
        if shape != (3, image_size, image_size):
            raise RuntimeError(f"{key} must be shaped (3,{image_size},{image_size}), got {shape}")
    state_shape = tuple(input_features["observation.state"].shape)
    action_shape = tuple(output_features[ACTION].shape)
    if state_shape != (7,):
        raise RuntimeError(f"observation.state must be 7D, got {state_shape}")
    if action_shape != (7,):
        raise RuntimeError(f"action must be 7D, got {action_shape}")
    resolution = tuple(policy.config.image_resolution)
    if resolution != (image_size, image_size):
        raise RuntimeError(f"Policy image_resolution must match --image-size, got {resolution} vs {image_size}")


def as_action_tensor(action) -> torch.Tensor:
    if isinstance(action, dict):
        action = action[ACTION]
    if hasattr(action, "action"):
        action = action.action
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action)
    return action.detach().float().cpu()


def compute_action_chunk(policy, preprocess, postprocess, state, base_img, wrist_img, task: str) -> torch.Tensor:
    frame = {
        "observation.state": state,
        "observation.images.camera1": base_img,
        "observation.images.camera2": wrist_img,
        "task": task,
    }
    batch = preprocess(frame)
    policy.reset()
    with torch.inference_mode():
        raw_chunk = policy.predict_action_chunk(batch)
        chunk = as_action_tensor(postprocess(raw_chunk))
    policy.reset()
    if chunk.ndim == 3:
        chunk = chunk[0]
    if chunk.ndim != 2 or chunk.shape[-1] != 7:
        raise RuntimeError(f"Unexpected action chunk shape: {tuple(chunk.shape)}")
    return chunk


def cosine_fuse_chunks(old_remaining: torch.Tensor, new_chunk: torch.Tensor, blend_steps: int) -> torch.Tensor:
    if old_remaining.numel() == 0 or blend_steps <= 0:
        return new_chunk.clone()
    fused = new_chunk.clone()
    overlap = min(int(blend_steps), old_remaining.shape[0], new_chunk.shape[0])
    if overlap <= 0:
        return fused
    for i in range(overlap):
        # 0 -> old, 1 -> new, with zero slope at both ends.
        alpha = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / (overlap + 1))
        fused[i] = (1.0 - alpha) * old_remaining[i] + alpha * new_chunk[i]
    return fused


def format_vec(tensor: torch.Tensor) -> list[float]:
    return np.round(tensor.detach().cpu().numpy(), 5).tolist()


def save_debug_images(debug_dir: Path, chunk_id: int, state: torch.Tensor, base_img: torch.Tensor, wrist_img: torch.Tensor):
    debug_dir.mkdir(parents=True, exist_ok=True)
    prefix = debug_dir / f"chunk_{chunk_id:04d}"
    cv2.imwrite(str(prefix) + "_camera1_base_224.jpg", tensor_to_bgr(base_img))
    cv2.imwrite(str(prefix) + "_camera2_wrist_224.jpg", tensor_to_bgr(wrist_img))
    with open(str(prefix) + "_state.txt", "w", encoding="utf-8") as f:
        f.write(f"state: {format_vec(state)}\n")


def inference_worker(
    stop_event: threading.Event,
    requests: queue.Queue[InferenceRequest | None],
    results: queue.Queue[InferenceResult],
    step_counter: SharedStep,
    piper: C_PiperInterface_V2,
    piper_lock: threading.Lock,
    policy,
    preprocess,
    postprocess,
    task: str,
    base_camera: str,
    wrist_camera: str,
    width: int,
    height: int,
    camera_fps: int,
    image_size: int,
    center_crop: bool,
    camera_read_retries: int,
    swap_cameras: bool,
    debug_dir: Path | None,
):
    base_cap = open_camera(base_camera, width, height, camera_fps)
    wrist_cap = open_camera(wrist_camera, width, height, camera_fps)
    try:
        while not stop_event.is_set():
            req = requests.get()
            if req is None:
                break

            state = get_piper_state(piper, piper_lock)
            base_img, base_cap = read_camera_rgb_reopen(
                "base",
                base_camera,
                base_cap,
                width,
                height,
                camera_fps,
                image_size,
                center_crop,
                camera_read_retries,
            )
            wrist_img, wrist_cap = read_camera_rgb_reopen(
                "wrist",
                wrist_camera,
                wrist_cap,
                width,
                height,
                camera_fps,
                image_size,
                center_crop,
                camera_read_retries,
            )
            if swap_cameras:
                base_img, wrist_img = wrist_img, base_img
            if debug_dir is not None:
                save_debug_images(debug_dir, req.chunk_id, state, base_img, wrist_img)
            if req.chunk_id < 0:
                results.put(
                    InferenceResult(
                        chunk_id=req.chunk_id,
                        start_step=req.start_step,
                        finish_step=step_counter.get(),
                        inference_s=0.0,
                        chunk=torch.empty((0, 7), dtype=torch.float32),
                    )
                )
                continue

            t0 = time.perf_counter()
            chunk = compute_action_chunk(policy, preprocess, postprocess, state, base_img, wrist_img, task)
            inference_s = time.perf_counter() - t0
            finish_step = step_counter.get()
            results.put(
                InferenceResult(
                    chunk_id=req.chunk_id,
                    start_step=req.start_step,
                    finish_step=finish_step,
                    inference_s=inference_s,
                    chunk=chunk,
                )
            )
    except Exception as exc:
        results.put(exc)
    finally:
        base_cap.release()
        wrist_cap.release()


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a fine-tuned PI0.5 policy on Piper with async chunk inference.")
    parser.add_argument("--policy-path", default=DEFAULT_POLICY)
    parser.add_argument("--can-name", default="can0")
    parser.add_argument("--base-camera", default=BASE_CAMERA)
    parser.add_argument("--wrist-camera", default=WRIST_CAMERA)
    parser.add_argument("--swap-cameras", action="store_true")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height.")
    parser.add_argument("--image-size", type=int, default=224, help="Square image size sent to the policy.")
    parser.add_argument("--center-square-crop-before-resize", action="store_true", default=True)
    parser.add_argument("--no-center-square-crop-before-resize", dest="center_square_crop_before_resize", action="store_false")
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-read-retries", type=int, default=30)
    parser.add_argument("--camera-warmup-frames", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300, help="Number of executed control steps.")
    parser.add_argument("--replan-at-step", type=int, default=20, help="Start async inference after this many steps in a chunk.")
    parser.add_argument("--blend-steps", type=int, default=10, help="Cosine blend overlap when switching to a new chunk.")
    parser.add_argument("--action-hz", type=float, default=10.0)
    parser.add_argument("--send-hz", type=float, default=30.0)
    parser.add_argument("--speed", type=int, default=10)
    parser.add_argument("--gripper-effort", type=int, default=1200)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.05)
    parser.add_argument("--max-gripper-delta-m", type=float, default=0.02)
    parser.add_argument("--max-gripper-m", type=float, default=0.08)
    parser.add_argument("--ema-alpha", type=float, default=0.85)
    parser.add_argument("--feedback-timeout-s", type=float, default=5.0)
    parser.add_argument("--return-zero-after", action="store_true", help="Return to zero after normal execution.")
    parser.add_argument("--return-zero-timeout-s", type=float, default=30.0)
    parser.add_argument("--return-zero-speed", type=int, default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--execute", action="store_true", help="Actually send commands to Piper.")
    args = parser.parse_args()

    policy_path = Path(args.policy_path)
    if not policy_path.exists():
        raise FileNotFoundError(policy_path)
    if args.replan_at_step < 1:
        raise ValueError("--replan-at-step must be >= 1")
    if args.blend_steps < 0:
        raise ValueError("--blend-steps must be >= 0")
    if args.action_hz <= 0 or args.send_hz <= 0:
        raise ValueError("--action-hz and --send-hz must be positive")

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    piper_lock = threading.Lock()
    step_counter = SharedStep()
    stop_event = threading.Event()
    request_q: queue.Queue[InferenceRequest | None] = queue.Queue(maxsize=1)
    result_q: queue.Queue[InferenceResult] = queue.Queue()

    print(f"Policy: {policy_path}")
    print(f"Task: {args.task}")
    print(f"camera1/base path: {args.base_camera}")
    print(f"camera2/wrist path: {args.wrist_camera}")
    print(f"Image preprocessing: center_crop={args.center_square_crop_before_resize}, image_size={args.image_size}")

    print("Connecting Piper...")
    piper = C_PiperInterface_V2(args.can_name)
    piper.ConnectPort()

    worker = None
    try:
        current = wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
        print("Initial state:", format_vec(current))

        print("Loading PI0.5 policy...")
        policy, preprocess, postprocess = load_policy(policy_path, args.device)
        validate_policy_io(policy, args.image_size)

        print("Starting inference thread and opening cameras there...")
        worker = threading.Thread(
            target=inference_worker,
            name="pi05-inference",
            daemon=True,
            args=(
                stop_event,
                request_q,
                result_q,
                step_counter,
                piper,
                piper_lock,
                policy,
                preprocess,
                postprocess,
                args.task,
                args.base_camera,
                args.wrist_camera,
                args.width,
                args.height,
                args.camera_fps,
                args.image_size,
                args.center_square_crop_before_resize,
                args.camera_read_retries,
                args.swap_cameras,
                debug_dir,
            ),
        )
        worker.start()

        for _ in range(args.camera_warmup_frames):
            request_q.put(InferenceRequest(chunk_id=-1, start_step=0))
            warmup = result_q.get()
            if isinstance(warmup, Exception):
                raise warmup
            print(f"warmup chunk inference_s={warmup.inference_s:.3f}s")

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

        next_chunk_id = 0
        request_q.put(InferenceRequest(chunk_id=next_chunk_id, start_step=0))
        next_chunk_id += 1
        first = result_q.get()
        if isinstance(first, Exception):
            raise first
        action_chunk = first.chunk
        chunk_cursor = 0
        inference_in_flight = False
        previous_target = None
        last_target = current.clone()
        print(
            f"initial chunk: len={action_chunk.shape[0]} inference_s={first.inference_s:.3f}s "
            f"first={format_vec(action_chunk[0])} last={format_vec(action_chunk[-1])}"
        )

        action_interval = 1.0 / args.action_hz
        send_interval = 1.0 / args.send_hz

        for step in range(args.steps):
            step_counter.set(step)
            step_start = time.perf_counter()

            while True:
                try:
                    result = result_q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(result, Exception):
                    raise result
                delay_steps = max(0, step - result.start_step)
                skip_steps = min(delay_steps, max(0, result.chunk.shape[0] - 1))
                new_chunk = result.chunk[skip_steps:]
                old_remaining = action_chunk[chunk_cursor:] if chunk_cursor < action_chunk.shape[0] else action_chunk[:0]
                action_chunk = cosine_fuse_chunks(old_remaining, new_chunk, args.blend_steps)
                chunk_cursor = 0
                inference_in_flight = False
                print(
                    f"\nreceived chunk {result.chunk_id}: inference_s={result.inference_s:.3f}s "
                    f"ran_steps={result.finish_step - result.start_step} current_delay={delay_steps} "
                    f"skip={skip_steps} fused_len={action_chunk.shape[0]}"
                )

            if not inference_in_flight and chunk_cursor >= args.replan_at_step:
                try:
                    request_q.put_nowait(InferenceRequest(chunk_id=next_chunk_id, start_step=step))
                    print(f"\nrequest chunk {next_chunk_id} at global_step={step}, chunk_cursor={chunk_cursor}")
                    next_chunk_id += 1
                    inference_in_flight = True
                except queue.Full:
                    pass

            current = wait_for_valid_feedback(piper, piper_lock, args.feedback_timeout_s)
            if chunk_cursor < action_chunk.shape[0]:
                predicted = action_chunk[chunk_cursor]
                chunk_cursor += 1
            else:
                predicted = last_target
                print(f"\nWARNING chunk underrun at step={step}; holding last target.")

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
            last_target = target.clone()

            print(
                f"\nstep {step + 1}/{args.steps} chunk_i={chunk_cursor - 1} "
                f"inflight={inference_in_flight}"
            )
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
        stop_event.set()
        try:
            request_q.put_nowait(None)
        except queue.Full:
            pass
        if worker is not None:
            worker.join(timeout=3.0)
        piper.DisconnectPort()


if __name__ == "__main__":
    raise SystemExit(main())
