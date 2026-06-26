#!/usr/bin/env python3
import argparse
import select
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from pyAgxArm import ArmModel, AgxArmFactory, PiperFW, create_agx_arm_config


BASE_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._HD_USB_CAMERA_HD_USB_CAMERA-video-index0"
WRIST_CAMERA = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC1T353006S-video-index0"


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


def open_video_writers(root: Path, episode_idx: int, width: int, height: int, fps: int):
    preview_dir = root / "preview_videos"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {}
    for name in ("camera1", "camera2", "camera3"):
        path = preview_dir / f"episode_{episode_idx:06d}_{name}.mp4"
        writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open video writer: {path}")
        writers[name] = (writer, path)
    return writers


def write_video_frame(writers, camera_name: str, rgb_frame: np.ndarray):
    writer, _ = writers[camera_name]
    writer.write(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))


def close_video_writers(writers):
    for writer, path in writers.values():
        writer.release()
        print("Preview video:", path)


def delete_preview_videos(writers):
    if writers is None:
        return
    for _, path in writers.values():
        try:
            Path(path).unlink(missing_ok=True)
            print("Deleted preview video:", path)
        except OSError as exc:
            print(f"Could not delete preview video {path}: {exc}")


def center_square_crop(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return frame[top : top + side, left : left + side]


def read_rgb(
    cap,
    width: int,
    height: int,
    retries: int = 10,
    center_square_crop_before_resize: bool = False,
) -> np.ndarray:
    ok, frame = False, None
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None:
            break
        time.sleep(0.02)
    if not ok or frame is None:
        raise RuntimeError("Cannot read camera frame")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if center_square_crop_before_resize:
        frame = center_square_crop(frame)
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def read_rgb_reopen(
    camera,
    width: int,
    height: int,
    capture_width: int,
    capture_height: int,
    fps: int,
    retries: int,
    center_square_crop_before_resize: bool,
):
    name, path, cap = camera
    try:
        return read_rgb(
            cap,
            width,
            height,
            retries=retries,
            center_square_crop_before_resize=center_square_crop_before_resize,
        ), (name, path, cap)
    except RuntimeError:
        print(f"{name}: read failed, reopening camera: {path}")
        cap.release()
        time.sleep(0.2)
        cap = open_camera(path, capture_width, capture_height, fps)
        return read_rgb(
            cap,
            width,
            height,
            retries=retries,
            center_square_crop_before_resize=center_square_crop_before_resize,
        ), (name, path, cap)


def warmup_camera(
    camera,
    width: int,
    height: int,
    capture_width: int,
    capture_height: int,
    fps: int,
    retries: int,
    frames: int,
    center_square_crop_before_resize: bool,
):
    image = None
    for _ in range(frames):
        image, camera = read_rgb_reopen(
            camera,
            width,
            height,
            capture_width,
            capture_height,
            fps,
            retries,
            center_square_crop_before_resize,
        )
    return image, camera


def create_robot(args):
    cfg = create_agx_arm_config(
        robot=ArmModel.PIPER,
        firmeware_version=PiperFW.DEFAULT,
        interface=args.arm_interface,
        channel=args.arm_channel,
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    return robot, gripper


def gripper_state_m(gripper) -> float:
    gs = gripper.get_gripper_status()
    if gs is None:
        return 0.0
    return float(gs.msg.value)


def get_follower_state(robot, gripper) -> np.ndarray:
    ja = robot.get_joint_angles()
    joints = list(ja.msg) if ja is not None else [0.0] * 6
    return np.array([*joints, gripper_state_m(gripper)], dtype=np.float32)


def get_leader_action(robot, gripper) -> np.ndarray:
    la = robot.get_leader_joint_angles()
    joints = list(la.msg) if la is not None else [0.0] * 6
    return np.array([*joints, gripper_state_m(gripper)], dtype=np.float32)


def wait_for_valid_feedback(robot, gripper, timeout_s: float = 5.0) -> np.ndarray:
    deadline = time.perf_counter() + timeout_s
    last_state = None
    while time.perf_counter() < deadline:
        state = get_follower_state(robot, gripper)
        last_state = state
        # A real Piper pose should not stay all-zero unless the arm is exactly at zero and gripper zero.
        # This guard prevents silently recording an unusable dataset when CAN feedback is absent.
        if np.any(np.abs(state) > 1e-8):
            return state
        time.sleep(0.05)
    raise RuntimeError(
        "Piper feedback stayed all-zero. Check arm power, CAN wiring, can0 RX packets, and Piper mode. "
        f"last_state={last_state}"
    )


def wait_motion_done(robot, timeout_s: float, poll_interval_s: float = 0.1) -> bool:
    deadline = time.perf_counter() + timeout_s
    time.sleep(0.5)
    while time.perf_counter() < deadline:
        status = robot.get_arm_status()
        if status is not None and getattr(status.msg, "motion_status", None) == 0:
            return True
        time.sleep(poll_interval_s)
    return False


def return_robot_to_zero(robot, gripper, args) -> None:
    print("Returning follower arm to zero pose...", flush=True)
    robot.enable()
    robot.set_speed_percent(args.return_zero_speed)
    robot.move_j([0.0] * 6)
    try:
        gripper.move_gripper_m(args.return_zero_gripper_m, force=args.return_zero_gripper_force)
    except Exception as exc:
        print(f"Could not command gripper to zero: {exc}", flush=True)
    if wait_motion_done(robot, timeout_s=args.return_zero_timeout_s):
        print("Follower arm reached zero pose.", flush=True)
    else:
        print(f"Timed out waiting for zero pose after {args.return_zero_timeout_s:.1f}s.", flush=True)


def create_dataset(args) -> LeRobotDataset:
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
        },
        "observation.images.camera1": {
            "dtype": "image",
            "shape": (args.height, args.width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.camera2": {
            "dtype": "image",
            "shape": (args.height, args.width, 3),
            "names": ["height", "width", "channel"],
        },
        # SmolVLA base expects three camera keys. We only have two cameras, so camera3 is a duplicate of camera1.
        "observation.images.camera3": {
            "dtype": "image",
            "shape": (args.height, args.width, 3),
            "names": ["height", "width", "channel"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
        },
    }

    root = Path(args.root)
    if args.overwrite and root.exists():
        shutil.rmtree(root)

    if args.append and root.exists():
        return LeRobotDataset.resume(args.repo_id, root=root)

    if root.exists() and not args.resume:
        raise FileExistsError(f"{root} already exists. Use --resume, --overwrite, or choose another --root.")

    if args.resume:
        return LeRobotDataset.resume(args.repo_id, root=root)

    return LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=root,
        robot_type="piper",
        features=features,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=4,
        batch_encoding_size=1,
        streaming_encoding=args.streaming_encoding,
        encoder_threads=args.encoder_threads,
    )


def precise_sleep_until(next_t: float):
    remaining = next_t - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def enter_pressed() -> bool:
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0)
    except (OSError, ValueError):
        return False
    if not readable:
        return False
    sys.stdin.readline()
    return True


def is_empty_partial_dataset(root: Path) -> bool:
    if not root.exists() or not root.is_dir():
        return False
    files = [path.relative_to(root) for path in root.rglob("*") if path.is_file()]
    if not files:
        return True
    has_info = Path("meta/info.json") in files
    has_tasks = Path("meta/tasks.parquet") in files
    has_episode_meta = any(str(path).startswith("meta/episodes/") for path in files)
    has_data = any(str(path).startswith("data/") for path in files)
    has_videos = any(str(path).startswith("videos/") for path in files)
    return has_info and not has_tasks and not has_episode_meta and not has_data and not has_videos


def main() -> int:
    parser = argparse.ArgumentParser(description="Record Piper + 2 cameras into a LeRobotDataset.")
    parser.add_argument("--repo-id", default="robotgym/piper_pick_block_test")
    parser.add_argument("--root", default="/workspace/GuohaoRobot/dataset/piper_pick_block_test")
    parser.add_argument("--can-name", default="can0", help="Deprecated alias for --arm-channel when using socketcan.")
    parser.add_argument("--arm-interface", default="socketcan", choices=["agx_cando", "socketcan", "slcan"])
    parser.add_argument("--arm-channel", default="can0")
    parser.add_argument("--base-camera", default=BASE_CAMERA)
    parser.add_argument("--wrist-camera", default=WRIST_CAMERA)
    parser.add_argument("--task", default="Pick up the red block and place it into the bowl.")
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument(
        "--episode-time-s",
        type=float,
        default=10.0,
        help=(
            "Maximum recording time per episode. With --stop-on-enter, this is only a safety timeout. "
            "Set to 0 to record until Enter with no time limit."
        ),
    )
    parser.add_argument(
        "--stop-on-enter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Press Enter during recording to end the current episode before --episode-time-s.",
    )
    parser.add_argument(
        "--min-episode-time-s",
        type=float,
        default=0.0,
        help="Ignore Enter-stop requests until this many seconds have been recorded.",
    )
    parser.add_argument("--reset-time-s", type=float, default=5.0)
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Recording FPS. Defaults to 20 for new datasets; when appending/resuming, defaults to the dataset FPS.",
    )
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-read-retries", type=int, default=3)
    parser.add_argument("--camera-warmup-frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--camera-capture-width",
        type=int,
        default=None,
        help="Requested camera capture width. Defaults to --width.",
    )
    parser.add_argument(
        "--camera-capture-height",
        type=int,
        default=None,
        help="Requested camera capture height. Defaults to --height.",
    )
    parser.add_argument(
        "--center-square-crop-before-resize",
        action="store_true",
        help="Center-crop the longer camera dimension to a square before resizing to --width/--height.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Resume if ROOT exists, otherwise create a new dataset. Useful for recording one episode at a time.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--record-one",
        action="store_true",
        help="Record exactly one episode. Equivalent to --num-episodes 1.",
    )
    parser.add_argument(
        "--expected-episode-index",
        type=int,
        default=None,
        help="Refuse to record unless the next LeRobot episode index equals this value.",
    )
    parser.add_argument(
        "--ask-save",
        action="store_true",
        help="Ask whether to save or discard the episode after recording.",
    )
    parser.add_argument("--streaming-encoding", action="store_true")
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument(
        "--save-preview-videos",
        action="store_true",
        help="Also save per-episode MP4 videos under ROOT/preview_videos for human review.",
    )
    parser.add_argument(
        "--start-drag-teach",
        action="store_true",
        help="Send MotionCtrl_1(..., grag_teach_ctrl=0x01) before each episode and 0x02 after.",
    )
    parser.add_argument(
        "--return-zero-after-recording",
        action="store_true",
        help="After each saved/discarded episode, enable the follower arm and move joints to zero.",
    )
    parser.add_argument("--return-zero-speed", type=int, default=10)
    parser.add_argument("--return-zero-timeout-s", type=float, default=20.0)
    parser.add_argument("--return-zero-gripper-m", type=float, default=0.0)
    parser.add_argument("--return-zero-gripper-force", type=float, default=1.0)
    args = parser.parse_args()

    if args.fps is not None and args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.num_episodes <= 0:
        raise ValueError("--num-episodes must be positive")
    if args.episode_time_s < 0:
        raise ValueError("--episode-time-s must be non-negative")
    if args.min_episode_time_s < 0:
        raise ValueError("--min-episode-time-s must be non-negative")
    if args.episode_time_s > 0 and args.min_episode_time_s > args.episode_time_s:
        raise ValueError("--min-episode-time-s cannot be greater than --episode-time-s")
    if args.record_one:
        args.num_episodes = 1
    if sum(bool(v) for v in (args.overwrite, args.resume, args.append)) > 1:
        raise ValueError("--overwrite, --resume, and --append cannot be used together")
    if args.arm_interface == "socketcan" and args.arm_channel == "can0" and args.can_name != "can0":
        args.arm_channel = args.can_name
    if args.camera_capture_width is None:
        args.camera_capture_width = args.width
    if args.camera_capture_height is None:
        args.camera_capture_height = args.height
    if args.center_square_crop_before_resize and args.width != args.height:
        raise ValueError("--center-square-crop-before-resize requires square output: set --width and --height equal")
    if args.return_zero_speed <= 0 or args.return_zero_speed > 100:
        raise ValueError("--return-zero-speed must be in [1, 100]")
    if args.return_zero_timeout_s <= 0:
        raise ValueError("--return-zero-timeout-s must be positive")

    print(f"Opening dataset: repo_id={args.repo_id}, root={args.root}", flush=True)
    root = Path(args.root)
    if args.append and is_empty_partial_dataset(root):
        print(f"Found empty partial dataset at {root}; rebuilding it before recording.", flush=True)
        shutil.rmtree(root)
        args.append = False

    using_existing_dataset = (args.append or args.resume) and root.exists()
    if args.fps is None and not using_existing_dataset:
        args.fps = 20

    dataset = create_dataset(args)
    if args.fps is None:
        args.fps = dataset.meta.fps
        print(f"Using existing dataset FPS: {args.fps}", flush=True)
    elif dataset.meta.fps != args.fps:
        raise RuntimeError(
            f"Dataset FPS is {dataset.meta.fps}, but --fps={args.fps}. "
            "Use the dataset FPS when appending/resuming, or create a new dataset."
        )
    if args.expected_episode_index is not None and dataset.meta.total_episodes != args.expected_episode_index:
        raise RuntimeError(
            f"Next episode index is {dataset.meta.total_episodes}, "
            f"but --expected-episode-index={args.expected_episode_index}. "
            "Check --root/--repo-id or use the correct episode number."
        )

    print(f"Connecting Piper with pyAgxArm: interface={args.arm_interface}, channel={args.arm_channel}...", flush=True)
    robot, gripper = create_robot(args)
    print(f"Opening base camera: {args.base_camera}", flush=True)
    base_camera = (
        "camera1/base",
        args.base_camera,
        open_camera(args.base_camera, args.camera_capture_width, args.camera_capture_height, args.camera_fps),
    )
    print(f"Opening wrist camera: {args.wrist_camera}", flush=True)
    wrist_camera = (
        "camera2/wrist",
        args.wrist_camera,
        open_camera(args.wrist_camera, args.camera_capture_width, args.camera_capture_height, args.camera_fps),
    )

    interval = 1.0 / args.fps

    try:
        print("Waiting for valid Piper feedback...", flush=True)
        first_state = wait_for_valid_feedback(robot, gripper)
        print("Initial state:", first_state)
        print(f"Existing saved episodes: {dataset.meta.total_episodes}")

        for episode_idx in range(args.num_episodes):
            actual_episode_idx = dataset.meta.total_episodes
            if args.expected_episode_index is not None:
                expected = args.expected_episode_index + episode_idx
                if actual_episode_idx != expected:
                    raise RuntimeError(f"Next episode index is {actual_episode_idx}, expected {expected}.")

            print(f"\nEpisode {episode_idx + 1}/{args.num_episodes} -> LeRobot episode_index={actual_episode_idx}")
            print("Put the robot/object at the initial position.")
            input("Press Enter to start recording this episode...")
            print("Warming up cameras...")
            _, base_camera = warmup_camera(
                base_camera,
                args.width,
                args.height,
                args.camera_capture_width,
                args.camera_capture_height,
                args.camera_fps,
                args.camera_read_retries,
                args.camera_warmup_frames,
                args.center_square_crop_before_resize,
            )
            _, wrist_camera = warmup_camera(
                wrist_camera,
                args.width,
                args.height,
                args.camera_capture_width,
                args.camera_capture_height,
                args.camera_fps,
                args.camera_read_retries,
                args.camera_warmup_frames,
                args.center_square_crop_before_resize,
            )

            if args.start_drag_teach:
                print("--start-drag-teach is only supported by the legacy piper_sdk path and is ignored with pyAgxArm.")

            writers = (
                open_video_writers(Path(args.root), actual_episode_idx, args.width, args.height, args.fps)
                if args.save_preview_videos
                else None
            )
            start_t = time.perf_counter()
            next_t = start_t
            frame_count = 0
            episode_states = []
            episode_actions = []
            stop_on_enter = args.stop_on_enter and sys.stdin.isatty()
            stop_requested = False
            stop_pending_reported = False
            if args.stop_on_enter and not stop_on_enter:
                print("stdin is not interactive; recording will stop at --episode-time-s.")
                if args.episode_time_s == 0:
                    raise RuntimeError("--episode-time-s 0 requires an interactive terminal for Enter-stop recording.")
            if stop_on_enter:
                max_text = "no time limit" if args.episode_time_s == 0 else f"max {args.episode_time_s:.1f}s"
                print(
                    "Recording... Press Enter to stop this episode "
                    f"({max_text}, min {args.min_episode_time_s:.1f}s)."
                )
            else:
                print(f"Recording fixed duration: {args.episode_time_s:.1f}s.")
            try:
                stop_reason = "max duration reached"
                while True:
                    elapsed_s = time.perf_counter() - start_t
                    if args.episode_time_s > 0 and elapsed_s >= args.episode_time_s:
                        stop_reason = "max duration reached"
                        break
                    if stop_requested and elapsed_s >= args.min_episode_time_s:
                        stop_reason = "Enter pressed"
                        break
                    if stop_on_enter and enter_pressed():
                        stop_requested = True
                        if elapsed_s >= args.min_episode_time_s:
                            stop_reason = "Enter pressed"
                            break
                        if not stop_pending_reported:
                            print(
                                "Enter received before minimum duration; "
                                f"continuing until {args.min_episode_time_s:.1f}s."
                            )
                            stop_pending_reported = True

                    state = get_follower_state(robot, gripper)
                    episode_states.append(state)
                    base_img, base_camera = read_rgb_reopen(
                        base_camera,
                        args.width,
                        args.height,
                        args.camera_capture_width,
                        args.camera_capture_height,
                        args.camera_fps,
                        args.camera_read_retries,
                        args.center_square_crop_before_resize,
                    )
                    wrist_img, wrist_camera = read_rgb_reopen(
                        wrist_camera,
                        args.width,
                        args.height,
                        args.camera_capture_width,
                        args.camera_capture_height,
                        args.camera_fps,
                        args.camera_read_retries,
                        args.center_square_crop_before_resize,
                    )

                    if writers is not None:
                        write_video_frame(writers, "camera1", base_img)
                        write_video_frame(writers, "camera2", wrist_img)
                        write_video_frame(writers, "camera3", base_img)

                    # The action is the leader arm command frame, kept in the same 7D units as observation.state:
                    # joints in radians, gripper opening in meters.
                    action = get_leader_action(robot, gripper)
                    episode_actions.append(action)

                    dataset.add_frame(
                        {
                            "observation.state": state,
                            "observation.images.camera1": base_img,
                            "observation.images.camera2": wrist_img,
                            "observation.images.camera3": base_img,
                            "action": action,
                            "task": args.task,
                        }
                    )
                    frame_count += 1
                    next_t += interval
                    precise_sleep_until(next_t)
                print(f"Stopped recording: {stop_reason}.")
            finally:
                if writers is not None:
                    close_video_writers(writers)

            if args.start_drag_teach:
                pass

            print(f"Saving episode with {frame_count} frames...")
            if episode_states:
                stacked = np.stack(episode_states)
                print("State min:", stacked.min(axis=0))
                print("State max:", stacked.max(axis=0))
            if episode_actions:
                stacked_actions = np.stack(episode_actions)
                print("Action min:", stacked_actions.min(axis=0))
                print("Action max:", stacked_actions.max(axis=0))
                if np.all(np.abs(stacked_actions[:, :6]) < 1e-8):
                    print(
                        "WARNING: leader joint actions stayed all-zero. "
                        "Check leader arm power/config and 0x155-0x157 traffic before training."
                    )
            should_save = True
            if args.ask_save:
                answer = input("Save this episode? [y/N] ").strip().lower()
                should_save = answer in ("y", "yes")

            if should_save:
                dataset.save_episode()
                print(f"Saved LeRobot episode_index={actual_episode_idx}")
            else:
                dataset.clear_episode_buffer(delete_images=True)
                delete_preview_videos(writers)
                print(f"Discarded LeRobot episode_index={actual_episode_idx}")

            if args.return_zero_after_recording:
                return_robot_to_zero(robot, gripper, args)

            if episode_idx + 1 < args.num_episodes:
                print(f"Reset time: {args.reset_time_s}s")
                time.sleep(args.reset_time_s)

        print(f"\nDone. Dataset root: {dataset.root}")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. Current unsaved episode buffer will be discarded.")
        return 130
    finally:
        if args.start_drag_teach:
            try:
                pass
            except Exception:
                pass
        base_camera[2].release()
        wrist_camera[2].release()
        robot.disconnect()
        dataset.finalize()


if __name__ == "__main__":
    raise SystemExit(main())
