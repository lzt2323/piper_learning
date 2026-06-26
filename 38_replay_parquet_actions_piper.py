#!/usr/bin/env python3
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from piper_sdk import C_PiperInterface_V2


DEFAULT_PARQUET = "/data/test/dataset/feed_old_people/data/chunk-000/file-017.parquet"
JOINT_FACTOR = 1000 * 180 / math.pi


def rad_to_sdk(value: float) -> int:
    return round(value * JOINT_FACTOR)


def gripper_m_to_sdk(value_m: float) -> int:
    return round(value_m * 1_000_000)


def get_joint_state_rad(piper: C_PiperInterface_V2) -> torch.Tensor:
    msg = piper.GetArmJointMsgs().joint_state
    joints_deg = [
        msg.joint_1 * 1e-3,
        msg.joint_2 * 1e-3,
        msg.joint_3 * 1e-3,
        msg.joint_4 * 1e-3,
        msg.joint_5 * 1e-3,
        msg.joint_6 * 1e-3,
    ]
    return torch.tensor([value * math.pi / 180.0 for value in joints_deg], dtype=torch.float32)


def get_gripper_state_m(piper: C_PiperInterface_V2) -> torch.Tensor:
    gripper = piper.GetArmGripperMsgs().gripper_state
    return torch.tensor([gripper.grippers_angle * 1e-6], dtype=torch.float32)


def get_piper_state_7d(piper: C_PiperInterface_V2) -> torch.Tensor:
    return torch.cat([get_joint_state_rad(piper), get_gripper_state_m(piper)])


def wait_for_feedback(piper: C_PiperInterface_V2, timeout_s: float = 5.0) -> torch.Tensor:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        state = get_piper_state_7d(piper)
        last = state
        if torch.any(state.abs() > 1e-8):
            return state
        time.sleep(0.05)
    raise RuntimeError(f"Piper feedback stayed all-zero. Refusing to replay. last={last}")


def send_action(piper: C_PiperInterface_V2, target: torch.Tensor, speed: int, gripper_effort: int) -> None:
    joints = [rad_to_sdk(float(value)) for value in target[:6]]
    gripper = gripper_m_to_sdk(float(target[6]))
    piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
    piper.JointCtrl(*joints)
    piper.GripperCtrl(abs(gripper), gripper_effort, 0x01, 0)


def init_gripper(piper: C_PiperInterface_V2, gripper_effort: int) -> None:
    piper.GripperCtrl(0, gripper_effort, 0x03, 0x00)
    time.sleep(0.2)
    piper.GripperCtrl(0, gripper_effort, 0x02, 0x00)
    time.sleep(0.2)
    piper.GripperCtrl(0, gripper_effort, 0x01, 0x00)
    time.sleep(0.2)


def hold_action(
    piper: C_PiperInterface_V2,
    target: torch.Tensor,
    duration_s: float,
    send_interval: float,
    speed: int,
    gripper_effort: int,
) -> None:
    deadline = time.time() + duration_s
    while time.time() < deadline:
        send_action(piper, target, speed, gripper_effort)
        time.sleep(send_interval)


def limited_next_target(
    previous: torch.Tensor,
    raw_target: torch.Tensor,
    max_joint_step_rad: float,
    max_gripper_step_m: float,
) -> torch.Tensor:
    target = raw_target.clone()
    joint_delta = torch.clamp(
        raw_target[:6] - previous[:6],
        min=-max_joint_step_rad,
        max=max_joint_step_rad,
    )
    gripper_delta = torch.clamp(
        raw_target[6:7] - previous[6:7],
        min=-max_gripper_step_m,
        max=max_gripper_step_m,
    )
    target[:6] = previous[:6] + joint_delta
    target[6:7] = previous[6:7] + gripper_delta
    return target


def move_limited(
    piper: C_PiperInterface_V2,
    start: torch.Tensor,
    target: torch.Tensor,
    action_interval: float,
    send_interval: float,
    speed: int,
    gripper_effort: int,
    max_joint_step_rad: float,
    max_gripper_step_m: float,
    timeout_s: float,
    tolerance_rad: float,
    tolerance_gripper_m: float,
) -> torch.Tensor:
    previous = start.clone()
    deadline = time.time() + timeout_s
    last_feedback = start.clone()
    while time.time() < deadline:
        step_start = time.perf_counter()
        limited = limited_next_target(previous, target, max_joint_step_rad, max_gripper_step_m)
        step_end = step_start + action_interval
        while True:
            send_action(piper, limited, speed, gripper_effort)
            remaining = step_end - time.perf_counter()
            if remaining <= 0:
                break
            time.sleep(min(send_interval, remaining))
        previous = limited
        try:
            last_feedback = get_piper_state_7d(piper)
            joint_err = torch.max(torch.abs(target[:6] - last_feedback[:6]))
            gripper_err = torch.max(torch.abs(target[6:7] - last_feedback[6:7]))
            if joint_err <= tolerance_rad and gripper_err <= tolerance_gripper_m:
                return last_feedback
        except Exception:
            pass
    raise RuntimeError(
        "Timed out moving to target. "
        f"joint_err={float(torch.max(torch.abs(target[:6] - last_feedback[:6]))):.4f} rad, "
        f"gripper_err={float(torch.max(torch.abs(target[6:7] - last_feedback[6:7]))):.4f} m"
    )


def load_actions(
    parquet_path: Path,
    start: int,
    max_frames: int,
    source_column: str,
) -> tuple[torch.Tensor, pd.DataFrame]:
    df = pd.read_parquet(parquet_path)
    if source_column not in df.columns:
        raise KeyError(f"{parquet_path} has no {source_column!r} column")
    if start < 0 or start >= len(df):
        raise ValueError(f"--start must be in [0, {len(df) - 1}]")
    end = len(df) if max_frames <= 0 else min(len(df), start + max_frames)
    df = df.iloc[start:end].reset_index(drop=True)
    actions = torch.as_tensor(np.stack(df[source_column].to_numpy()).astype(np.float32), dtype=torch.float32)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"Expected {source_column} shape (N,7), got {tuple(actions.shape)}")
    if torch.all(actions.abs().sum(dim=1) < 1e-8):
        raise RuntimeError(f"All {source_column} values are zero. Refusing to replay.")
    return actions, df


def format_vec(tensor: torch.Tensor) -> list[float]:
    return np.round(tensor.detach().cpu().numpy(), 5).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay action trajectory from one LeRobot parquet file on Piper.")
    parser.add_argument("--parquet", default=DEFAULT_PARQUET)
    parser.add_argument("--can-name", default="can0")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means replay all remaining frames.")
    parser.add_argument(
        "--use-state-as-action",
        action="store_true",
        help="Replay observation.state instead of action. Useful for checking the recorded follower trajectory.",
    )
    parser.add_argument("--speed", type=int, default=5)
    parser.add_argument("--gripper-effort", type=int, default=1000)
    parser.add_argument("--send-hz", type=float, default=60.0)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.03)
    parser.add_argument("--max-gripper-step-m", type=float, default=0.02)
    parser.add_argument("--start-tolerance-rad", type=float, default=0.15)
    parser.add_argument("--allow-start-mismatch", action="store_true")
    parser.add_argument("--move-to-start", action="store_true")
    parser.add_argument("--move-to-start-speed", type=int, default=None)
    parser.add_argument("--move-to-start-timeout-s", type=float, default=25.0)
    parser.add_argument("--move-to-start-tolerance-rad", type=float, default=0.03)
    parser.add_argument("--move-to-start-tolerance-gripper-m", type=float, default=0.005)
    parser.add_argument("--settle-time-s", type=float, default=0.5)
    parser.add_argument(
        "--finish-behavior",
        choices=["disable", "keep-enabled", "return-start-disable", "return-zero-keep-enabled", "return-zero-disable"],
        default="disable",
    )
    parser.add_argument("--return-speed", type=int, default=None)
    parser.add_argument("--return-zero-gripper-m", type=float, default=0.0)
    parser.add_argument("--return-zero-timeout-s", type=float, default=25.0)
    parser.add_argument("--return-zero-tolerance-rad", type=float, default=0.04)
    parser.add_argument("--return-zero-tolerance-gripper-m", type=float, default=0.005)
    parser.add_argument("--feedback-timeout-s", type=float, default=5.0)
    parser.add_argument("--progress-log-every", type=int, default=30)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.send_hz <= 0:
        raise ValueError("--send-hz must be positive")
    if args.max_joint_step_rad <= 0:
        raise ValueError("--max-joint-step-rad must be positive")
    if args.max_gripper_step_m <= 0:
        raise ValueError("--max-gripper-step-m must be positive")

    parquet_path = Path(args.parquet)
    source_column = "observation.state" if args.use_state_as_action else "action"
    actions, df = load_actions(parquet_path, args.start, args.max_frames, source_column)
    episode = int(df["episode_index"].iloc[0]) if "episode_index" in df.columns else None

    print(f"Parquet: {parquet_path}")
    print(f"Replay source: {source_column}")
    print(f"episode_index={episode} start={args.start} frames={len(actions)} fps={args.fps}")
    print("target min:", format_vec(actions.min(dim=0).values))
    print("target max:", format_vec(actions.max(dim=0).values))
    print("first target:", format_vec(actions[0]))
    print("last target:", format_vec(actions[-1]))
    print("duration_s:", round(len(actions) / args.fps, 3))

    if not args.execute:
        print("\nDry-run only. Add --execute to send actions to Piper.")
        return 0

    action_interval = 1.0 / args.fps
    send_interval = 1.0 / args.send_hz

    piper = C_PiperInterface_V2(args.can_name)
    piper.ConnectPort()
    try:
        print("Waiting for current Piper feedback...")
        current = wait_for_feedback(piper, args.feedback_timeout_s)
        print("current:", format_vec(current))
        start_delta = actions[0, :6] - current[:6]
        print("start delta joint(rad):", format_vec(start_delta))
        if (
            not args.move_to_start
            and not args.allow_start_mismatch
            and torch.any(start_delta.abs() > args.start_tolerance_rad)
        ):
            raise RuntimeError(
                "Current pose is too far from replay start. "
                "Use --move-to-start, manually move to start, or use --allow-start-mismatch after checking safety. "
                f"max_abs_delta={float(start_delta.abs().max()):.4f} rad"
            )

        print("Enabling Piper...")
        while not piper.EnablePiper():
            time.sleep(0.01)
        init_gripper(piper, args.gripper_effort)

        previous = current.clone()
        previous[6] = actions[0, 6]
        if args.move_to_start:
            move_speed = args.move_to_start_speed if args.move_to_start_speed is not None else min(args.speed, 20)
            print(f"Moving to first action before replay, speed={move_speed}")
            previous = move_limited(
                piper=piper,
                start=previous,
                target=actions[0],
                action_interval=action_interval,
                send_interval=send_interval,
                speed=move_speed,
                gripper_effort=args.gripper_effort,
                max_joint_step_rad=args.max_joint_step_rad,
                max_gripper_step_m=args.max_gripper_step_m,
                timeout_s=args.move_to_start_timeout_s,
                tolerance_rad=args.move_to_start_tolerance_rad,
                tolerance_gripper_m=args.move_to_start_tolerance_gripper_m,
            )
            if args.settle_time_s > 0:
                print(f"Settling at start for {args.settle_time_s:.2f}s")
                hold_action(piper, actions[0], args.settle_time_s, send_interval, move_speed, args.gripper_effort)

        print("Replaying action trajectory. Ctrl+C to stop and disable.")
        max_limiter_error = torch.zeros(7, dtype=torch.float32)
        replay_start = time.perf_counter()
        for frame_idx, raw_action in enumerate(actions):
            step_start = time.perf_counter()
            limited = limited_next_target(
                previous,
                raw_action,
                max_joint_step_rad=args.max_joint_step_rad,
                max_gripper_step_m=args.max_gripper_step_m,
            )
            step_end = replay_start + (frame_idx + 1) * action_interval
            while True:
                send_action(piper, limited, args.speed, args.gripper_effort)
                remaining = min(step_end, step_start + action_interval) - time.perf_counter()
                if remaining <= 0:
                    break
                time.sleep(min(send_interval, remaining))
            max_limiter_error = torch.maximum(max_limiter_error, torch.abs(raw_action - limited))
            previous = limited
            if args.progress_log_every > 0 and (
                frame_idx % args.progress_log_every == 0 or frame_idx == len(actions) - 1
            ):
                print(
                    f"frame {frame_idx + 1}/{len(actions)} "
                    f"raw={format_vec(raw_action)} limited={format_vec(limited)} "
                    f"limiter_max_joint={float(torch.max(torch.abs(raw_action[:6] - limited[:6]))):.5f}"
                )

        elapsed = time.perf_counter() - replay_start
        print(f"Replay finished in {elapsed:.2f}s")
        print("last limited target:", format_vec(previous))
        print("last raw action:", format_vec(actions[-1]))
        print("max limiter error:", format_vec(max_limiter_error))
        if args.settle_time_s > 0:
            print(f"Holding final target for {args.settle_time_s:.2f}s")
            hold_action(piper, previous, args.settle_time_s, send_interval, args.speed, args.gripper_effort)

        if args.finish_behavior == "return-start-disable":
            return_speed = args.return_speed if args.return_speed is not None else args.speed
            print("Returning to first action before disabling.")
            move_limited(
                piper=piper,
                start=previous,
                target=actions[0],
                action_interval=action_interval,
                send_interval=send_interval,
                speed=return_speed,
                gripper_effort=args.gripper_effort,
                max_joint_step_rad=args.max_joint_step_rad,
                max_gripper_step_m=args.max_gripper_step_m,
                timeout_s=args.move_to_start_timeout_s,
                tolerance_rad=args.move_to_start_tolerance_rad,
                tolerance_gripper_m=args.move_to_start_tolerance_gripper_m,
            )
            piper.DisablePiper()
        elif args.finish_behavior in {"return-zero-keep-enabled", "return-zero-disable"}:
            return_speed = args.return_speed if args.return_speed is not None else min(args.speed, 20)
            zero = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.return_zero_gripper_m], dtype=torch.float32)
            print(f"Returning to zero target, speed={return_speed}")
            move_limited(
                piper=piper,
                start=previous,
                target=zero,
                action_interval=action_interval,
                send_interval=send_interval,
                speed=return_speed,
                gripper_effort=args.gripper_effort,
                max_joint_step_rad=args.max_joint_step_rad,
                max_gripper_step_m=args.max_gripper_step_m,
                timeout_s=args.return_zero_timeout_s,
                tolerance_rad=args.return_zero_tolerance_rad,
                tolerance_gripper_m=args.return_zero_tolerance_gripper_m,
            )
            if args.finish_behavior == "return-zero-disable":
                piper.DisablePiper()
            else:
                print("Leaving Piper enabled at zero pose.")
        elif args.finish_behavior == "keep-enabled":
            print("Leaving Piper enabled.")
        else:
            print("Disabling Piper.")
            piper.DisablePiper()

        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. Disabling Piper.")
        piper.DisablePiper()
        return 130
    finally:
        piper.DisconnectPort()


if __name__ == "__main__":
    raise SystemExit(main())
