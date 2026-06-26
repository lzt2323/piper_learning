#!/usr/bin/env python3
import argparse
import subprocess
import time

from piper_sdk import C_PiperInterface_V2


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def reset_can(can_name: str, bitrate: int) -> None:
    run_cmd(["ip", "link", "set", can_name, "down"])
    run_cmd(["ip", "link", "set", can_name, "type", "can", "bitrate", str(bitrate)])
    run_cmd(["ip", "link", "set", can_name, "up"])


def try_call(label: str, fn, *args):
    print(label)
    try:
        result = fn(*args)
        if result is not None:
            print("  result:", result)
    except Exception as exc:
        print(f"  failed: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Soft-recover a Piper arm after inference without unplugging power.")
    parser.add_argument("--can-name", default="can0")
    parser.add_argument("--can-bitrate", type=int, default=1000000)
    parser.add_argument("--reset-can", action="store_true", help="Bring can0 down/up before sending recovery commands.")
    parser.add_argument("--enable", action="store_true", help="Enable Piper after recovery.")
    parser.add_argument("--disable", action="store_true", help="Leave Piper disabled after recovery.")
    parser.add_argument("--speed", type=int, default=10, help="Speed percentage when switching back to CAN MOVE_J.")
    parser.add_argument("--sleep-s", type=float, default=0.2)
    args = parser.parse_args()

    if args.enable and args.disable:
        raise ValueError("--enable and --disable cannot be used together")
    if args.speed <= 0 or args.speed > 100:
        raise ValueError("--speed must be in [1, 100]")

    if args.reset_can:
        reset_can(args.can_name, args.can_bitrate)
        time.sleep(args.sleep_s)

    piper = C_PiperInterface_V2(args.can_name)
    piper.ConnectPort(can_init=False, piper_init=True, start_thread=True)
    time.sleep(args.sleep_s)

    try:
        # Recover from emergency stop, cancel trajectory/teach states, then re-enter a known control mode.
        try_call("Recover emergency stop", piper.MotionCtrl_1, 0x02, 0x00, 0x00)
        time.sleep(args.sleep_s)
        try_call("Terminate current trajectory", piper.MotionCtrl_1, 0x00, 0x06, 0x00)
        time.sleep(args.sleep_s)
        try_call("Clear current trajectory", piper.MotionCtrl_1, 0x00, 0x03, 0x00)
        time.sleep(args.sleep_s)
        try_call("Clear all trajectories", piper.MotionCtrl_1, 0x00, 0x04, 0x00)
        time.sleep(args.sleep_s)
        try_call("Exit drag teach mode", piper.MotionCtrl_1, 0x00, 0x00, 0x02)
        time.sleep(args.sleep_s)

        try_call("Switch to standby", piper.MotionCtrl_2, 0x00, 0x00, 0, 0x00)
        time.sleep(args.sleep_s)

        # if args.disable:
        #     try_call("Disable gripper", piper.GripperCtrl, 0, 0, 0x00, 0x00)
        #     time.sleep(args.sleep_s)
        #     try_call("Disable Piper", piper.DisablePiper)
        # elif args.enable:
        #     try_call("Enable gripper / clear gripper error", piper.GripperCtrl, 0, 1000, 0x03, 0x00)
        #     time.sleep(args.sleep_s)
        #     print("Enable Piper")
        #     deadline = time.time() + 5.0
        #     while time.time() < deadline:
        #         if piper.EnablePiper():
        #             break
        #         time.sleep(0.05)
        #     time.sleep(args.sleep_s)
        #     try_call("Switch to CAN MOVE_J", piper.MotionCtrl_2, 0x01, 0x01, args.speed, 0x00)
        # else:
        #     print("Leaving arm in standby. Add --enable to enable it or --disable to keep it disabled.")

        joint = piper.GetArmJointMsgs().joint_state
        grip = piper.GetArmGripperMsgs().gripper_state
        status = piper.GetArmStatus()
        print("Joint raw:", joint)
        print("Gripper raw:", grip)
        print("Status:", status)
    finally:
        piper.DisconnectPort()

    print("Soft reboot/recover sequence finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
