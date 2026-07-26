# This script will move the the fingers with order automatically
import os
import sys
import time
import termios
import tty

import numpy as np

from ruka_hand.control.hand import *
from ruka_hand.utils.file_ops import get_repo_root
from ruka_hand.utils.trajectory import move_to_pos


def get_key():
    """Capture a single key press (including arrow escape sequences)."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            # likely an escape sequence; read the next two chars
            ch += sys.stdin.read(2)
        elif ch == "\x03":
            # raw mode disables SIGINT generation, so Ctrl+C must be handled manually
            raise KeyboardInterrupt
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class HandCalibrator:
    def __init__(
        self,
        data_save_dir,
        hand_type,
        curr_lim=50,
        testing=False,
        motor_ids: list[int] = None,
    ):
        self.hand = Hand(hand_type)
        self.curr_lim = curr_lim
        self.testing = testing
        # Defaults to every motor actually wired up on this hand (see
        # Hand.motors / ACTIVE_MOTOR_IDS), so there's one source of truth.
        self.motor_ids = motor_ids if motor_ids is not None else self.hand.motors
        self.data_save_dir = data_save_dir  # directory only

        # Position the hand was in before calibration touched anything, so
        # we can return to it (instead of just cutting torque wherever
        # calibration happened to leave the fingers).
        self.start_pos = np.array(self.hand.read_pos())

        # Save paths
        self.curled_path = os.path.join(
            self.data_save_dir, f"{hand_type}_curl_limits.npy"
        )
        self.tension_path = os.path.join(
            self.data_save_dir, f"{hand_type}_tension_limits.npy"
        )

    def find_bound(self, motor_id):
        # Add cases for specific motors here
        t = 2
        if self.testing:
            print("------------ MOTOR ", motor_id, " ------------")
        if self.hand.hand_type == "right":
            start_pos = 100
            f = 1
        elif self.hand.hand_type == "left":
            start_pos = 4000
            f = -1
        l_bound = 100
        u_bound = 4000
        idx = self.hand.motor_idx[motor_id]
        pos = np.array([start_pos] * len(self.hand.motors))
        cur = 1000000
        while abs(u_bound - l_bound) > 10 or f * cur > self.curr_lim:
            com_pos = (u_bound + l_bound) // 2 - 1
            pos[idx] = com_pos
            self.hand.set_pos(pos)
            time.sleep(t)
            cur = self.hand.read_single_cur(motor_id)
            pres_pos = self.hand.read_pos()[idx]
            if self.testing:
                print(u_bound, "    ", l_bound, "         ", com_pos, "         ", pres_pos)
                print(cur)
            if f * cur < self.curr_lim:
                if self.hand.hand_type == "right":
                    l_bound = pres_pos + 1
                    u_bound -= 1
                else:
                    u_bound = pres_pos - 1
                    l_bound += 1
            else:
                if self.hand.hand_type == "right":
                    u_bound = pres_pos + 1
                else:
                    l_bound = pres_pos - 1
        return pres_pos

    def prompt_seed(self, motor_id: int, label: str, saved_value: int) -> int:
        """Ask, for one motor, whether to start its calibration pass from its
        saved value or from 0. Run per motor ID, before that motor is moved,
        so a single mechanically-reset motor (e.g. a re-strung tendon) can be
        re-zeroed without discarding good calibration on the rest of the hand.
        """
        while True:
            choice = (
                input(
                    f"[Motor {motor_id}] saved {label} value = {saved_value}. "
                    "Use saved value or reset to 0? [s = saved / 0 = zero] (default s): "
                )
                .strip()
                .lower()
            )
            if choice in ("", "s", "saved"):
                return saved_value
            if choice in ("0", "z", "zero"):
                return 0
            print("Please enter 's' or '0'.")

    def find_curled(self):
        # Full ID space: slot mid-1 holds motor mid's value; unused motors
        # (e.g. 4-6) are left as 0 placeholders.
        curled = np.zeros(NUM_MOTOR_SLOTS, dtype=int)
        for mid in self.motor_ids:
            curled[mid - 1] = int(self.find_bound(mid))
        return curled

    def estimate_tensioned_from_curled(self, curled):
        """Approximate tensioned bounds first (previous method)."""
        # Keep your existing fixed-range estimate (1100) and respect left/right direction
        f = 1 if self.hand.hand_type == "right" else -1
        return np.array([int(x - f * 1100) for x in curled], dtype=int)

    def interactive_refine_tensioned(self, tensioned_init: np.ndarray[int], step=10):
        """
        Iterate through motors; arrows adjust ±step; Enter confirms & advances.
        Up/Right arrows: +step, Down/Left arrows: -step relative to servo direction.
        """
        print("Current calibration array: " + str(tensioned_init))

        # Leave every motor at its current live position until it's this
        # motor's turn - only the motor actually being calibrated gets
        # moved, so we never jerk the rest of the hand around.
        current_pos = np.array(self.hand.read_pos())
        pos = current_pos.copy()

        # Full ID-space output: slot mid-1 holds motor mid's value; unused
        # motors (e.g. 4-6) are left as 0 placeholders.
        tensioned = tensioned_init.copy()

        # Direction factor: moves in the "open/tension" direction
        f = 1 if self.hand.hand_type == "right" else -1

        print("\n--- Tensioned Calibration ---")
        print("Use ↑/→ to increase, ↓/← to decrease (±10). Press Enter to confirm motor.\n")

        for mid in self.motor_ids:
            idx = self.hand.motor_idx[mid]
            # Ask before touching this motor: reuse its saved tensioned
            # value, or reset it to 0 (e.g. after a mechanical fix that
            # invalidated the old calibration for just this motor).
            start_val = self.prompt_seed(mid, "tensioned", int(tensioned[mid - 1]))
            tensioned[mid - 1] = start_val
            pos[idx] = start_val
            self.hand.set_pos(pos)
            time.sleep(0.2)

            while True:
                print(f"[Motor {mid}] Current candidate: {pos[idx]}")
                print("Adjust with arrows, Enter to save, 'q' to abort this motor.")

                k = get_key()

                if k in ("\r", "\n"):  # Enter confirms
                    tensioned[mid - 1] = int(pos[idx])
                    print(f"Saved Motor {mid} tensioned = {tensioned[mid - 1]}\n")
                    break
                elif k in ("\x1b[A", "\x1b[C"):  # Up or Right arrow
                    pos[idx] = max(min(pos[idx] + step * f, 4090), 10)
                    print(pos)
                    self.hand.set_pos(pos)
                elif k in ("\x1b[B", "\x1b[D"):  # Down or Left arrow
                    pos[idx] = max(min(pos[idx] - step * f, 4090), 0)
                    print(pos)
                    self.hand.set_pos(pos)
                elif k.lower() == "q":
                    print(f"Aborted adjustments for Motor {mid}; keeping {tensioned[mid - 1]}\n")
                    break
                else:
                    # ignore other keys
                    pass

        print("Final tensioned array:\n", tensioned)
        return tensioned
    

    def interactive_refine_curled(self, curled_init: np.ndarray[int], step=10):
        """
        Iterate through motors; arrows adjust raw motor position by step.
        Enter confirms & advances.
        """
        print("Current calibration array: " + str(curled_init))

        # Compact working array (one slot per motor actually wired up) - this
        # is what actually gets sent to the hardware via hand.set_pos().
        # Other motors stay at their live position while we tune one at a
        # time, and it's also the relax target once a motor is confirmed.
        current_pos = np.array(self.hand.read_pos())
        pos = current_pos.copy()
        default_pos = current_pos.copy()

        # Full ID-space output: slot mid-1 holds motor mid's value. Motors
        # that already have a known value from curled_init keep it; the
        # rest stay 0 until they're actually calibrated.
        curled = curled_init.copy()

        print("\n--- Curl Calibration ---")
        print("Use arrows to adjust raw motor position (±10). Press Enter to confirm motor.")
        print("Stop increasing as soon as the finger looks correctly curled.\n")

        for mid in self.motor_ids:
            idx = self.hand.motor_idx[mid]
            # Ask before touching this motor: reuse its saved curled value,
            # or reset it to 0 (e.g. after a mechanical fix that invalidated
            # the old calibration for just this motor).
            start_val = self.prompt_seed(mid, "curl", int(curled[mid - 1]))
            curled[mid - 1] = start_val
            pos[idx] = start_val
            self.hand.set_pos(pos)

            time.sleep(0.2)

            while True:
                print(f"[Motor {mid}] Current candidate: {pos[idx]}")
                print("Up/Right: +step, Down/Left: -step, Enter to save, 'q' to keep current.")

                k = get_key()

                if k in ("\r", "\n"):
                    curled[mid - 1] = int(pos[idx])
                    print(f"Saved Motor {mid} curled = {curled[mid - 1]}\n")
                    break
                elif k in ("\x1b[A", "\x1b[C"):
                    pos[idx] = max(min(pos[idx] + step, 4090), 10)
                    self.hand.set_pos(pos)
                elif k in ("\x1b[B", "\x1b[D"):
                    pos[idx] = max(min(pos[idx] - step, 4090), 10)
                    self.hand.set_pos(pos)
                elif k.lower() == "q":
                    curled[mid - 1] = int(pos[idx])
                    print(f"Keeping Motor {mid} curled = {curled[mid - 1]}\n")
                    break
                else:
                    pass

            # Relax this motor back to its pre-calibration position instead
            # of leaving it curled while the rest of the hand is calibrated.
            pos[idx] = default_pos[idx]
            self.hand.set_pos(pos)
            time.sleep(0.2)

        print("Final curled array:\n", curled)
        return curled

    def save_curled_limits(self, manual=False, step=10):
        if manual:
            if os.path.exists(self.curled_path):
                curled_init = np.load(self.curled_path)
            else:
                print("Curled limits not found; starting from an empty (all-zero) array.")
                curled_init = np.zeros(NUM_MOTOR_SLOTS, dtype=int)
            curled = self.interactive_refine_curled(curled_init, step=step)
        else:
            curled = self.find_curled()
        np.save(self.curled_path, curled)
        print(f"Saved curled limits to {self.curled_path}")

    def save_tensioned_limits(self, step=10):
        """
        Runs the interactive tension pass.
        Requires curled to exist (either just measured or previously saved).
        """
        # if os.path.exists(self.tension_path):
        #     tensioned = np.load(self.tension_path)
        # else:
        #     print("Curled limits not found; running curled calibration first...")
        #     tensioned = self.find_curled()
        #     np.save(self.tension_path, tensioned)
        #     print(f"Saved curled limits to {self.tension_path}")

        # t_init = self.estimate_tensioned_from_curled(tensioned)
        t_refined = self.interactive_refine_tensioned(np.load(self.tension_path), step=step)
        np.save(self.tension_path, t_refined)
        print(f"Saved tensioned limits to {self.tension_path}")


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Calibrate RUKA hand motors")
    parser.add_argument(
        "-ht",
        "--hand-type",
        type=str,
        default="right",
        choices=["right", "left"],
        help="Type of hand to calibrate (right or left)",
    )
    parser.add_argument(
        "--testing",
        type=bool,
        default=True,
        help="Enable testing mode with debug prints",
    )
    parser.add_argument(
        "--curr-lim", type=int, default=50, help="Current limit for calibration"
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        choices=["curl", "manual-curl", "tension", "both"],
        default="manual-curl",
        help="Which calibration(s) to run: automatic curl, manual curl, tension, or both.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Manual adjustment step size for curl/tension calibration.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = get_repo_root()
    save_dir = f"{repo_root}/motor_limits"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    calibrator = None
    try:
        calibrator = HandCalibrator(
            data_save_dir=save_dir,
            hand_type=args.hand_type,
            curr_lim=args.curr_lim,
            testing=args.testing,
        )

        if args.mode in ("curl", "both"):
            calibrator.save_curled_limits(step=args.step)
        if args.mode == "manual-curl":
            calibrator.save_curled_limits(manual=True, step=args.step)
        if args.mode in ("tension", "both"):
            calibrator.save_tensioned_limits(step=args.step)
    except KeyboardInterrupt:
        print("\nCalibration cancelled (Ctrl+C). No further limits were saved.")
    finally:
        if calibrator is not None:
            calibrator.hand.close()
