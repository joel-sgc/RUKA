import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ruka_hand.control.hand import Hand
from ruka_hand.utils.trajectory import move_to_pos
from ruka_hand.utils.vectorops import calculate_joint_angles, linear_transform

NDArray21x3 = np.ndarray[tuple[Literal[21], Literal[3]], np.dtype[np.float64]]

# MediaPipe/Wilor landmark layout: wrist=0, then 4 joints per finger.
_FINGER_JOINT_INDICES = {
    "thumb":  [0,  1,  2,  3,  4],
    "index":  [0,  5,  6,  7,  8],
    "middle": [0,  9, 10, 11, 12],
    "ring":   [0, 13, 14, 15, 16],
    "pinky":  [0, 17, 18, 19, 20],
}

# Per-finger mapping: (position-array motor indices, joint-angle indices to use).
# Motor indices from FINGER_NAMES_TO_MOTOR_IDS in constants.py.
_FINGER_MOTOR_MAP = [
    ([0, 1, 2], [0, 1, 2]),  # thumb:  3 motors, all 3 angles
    ([3, 4],    [0, 1]),     # index:  2 motors, MCP + PIP
    ([5, 6],    [0, 1]),     # middle: 2 motors, MCP + PIP
    ([8, 7],    [0, 1]),     # ring:   reversed motor order
    ([10, 9],   [0, 1]),     # pinky:  reversed motor order
]

# Approximate joint angle range (degrees): fully curled → fully extended.
# calculate_joint_angles returns negative angles when curled.
_ANGLE_CURLED = -90.0
_ANGLE_EXTENDED = 0.0


@dataclass
class RukaWilorConfig:
    positions: NDArray21x3 | None
    hand_type: str = "right"


class RukaMoverWilor:
    def __init__(self, config: NDArray21x3):
        self.positions = config
        self.hand_type = "right"
        self.traj_len = 40
        self.sleep_time = 0.015

        self.hand = Hand(self.hand_type)

    def _positions_to_5x5x3(self, positions: NDArray21x3) -> np.ndarray:
        """Reshape (21, 3) landmarks to (5, 5, 3) per-finger joint chains.

        Scales to centimetres to match the vectorops angle conventions.
        """
        chains = [
            positions[_FINGER_JOINT_INDICES[finger]] * 100.0
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        ]
        return np.stack(chains, axis=0)  # (5, 5, 3)

    def ik(self, positions: NDArray21x3) -> np.ndarray:
        """Convert (21, 3) 3-D positions to joint angles (5, 3) in degrees."""
        keypoints = self._positions_to_5x5x3(positions)
        return calculate_joint_angles(keypoints)  # (5, 3)

    def _angles_to_motor_pos(self, joint_angles: np.ndarray) -> np.ndarray:
        """Map (5, 3) joint angles (degrees) to an 11-element motor position array.

        Angle near 0° → tensioned (open), angle near -90° → curled (closed).
        """
        motor_pos = self.hand.tensioned_pos.copy().astype(float)

        for finger_id, (motor_ids, angle_ids) in enumerate(_FINGER_MOTOR_MAP):
            for motor_idx, angle_idx in zip(motor_ids, angle_ids):
                angle = joint_angles[finger_id, angle_idx]
                motor_pos[motor_idx] = linear_transform(
                    curr_val=angle,
                    source_bound=[_ANGLE_CURLED, _ANGLE_EXTENDED],
                    target_bound=[
                        self.hand.curled_bound[motor_idx],
                        self.hand.tensioned_pos[motor_idx],
                    ],
                )

        return np.clip(motor_pos, self.hand.min_lim, self.hand.max_lim)

    def update_hand(self, positions: NDArray21x3):
        """Compute IK from new positions and drive the hand to the result."""
        self.positions = positions
        joint_angles = self.ik(positions)
        des_pos = self._angles_to_motor_pos(joint_angles)

        curr_pos = self.hand.read_pos()
        move_to_pos(
            curr_pos=curr_pos,
            des_pos=des_pos,
            hand=self.hand,
            traj_len=self.traj_len,
            sleep_time=self.sleep_time,
        )

    def run(self):
        while True:
            self.update_hand(self.positions)

TEST_POSITIONS = np.array([[0.6342827,  0.15083769, 0.05231764],
 [0.6566788,  0.13049607, 0.07618035],
 [0.65454,    0.11080086, 0.0997133 ],
 [0.6438753,  0.1003643,  0.12232822],
 [0.6111899,  0.10127989, 0.1312779 ],
 [0.6576221,  0.14454253, 0.13955677],
 [0.64486074, 0.11569163, 0.14913651],
 [0.6408287,  0.11366796, 0.12740672],
 [0.65612996, 0.12870532, 0.11762515],
 [0.63562727, 0.15440328, 0.14688443],
 [0.62765604, 0.12378085, 0.144455  ],
 [0.625464,   0.11926461, 0.12172101],
 [0.6403548,  0.13676143, 0.11327649],
 [0.6117898,  0.15723686, 0.13511555],
 [0.6101871,  0.12860721, 0.13816102],
 [0.6135755,  0.12567374, 0.11378143],
 [0.62955767, 0.14328071, 0.10913692],
 [0.59363025, 0.15500005, 0.12316517],
 [0.59362656, 0.13392419, 0.12454946],
 [0.60106564, 0.1341342,  0.10712937],
 [0.6105221,  0.15007299, 0.10765958]]
, dtype=np.float64)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Move RUKA hand to a Wilor keypoint pose.")
    parser.add_argument("--hand-type", default="right", choices=["left", "right"])
    args = parser.parse_args()

    config = TEST_POSITIONS
    mover = RukaMoverWillor(config)

    print("Joint angles from IK:")
    print(np.round(mover.ik(TEST_POSITIONS), 2))

    print("\nMoving hand to target position...")
    mover.update_hand(TEST_POSITIONS)
    print("Holding position. Press Ctrl+C to release.")

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nReleasing and closing.")
        mover.hand.close()


# if __name__ == "__main__":
#     main()
