from ruka_hand.utils.zmq import ZMQSubscriber, ZMQPublisher
import zmq
from ruka_hand.control.hand import Hand
from ruka_hand.utils.vectorops import linear_transform
from numpy.typing import NDArray
import numpy as np

_PYROKI_TO_MOTOR: list[tuple[int, float, float]] = [
    (15,  0.0,   1.91986),  # motor[2]  ← thumb_ip   (distal)
    (16, -0.77,  1.57),     # motor[1]  ← thumb_mcp
    (17, -0.7,   1.7),      # motor[0]  ← thumb_cmc  (proximal)
    ( 2,  0.0,   1.91986),  # motor[3]  ← index_mcp
    ( 1,  0.0,   1.91986),  # motor[4]  ← index_pip
    ( 6, -0.2,   1.91986),  # motor[5]  ← mid_mcp
    ( 5,  0.0,   1.91986),  # motor[6]  ← mid_pip
    ( 8,  0.0,   1.91986),  # motor[7]  ← ring_pip
    ( 9,  0.0,   1.91986),  # motor[8]  ← ring_mcp
    (12,  0.0,   1.91986),  # motor[9]  ← pinky_pip
    (13,  0.0,   2.0944),   # motor[10] ← pinky_mcp
]

def joints_to_motor_pos(joints: NDArray[np.float32], hand: Hand) -> NDArray[np.float64]:
    """Convert a 21-element pyroki joint array (radians) to an 11-element V1 motor-position array."""
    motor_pos = hand.tensioned_pos.copy().astype(np.float64)
    for motor_idx, (pyroki_idx, lower, upper) in enumerate(_PYROKI_TO_MOTOR):
        motor_pos[motor_idx] = linear_transform(
            curr_val=float(joints[pyroki_idx]),
            source_bound=[lower, upper],
            target_bound=[hand.tensioned_pos[motor_idx], hand.curled_bound[motor_idx]],
        )
    return np.clip(motor_pos, hand.min_lim, hand.max_lim)

subscriber = ZMQSubscriber(host="10.17.28.88", port="5053", topic="ruka_r_joints")
hand = Hand("right")

print("===== Awaiting joint data! =====")
print("--------------------------------")
while True:
  joints = subscriber.recv(flags=zmq.NOBLOCK)
  if joints is not None:
    motor_pos = joints_to_motor_pos(joints, hand)
    hand.set_pos(motor_pos)
