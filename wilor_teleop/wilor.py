from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time

import cv2
import numpy as np
from numpy.typing import NDArray
import tyro
from webpolicy.client import Client
from typing import Literal
import zmq

from latest_worker import LatestWorker
from triangulate import lift_hand_pnp, project_points
from ruka_hand.utils.zmq import ZMQSubscriber, ZMQPublisher
from ruka_hand.control.hand import Hand
from ruka_hand.utils.vectorops import linear_transform

FLU2RDF = np.array(
    [
        [0, 0, 1, 0],
        [-1, 0, 0, 0],  # -
        [0, -1, 0, 0],  # -
        [0, 0, 0, 1],
    ]
)

RDF2FLU = np.linalg.inv(FLU2RDF)

in2m = 0.0254

HOST = "0.0.0.0"
PORT = 8084

publisher = ZMQPublisher(host="0.0.0.0", port="5052")
subscriber = ZMQSubscriber(host="0.0.0.0", port="5053", topic="ruka_r_joints")

logging.basicConfig(level=logging.INFO)

HAND_EDGES = np.array(
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20),
    ],
    dtype=np.int32,
)
HAND_COLORS = np.array(
    [
        [0, 255, 0],
        [255, 0, 255],
        [0, 180, 255],
        [255, 180, 0],
    ],
    dtype=np.uint8,
)

@dataclass
class WilorConfig():
    extr: Path | None = None  # 4x4 camera-to-world transform in repo HT convention: camera FLU -> world
    cap: int | Path = 0
    camera_name: str = "wilor"
    app_id: str = "wilor_view"
    world_path: str = "world"
    fx: float = 515.0
    fy: float = 515.0
    spawn: bool = True
    rrd_path: Path | None = None
    show: bool = False
    limit: int | None = None
    jpeg_quality: int = 75
    point_radius: float = 0.008
    ema_n: int = 4  # EMA smoothing horizon for PnP-refined kp3d; 1 disables smoothing
    onlineplanner_host: str | None = None
    onlineplanner_port: int | None = None

    def __post_init__(self) -> None:
        if self.extr is not None:
            self.extr = Path(self.extr).expanduser().resolve()
        if isinstance(self.cap, Path):
            self.cap = self.cap.expanduser().resolve()
        if self.rrd_path is not None:
            self.rrd_path = self.rrd_path.expanduser().resolve()
        if (self.onlineplanner_host is None) != (self.onlineplanner_port is None):
            raise ValueError("Pass both onlineplanner_host and onlineplanner_port, or neither.")


# Pyroki publishes 21 actuated joints from the RUKA V2 URDF in this order:
#   [ 0.. 3] index:  dip, pip, mcp, splay
#   [ 4.. 6] middle: dip, pip, mcp
#   [ 7..10] ring:   dip, pip, mcp, splay
#   [11..14] pinky:  dip, pip, mcp, splay
#   [15..17] thumb:  ip, mcp, cmc
#   [18..20] wrist:  yaw, base_pitch, base_yaw
#
# RUKA V1 has 11 motors (array index = Dynamixel ID - 1).
# Each tuple: (pyroki_joint_idx, urdf_lower_rad, urdf_upper_rad)
# angle=lower → tensioned_pos (open), angle=upper → curled_bound (closed).
_PYROKI_TO_MOTOR: list[tuple[int, float, float]] = [
    (15,  0.0,   1.91986),  # motor[2]  ← thumb_ip   (distal)
    (16, -0.77,  1.57),     # motor[1]  ← thumb_mcp
    (17, -0.7,   1.7),      # motor[0]  ← thumb_cmc  (proximal)
    ( 2,  0.0,   1.91986),  # motor[4]  ← index_pip
    ( 1,  0.0,   1.91986),  # motor[3]  ← index_mcp
    ( 6,  0.0,   1.91986),  # motor[6]  ← mid_pip
    ( 5, -0.2,   1.91986),  # motor[5]  ← mid_mcp
    ( 8,  0.0,   1.91986),  # motor[8]  ← ring_mcp
    ( 9,  0.0,   1.91986),  # motor[7]  ← ring_pip
    (12,  0.0,   2.0944),   # motor[10] ← pinky_mcp
    (13,  0.0,   1.91986),  # motor[9]  ← pinky_pip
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


def load_world_from_camera_flu(path: Path | None) -> NDArray[np.float64]:
    if path is None:
        return np.eye(4)
    if path.suffix == ".npz":
        data = np.load(path)
        key = "HT" if "HT" in data.files else data.files[0]
        cam_t_world = np.asarray(data[key], dtype=np.float64)
    elif path.suffix == ".npy":
        cam_t_world = np.asarray(np.load(path), dtype=np.float64)
    else:
        cam_t_world = np.asarray(np.loadtxt(path), dtype=np.float64)

    if cam_t_world.shape == (3, 4):
        cam_t_world = np.vstack([cam_t_world, np.array([0.0, 0.0, 0.0, 1.0])])
    if cam_t_world.shape != (4, 4):
        raise ValueError(f"Expected extrinsics with shape (4, 4) or (3, 4), got {cam_t_world.shape} from {path}")
    return cam_t_world


def opencv_camera_points_to_world(
    world_from_cam_flu: NDArray[np.float64],
    points_cam: NDArray[np.float64],
) -> NDArray[np.float32]:
    if len(points_cam) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    points_h = np.concatenate([points_cam, np.ones((len(points_cam), 1), dtype=np.float64)], axis=1)
    world_from_cam_rdf = world_from_cam_flu @ FLU2RDF
    return (points_h @ world_from_cam_rdf.T)[:, :3].astype(np.float32)


def camera_intrinsics(cfg: WilorConfig, frame: NDArray[np.uint8]) -> NDArray[np.float64]:
    h, w = frame.shape[:2]
    return np.array(
        [
            [cfg.fx, 0.0, w / 2.0],
            [0.0, cfg.fy, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def hand_color(index: int) -> NDArray[np.uint8]:
    return HAND_COLORS[index % len(HAND_COLORS)]


def ema_alpha(n: int) -> float:
    if n <= 1:
        return 1.0
    return 2.0 / (float(n) + 1.0)


class HandSmoother:
    def __init__(self, n: int) -> None:
        self._alpha = ema_alpha(n)
        self._points: dict[int, NDArray[np.float64]] = {}

    def smooth(self, hand_index: int, points: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._alpha >= 1.0 or hand_index not in self._points:
            smoothed = points.copy()
        else:
            smoothed = self._alpha * points + (1.0 - self._alpha) * self._points[hand_index]
        self._points[hand_index] = smoothed
        return smoothed

def log_frame(
    cfg: WilorConfig,
    frame: NDArray[np.uint8],
    hands: list[dict],
    world_from_cam_flu: NDArray[np.float64],
    smoother: HandSmoother,
) -> NDArray[np.float32]:
    # cam_root = f"{cfg.world_path}/cam/{cfg.camera_name}"
    # image_path = f"{cam_root}/image"
    # hand_root = f"{cfg.world_path}/hands"

    k = camera_intrinsics(cfg, frame)
    kp3d_world_hands = []

    for i, hand in enumerate(hands):
        # color = hand_color(i)
        kp2d = np.asarray(hand["keypoints_2d"], dtype=np.float32)
        kp3d_rel = np.asarray(hand["keypoints_3d"], dtype=np.float64)
        try:
            kp3d_cam, _rot, tvec = lift_hand_pnp(kp2d, kp3d_rel, k)
        except RuntimeError as exc:
            logging.warning("Skipping hand %d: %s", i, exc)
            continue
        if tvec[2] <= 0.0:
            logging.warning("Skipping hand %d: PnP placed it behind the camera with z=%.3f", i, tvec[2])
            continue
        kp3d_cam = smoother.smooth(i, kp3d_cam)
        kp3d_world = opencv_camera_points_to_world(world_from_cam_flu, kp3d_cam)
        # reproj = project_points(kp3d_cam, k).astype(np.float32)
        # kp2d_path = f"{image_path}/hands/hand_{i}/kp2d"
        # reproj_path = f"{image_path}/hands/hand_{i}/reprojected"
        # kp2d_bones_path = f"{image_path}/hands/hand_{i}/bones"
        # kp3d_path = f"{hand_root}/hand_{i}/kp3d"
        # kp3d_bones_path = f"{hand_root}/hand_{i}/bones"

        kp3d_world_hands.append(kp3d_world)

    if not kp3d_world_hands:
        return np.zeros((0, 21, 3), dtype=np.float32)
    return np.stack(kp3d_world_hands, axis=0)


def run_wilor(client: Client, frame: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], dict]:
    return frame, client.step({"image": frame, "type": "image"})


def run_onlineplanner(client: Client, kp3d: NDArray[np.float32]) -> dict:
    return client.step({"kp3d": kp3d})


def main(cfg: WilorConfig) -> None:
    world_from_cam_flu = load_world_from_camera_flu(cfg.extr)   # np.eye(4)
    cap = cv2.VideoCapture(str(cfg.cap) if isinstance(cfg.cap, Path) else cfg.cap)  # 0
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera {cfg.cap}")

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError(f"Failed to read first frame from camera {cfg.cap}")

    logging.info("Connecting to WiLoR inference server at %s:%s ...", HOST, PORT)
    client = Client(HOST, PORT)
    logging.info("Connected to WiLoR inference server.")
    worker = LatestWorker(lambda image: run_wilor(client, image), name="wilor-view-worker") # type: ignore
    smoother = HandSmoother(cfg.ema_n)
    # start = time.monotonic()
    step = 0
    last_result_seq = 0
    last_error_seq = 0
    # last_planner_error_seq = 0

    hand = Hand("right")

    logging.info("Polling camera %s and sending latest frames to %s:%s", cfg.cap, HOST, PORT)
    try:
        while cfg.limit is None or step < cfg.limit:
            worker.submit(frame.copy())
            result = worker.latest()
            display = frame

            if result is not None and result.error is not None and result.seq != last_error_seq:
                error = result.error
                logging.error("WiLoR inference failed", exc_info=(type(error), error, error.__traceback__))
                last_error_seq = result.seq
            elif result is not None and result.value is not None and result.seq != last_result_seq:
                result_frame, out = result.value
                hands = out.get("hands") or []
                kp3d = log_frame(cfg, result_frame, hands, world_from_cam_flu, smoother)
                display = result_frame
                last_result_seq = result.seq

                # Publish ZMQ signal for retargeting
                if len(kp3d) > 0:
                    publisher.pub(data_array=kp3d[0], topic_name="ruka_r_keypoints")
                elif step % 30 == 0:
                    logging.info("No hand detected this frame (step %d) - nothing published to ZMQ", step)

            if cfg.show:
                cv2.imshow(f"WiLoR {cfg.cap}", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            ret, frame = cap.read()
            if not ret:
                logging.error("Failed to read frame from camera %s", cfg.cap)
                continue
            step += 1

            # Receive ZMQ signal from retargeting and drive hand
            joints = subscriber.recv(flags=zmq.NOBLOCK)
            if joints is not None:
                motor_pos = joints_to_motor_pos(joints, hand)
                hand.set_pos(motor_pos)
    finally:
        worker.close()
        cap.release()
        cv2.destroyAllWindows()
        hand.close()


if __name__ == "__main__":
    main(tyro.cli(WilorConfig))


