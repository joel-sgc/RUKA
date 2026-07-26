import argparse
import os

import numpy as np

from ruka_hand.utils.file_ops import get_repo_root

parser = argparse.ArgumentParser(
    description="Set a single motor's value in a saved tension limits array."
)
parser.add_argument(
    "-ht",
    "--hand_type",
    type=str,
    choices=["right", "left"],
    help="Hand whose tension limits should be edited.",
    default="right",
)
parser.add_argument(
    "-i",
    "--index",
    type=int,
    required=True,
    help="Index (0-based) of the motor to update.",
)
parser.add_argument(
    "-v",
    "--value",
    type=int,
    required=True,
    help="New value to set at the given index.",
)
args = parser.parse_args()

repo_root = get_repo_root()
tension_path = os.path.join(
    repo_root, "motor_limits", f"{args.hand_type}_tension_limits.npy"
)
if not os.path.exists(tension_path):
    raise FileNotFoundError(f"No tension limits file found at {tension_path}")

tensioned = np.load(tension_path)
if not (0 <= args.index < len(tensioned)):
    raise IndexError(f"Index {args.index} out of range for array of length {len(tensioned)}")

print(f"Motor {args.index + 1 }: {tensioned[args.index]} -> {args.value}")
tensioned[args.index] = args.value
np.save(tension_path, tensioned)
print(f"Saved updated tension limits to {tension_path}")
