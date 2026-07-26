import argparse
import os

import numpy as np

from ruka_hand.utils.file_ops import get_repo_root

parser = argparse.ArgumentParser(
    description="Set a single motor's value in a saved curl limits array."
)
parser.add_argument(
    "-ht",
    "--hand_type",
    type=str,
    choices=["right", "left"],
    help="Hand whose curl limits should be edited.",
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
curled_path = os.path.join(
    repo_root, "motor_limits", f"{args.hand_type}_curl_limits.npy"
)
if not os.path.exists(curled_path):
    raise FileNotFoundError(f"No curl limits file found at {curled_path}")

curled = np.load(curled_path)
if not (0 <= args.index < len(curled)):
    raise IndexError(f"Index {args.index} out of range for array of length {len(curled)}")

print(f"Motor {args.index}: {curled[args.index]} -> {args.value}")
curled[args.index] = args.value
np.save(curled_path, curled)
print(f"Saved updated curl limits to {curled_path}")
