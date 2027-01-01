"""Work out where the car was at each camera frame, from A2D2's speed and turn-rate signals.

This is odometry: small errors add up, and it is not a surveyed position.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Signal name, the unit A2D2 stores it in, and how to turn that into m/s or rad/s.
SPEED = ("vehicle_speed", "Unit_KiloMeterPerHour", 1 / 3.6)
TURN = ("angular_velocity_omega_z", "Unit_DegreOfArcPerSecon", np.pi / 180)


def signal(bus, name, unit, scale):
    """Sample times in seconds, and values in SI units."""
    if bus[name]["unit"] != unit:
        raise ValueError(f"{name} is in {bus[name]['unit']}, expected {unit}")
    times, values = np.array(bus[name]["values"]).T
    times, first = np.unique(times / 1e6, return_index=True)
    return times, values[first] * scale


def integrate(times, speed, turn):
    """Steps of constant speed and turn rate, each using the heading halfway through."""
    gaps = np.diff(times, prepend=times[0])
    yaw = np.cumsum(turn * gaps)
    middle = yaw - turn * gaps / 2
    return np.cumsum(speed * np.cos(middle) * gaps), np.cumsum(speed * np.sin(middle) * gaps), yaw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus", type=Path, required=True)
    parser.add_argument("--camera-info", type=Path, required=True, help="folder of camera JSON files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    bus = json.loads(args.bus.read_text())
    cameras = sorted((json.loads(path.read_text())["cam_tstamp"] / 1e6, path.stem.rsplit("_", 1)[1])
                     for path in args.camera_info.rglob("*.json"))
    times = np.array([time for time, _ in cameras])
    at_frames = []
    for wanted in (SPEED, TURN):
        sample_times, values = signal(bus, *wanted)
        if times[0] < sample_times[0] or times[-1] > sample_times[-1]:
            raise ValueError(f"{wanted[0]} does not cover the whole drive")
        at_frames.append(np.interp(times, sample_times, values))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame_id", "timestamp", "x", "y", "yaw"))
        for (time, frame), *pose in zip(cameras, *integrate(times, *at_frames)):
            writer.writerow((frame, f"{time:.9f}", *(f"{value:.9f}" for value in pose)))
    print(f"wrote {len(cameras)} positions to {args.out}")


if __name__ == "__main__":
    main()
