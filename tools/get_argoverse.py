"""Download one Argoverse 2 recording: front camera, LiDAR, calibration, positions and street map.

About 200 MB. Downloading means you accept Argoverse's terms of use, including
CC BY-NC-SA 4.0 (non-commercial): https://www.argoverse.org/about.html
"""

import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SERVER = "https://argoverse.s3.us-east-1.amazonaws.com"


def listing(folder):
    """(key, size) of every file directly in a folder."""
    with urllib.request.urlopen(f"{SERVER}/?list-type=2&prefix={folder}&delimiter=/&max-keys=1000") as page:
        text = page.read().decode()
    if "<IsTruncated>true" in text:
        raise RuntimeError(f"{folder} has more files than expected")
    return [(key, int(size)) for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)", text, re.S)]


def nearest(wanted, available):
    """Index of the closest available time for each wanted time."""
    wanted, available = np.asarray(wanted), np.asarray(available)
    after = np.clip(np.searchsorted(available, wanted), 1, len(available) - 1)
    return np.where(wanted - available[after - 1] < available[after] - wanted, after - 1, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default="02678d04-cc9f-3148-9f95-1ba66347dff9")
    parser.add_argument("--part", default="val", choices=["train", "val", "test"])
    parser.add_argument("--camera", default="ring_front_center")
    parser.add_argument("--accept-terms", action="store_true", help="you have read and accept the terms")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.accept_terms:
        parser.error("read https://www.argoverse.org/about.html, then add --accept-terms")

    top = f"datasets/av2/sensor/{args.part}/{args.log}/"
    time = lambda key: int(Path(key).stem)  # noqa: E731
    scans = listing(top + "sensors/lidar/")
    pictures = listing(top + f"sensors/cameras/{args.camera}/")
    if not scans or not pictures:
        raise SystemExit("recording not found")
    chosen = np.unique(nearest([time(k) for k, _ in scans], [time(k) for k, _ in pictures]))
    files = scans + [pictures[i] for i in chosen] + listing(top + "calibration/") + listing(top + "map/")
    files += [item for item in listing(top) if item[0].endswith("city_SE3_egovehicle.feather")]
    print(f"{len(files)} files, {sum(size for _, size in files) / 1e6:.0f} MB")

    def fetch(item):
        key, size = item
        path = args.out / key.removeprefix(top)
        if path.exists() and path.stat().st_size == size:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{SERVER}/{key}") as source:
            data = source.read()
        if len(data) != size:
            raise RuntimeError(f"{key} is incomplete")
        path.write_bytes(data)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, files))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
