"""Build a small copy of labeled A2D2 front-camera data, one zip per scene.

Each frame keeps:
  images/<id>.png  512x320 RGB, lossless
  masks/<id>.png   512x320, original A2D2 class number (255 = unknown color)
  lidar/<id>.npz   points, row, col, and the full-size label class at each point

Full-size files are read into memory and dropped, so disk use stays small.
"""

import argparse
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

BUCKET = "https://audi-autonomous-driving-dataset.s3.amazonaws.com/"
ROOT = "camera_lidar_semantic/"
SIZE = (512, 320)
UNKNOWN = 255


def fetch(key, query="", tries=8):
    for attempt in range(tries):
        try:
            url = BUCKET + urllib.parse.quote(key) + query
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def list_keys(prefix, field="Key", delimiter=""):
    keys, token = [], ""
    while True:
        query = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
        if token:
            query["continuation-token"] = token
        page = fetch("", "?" + urllib.parse.urlencode(query)).decode()
        if field == "Key":
            keys += re.findall(r"<Key>(.*?)</Key>", page)
        else:
            keys += re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>", page)
        match = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        if not match:
            return keys
        token = match.group(1)


def make_color_table(class_list):
    """Map every RGB color to a class number, in class-list order."""
    table = np.full(2**24, UNKNOWN, dtype=np.uint8)
    for number, color in enumerate(class_list):
        table[int(color.lstrip("#"), 16)] = number
    return table


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def convert(image_bytes, label_bytes, lidar_bytes, table):
    """Return (image png, mask png, lidar npz or None, point count, unknown pixels)."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb = np.asarray(Image.open(io.BytesIO(label_bytes)).convert("RGB"), dtype=np.uint32)
    if rgb.shape[:2] != (image.height, image.width):
        raise ValueError("image and label sizes differ")
    mask = table[(rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]]
    small_image = np.asarray(image.resize(SIZE, Image.Resampling.BILINEAR))
    small_mask = np.asarray(Image.fromarray(mask).resize(SIZE, Image.Resampling.NEAREST))

    lidar, count = None, 0
    if lidar_bytes is not None:
        source = np.load(io.BytesIO(lidar_bytes))
        if "points" in source and "row" in source:
            row, col = source["row"], source["col"]
            r = np.clip(np.rint(row), 0, mask.shape[0] - 1).astype(int)
            c = np.clip(np.rint(col), 0, mask.shape[1] - 1).astype(int)
            buffer = io.BytesIO()
            np.savez_compressed(
                buffer,
                points=source["points"].astype(np.float32),
                row=row.astype(np.float32),
                col=col.astype(np.float32),
                label=mask[r, c],
            )
            lidar, count = buffer.getvalue(), len(row)
    return png(small_image), png(small_mask), lidar, count, int((mask == UNKNOWN).sum())


def load_frame(label_key, lidar_keys, table):
    """Download and convert one frame. Camera and LiDAR names mirror the label name."""
    image_key = label_key.replace("/label/", "/camera/").replace("_label_", "_camera_")
    lidar_key = label_key.replace("/label/", "/lidar/").replace("_label_", "_lidar_")
    lidar_key = lidar_key[:-4] + ".npz"
    with ThreadPoolExecutor(3) as pool:
        image = pool.submit(fetch, image_key)
        label = pool.submit(fetch, label_key)
        lidar = pool.submit(fetch, lidar_key) if lidar_key in lidar_keys else None
        files = image.result(), label.result(), lidar.result() if lidar else None
    return Path(label_key).stem.rsplit("_", 1)[1], convert(*files, table)


def build_scene(scene, out, pool, table, limit):
    base = f"{ROOT}{scene}/"
    labels = [k for k in list_keys(base + "label/cam_front_center/") if k.endswith(".png")]
    lidar_keys = set(list_keys(base + "lidar/cam_front_center/"))
    if limit:
        labels = labels[:: max(1, len(labels) // limit)][:limit]

    frames = []
    with zipfile.ZipFile(out / f"{scene}.zip", "w", zipfile.ZIP_STORED) as archive:
        # Threads beat processes here (30-31 s vs 37-38 s for 200 frames on a
        # 4-core Kaggle machine with 16 workers).
        work = partial(load_frame, lidar_keys=lidar_keys, table=table)
        for frame, (image, mask, lidar, points, unknown) in pool.map(work, labels):
            archive.writestr(f"images/{frame}.png", image)
            archive.writestr(f"masks/{frame}.png", mask)
            if lidar is not None:
                archive.writestr(f"lidar/{frame}.npz", lidar)
            frames.append({"id": frame, "points": points, "unknown_pixels": unknown})
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="frames per scene, 0 = all")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--scenes", nargs="*", help="only these scenes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    class_list = json.loads(fetch(ROOT + "class_list.json"))
    calibration = json.loads(fetch("cams_lidars.json"))
    scenes = [p.split("/")[1] for p in list_keys(ROOT, "Prefix", "/")]
    scenes = [s for s in scenes if not args.scenes or s in args.scenes]
    print(len(scenes), "scenes,", len(class_list), "classes", flush=True)

    manifest = {
        "source": BUCKET + ROOT,
        "credit": "Audi A2D2, CC BY-ND 4.0. Changed copy: keep private.",
        "size": SIZE,
        "classes": list(class_list.values()),
        "front_camera": calibration["cameras"]["front_center"],
        "scenes": {},
    }
    start = time.time()
    table = make_color_table(class_list)
    pool = ThreadPoolExecutor(args.workers)
    for scene in scenes:
        frames = build_scene(scene, args.out, pool, table, args.limit)
        manifest["scenes"][scene] = frames
        (args.out / "manifest.json").write_text(json.dumps(manifest))
        points = [f["points"] for f in frames]
        print(
            f"{scene}: {len(frames)} frames, median LiDAR points {int(np.median(points))}, "
            f"frames without LiDAR {points.count(0)}, unknown pixels "
            f"{sum(f['unknown_pixels'] for f in frames)}, "
            f"{(args.out / (scene + '.zip')).stat().st_size / 1e6:.1f} MB, "
            f"{time.time() - start:.0f} s so far",
            flush=True,
        )
    pool.shutdown()
    total = sum(len(f) for f in manifest["scenes"].values())
    print(f"DONE {total} frames in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
