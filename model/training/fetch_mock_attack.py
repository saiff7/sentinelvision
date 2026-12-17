"""Fetch the US "Mock Attack" real-CCTV gun dataset with minimal storage. Run in the APP env:

  backend/.venv/bin/python model/training/fetch_mock_attack.py --out datasets/raw/mock_attack

Source: Salazar-Gonzalez et al., "Real-time gun detection in CCTV: An open problem", Neural Networks
(2020), doi:10.1016/j.neunet.2020.09.013. Hugging Face dataset jsalazar/US-Real-time-gun-detection-in-
CCTV-An-open-problem-dataset (pinned revision below). LICENCE: CC BY-NC 4.0 - academic / non-commercial
use only; contact the authors for commercial use. Any model trained on this data inherits that limit.

Recorded by the authors during a staged attack with permission from their university and security staff.
Three CCTV cameras (Cam1, Cam5, Cam7), 1920x1080 frames annotated at 2 fps, Pascal VOC XML labels.

Storage strategy: the 1.49 GB zip is never downloaded. Its central directory is read with HTTP range
requests and only the needed members are fetched individually: every XML, every frame of the held-out
--keep-all-cameras, all frames containing a firearm, and a 1-in---negative-stride sample of frames
without one. Frames are stored downscaled to --max-width.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import urllib.request
import xml.etree.ElementTree as ET  # noqa: S405 - trusted, pinned source; parsed with defusing below
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = "jsalazar/US-Real-time-gun-detection-in-CCTV-An-open-problem-dataset"
REVISION = "07ced721cd90973f66806c0b3ee01e80c439ba90"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/weapons_images_2fps.zip"
UA = {"User-Agent": "sentinelvision-dataset-fetch/0.1"}
# Source label -> canonical class. Unknown labels are reported and dropped (never guessed).
LABEL_MAP = {
    "handgun": "handgun",
    "pistol": "handgun",
    "rifle": "long_gun",
    "shotgun": "long_gun",
    "long_gun": "long_gun",
    "longgun": "long_gun",
    "short_rifle": "long_gun",
}
CAT_ID = {"handgun": 1, "long_gun": 2}


class RangeFile:
    """Minimal seekable file over HTTP range requests (for zipfile's central-directory read)."""

    def __init__(self, url: str):
        req = urllib.request.Request(url, method="HEAD", headers=UA)  # noqa: S310 - pinned https URL
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - pinned https URL
            self.size = int(r.headers["Content-Length"])
            self.url = r.geturl()
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def get(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end}"})  # noqa: S310
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                    return r.read()
            except OSError:
                if attempt == 3:
                    raise
        return b""

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        data = self.get(self.pos, min(self.pos + n, self.size) - 1)
        self.pos += len(data)
        return data


def read_member(rf: RangeFile, info: zipfile.ZipInfo) -> bytes:
    """Fetch one member with a single range request and decompress it."""
    slack = 30 + len(info.filename.encode()) + 512
    blob = rf.get(info.header_offset, info.header_offset + slack + info.compress_size - 1)
    sig, *_, name_len, extra_len = struct.unpack("<4s5H3I2H", blob[:30])
    if sig != b"PK\x03\x04":
        raise ValueError(f"bad local header for {info.filename}")
    start = 30 + name_len + extra_len
    comp = blob[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp, -15)
    raise ValueError(f"unsupported compression {info.compress_type}")


def parse_voc(xml_bytes: bytes) -> dict:
    if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
        raise ValueError("refusing XML with DTD/entities")
    root = ET.fromstring(xml_bytes)  # noqa: S314 - DTD/entities rejected above
    size = root.find("size")
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        objs.append(
            {
                "name": (o.findtext("name") or "").strip(),
                "box": [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")],
            }
        )
    return {"w": int(float(size.findtext("width"))), "h": int(float(size.findtext("height"))), "objects": objs}


def session_name(stem: str) -> str:
    # Cam1-From09-23-00To10-03-25_Segment_0_x264_frame_100 -> Cam1-From09-23-00To10-03-25_Segment_0
    return re.sub(r"_x264_frame_\d+$", "", stem)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--negative-stride", type=int, default=4, help="keep 1 in N gun-free frames (training cameras)")
    ap.add_argument("--keep-all-cameras", nargs="*", default=["Cam5"], help="cameras kept in full (evaluation)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)

    rf = RangeFile(URL)
    infos = {i.filename: i for i in zipfile.ZipFile(rf).infolist()}  # central directory only
    xmls = sorted(n for n in infos if n.endswith(".xml"))
    print(f"zip {rf.size:,} bytes, {len(xmls)} label files", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        labels = dict(zip(xmls, pool.map(lambda n: parse_voc(read_member(rf, infos[n])), xmls), strict=True))
    names = Counter(o["name"] for v in labels.values() for o in v["objects"])
    print("source labels:", dict(names), flush=True)
    unknown = {n for n in names if n.lower() not in LABEL_MAP}

    selected, neg_seen = [], defaultdict(int)
    for xn in xmls:
        stem = Path(xn).stem
        cam = stem.split("-")[0]
        jpg = xn[:-4] + ".jpg"
        if jpg not in infos:
            continue
        has_gun = any(o["name"].lower() in LABEL_MAP for o in labels[xn]["objects"])
        if cam in a.keep_all_cameras or has_gun:
            selected.append((xn, jpg))
        else:
            neg_seen[cam] += 1
            if neg_seen[cam] % a.negative_stride == 1:
                selected.append((xn, jpg))
    print(f"selected {len(selected)} of {len(xmls)} frames", flush=True)

    img_dir = a.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, str]) -> tuple[str, float, int, int] | None:
        xn, jpg = item
        dest = img_dir / Path(jpg).name
        if not dest.exists():
            img = cv2.imdecode(np.frombuffer(read_member(rf, infos[jpg]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            h, w = img.shape[:2]
            s = min(1.0, a.max_width / w)
            if s < 1.0:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img = cv2.imread(str(dest))
        return xn, img.shape[1] / labels[xn]["w"], img.shape[1], img.shape[0]

    with ThreadPoolExecutor(a.workers) as pool:
        done = [r for r in pool.map(fetch, selected) if r]

    images, anns = [], []
    aid = 1
    for n, (xn, scale, w, h) in enumerate(sorted(done), 1):
        stem = Path(xn).stem
        images.append(
            {
                "id": n,
                "file_name": f"{stem}.jpg",
                "width": w,
                "height": h,
                "session": session_name(stem),
                "camera": stem.split("-")[0],
                "source": "us_mock_attack",
                "lighting": "irregular" if stem.startswith("Cam5") else "uniform",
            }
        )
        for o in labels[xn]["objects"]:
            cls = LABEL_MAP.get(o["name"].lower())
            if cls is None:
                continue
            x1, y1, x2, y2 = (v * scale for v in o["box"])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            anns.append(
                {
                    "id": aid,
                    "image_id": n,
                    "category_id": CAT_ID[cls],
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round((x2 - x1) * (y2 - y1), 2),
                    "iscrowd": 0,
                }
            )
            aid += 1
    cats = [{"id": 1, "name": "handgun"}, {"id": 2, "name": "long_gun"}]
    (a.out / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    per_cam = Counter(im["camera"] for im in images)
    pos = Counter(images[an["image_id"] - 1]["camera"] for an in anns)
    summary = {
        "images": len(images),
        "boxes": len(anns),
        "per_camera_images": dict(per_cam),
        "per_camera_boxes": dict(pos),
        "source_labels": dict(names),
        "dropped_labels": sorted(unknown),
        "license": "CC-BY-NC-4.0",
        "revision": REVISION,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
