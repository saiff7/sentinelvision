"""Fetch the firearm subset of Google Open Images V7 with minimal storage. Run in the APP env:

  backend/.venv/bin/python model/training/fetch_open_images.py --out datasets/raw/openimages_guns

Licences (verified 2026-12-13 on https://storage.googleapis.com/openimages/web/factsfigures_v7.html):
annotations CC BY 4.0 (Google LLC); images "listed as having a CC BY 2.0 license" - Google asks users
to verify each image, so per-image author/licence/URL are written to attribution.csv.

Storage strategy: the large box and image-metadata CSVs are streamed and filtered on the fly (only gun
rows are kept); images are downloaded one by one from the public S3 mirror and stored downscaled
(longest side --max-side, JPEG quality 90). Nothing else is stored.

Selection (for realism and label quality):
  Handgun -> handgun; Rifle, Shotgun -> long_gun.
  Images are skipped if any gun box is a group box (IsGroupOf=1), a depiction (drawing, toy, statue:
  IsDepiction=1), or if the image needs rotation (boxes refer to the upright image).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

BASE = "https://storage.googleapis.com/openimages"
BOX_CSVS = {
    "train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{BASE}/2018_04/validation/validation-annotations-bbox.csv",
    "test": f"{BASE}/2018_04/test/test-annotations-bbox.csv",
}
META_CSVS = {
    "train": f"{BASE}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
    "test": f"{BASE}/2018_04/test/test-images-with-rotation.csv",
}
IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{id}.jpg"
CLASS_MAP = {"/m/0gxl3": "handgun", "/m/06c54": "long_gun", "/m/06nrc": "long_gun"}  # Handgun, Rifle, Shotgun
CATEGORIES = [{"id": 1, "name": "handgun"}, {"id": 2, "name": "long_gun"}]
CAT_ID = {"handgun": 1, "long_gun": 2}
UA = {"User-Agent": "sentinelvision-dataset-fetch/0.1"}


def stream_csv(url: str):
    req = urllib.request.Request(url, headers=UA)  # noqa: S310 - fixed https URLs above
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https URLs above
        yield from csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8", newline=""))


def collect_boxes(splits: list[str]) -> tuple[dict, dict]:
    boxes: dict[str, list[dict]] = defaultdict(list)
    image_split: dict[str, str] = {}
    rejected: set[str] = set()
    for split in splits:
        n = 0
        for row in stream_csv(BOX_CSVS[split]):
            n += 1
            if row["LabelName"] not in CLASS_MAP:
                continue
            iid = row["ImageID"]
            image_split[iid] = split
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                rejected.add(iid)
            boxes[iid].append(
                {
                    "cls": CLASS_MAP[row["LabelName"]],
                    "xmin": float(row["XMin"]),
                    "xmax": float(row["XMax"]),
                    "ymin": float(row["YMin"]),
                    "ymax": float(row["YMax"]),
                    "occluded": row.get("IsOccluded") == "1",
                    "truncated": row.get("IsTruncated") == "1",
                }
            )
        print(f"[{split}] scanned {n:,} box rows; gun images so far {len(boxes):,}", flush=True)
    for iid in rejected:
        boxes.pop(iid, None)
    print(f"rejected {len(rejected):,} images (group-of or depiction); kept {len(boxes):,}", flush=True)
    return boxes, image_split


def collect_meta(splits: list[str], wanted: set[str]) -> dict[str, dict]:
    meta = {}
    for split in splits:
        for row in stream_csv(META_CSVS[split]):
            if row["ImageID"] in wanted:
                meta[row["ImageID"]] = row
        print(f"[{split}] metadata found for {len(meta):,} images", flush=True)
    return meta


def fetch_one(iid: str, split: str, dest: Path, max_side: int) -> tuple[str, int, int] | None:
    if dest.exists():
        img = cv2.imread(str(dest))
        return (iid, img.shape[1], img.shape[0]) if img is not None else None
    req = urllib.request.Request(IMAGE_URL.format(split=split, id=iid), headers=UA)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
            data = r.read()
    except OSError:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return iid, img.shape[1], img.shape[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--max-side", type=int, default=800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-box-px", type=float, default=4.0, help="drop boxes smaller than this after resize")
    a = ap.parse_args(argv)

    boxes, image_split = collect_boxes(a.splits)
    meta = collect_meta(a.splits, set(boxes))
    keep = [iid for iid in boxes if iid in meta and meta[iid].get("Rotation", "0") in ("", "0", "0.0")]
    print(f"{len(keep):,} images after excluding rotated/missing-metadata images", flush=True)

    img_dir = a.out / "images"
    results = {}
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(fetch_one, iid, image_split[iid], img_dir / f"{iid}.jpg", a.max_side): iid for iid in keep}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r:
                results[r[0]] = r
            if i % 250 == 0:
                print(f"downloaded {i:,}/{len(keep):,}", flush=True)

    images, anns, attribution = [], [], []
    aid = 1
    for n, iid in enumerate(sorted(results), 1):
        _, w, h = results[iid]
        kept = 0
        for b in boxes[iid]:
            x, y = b["xmin"] * w, b["ymin"] * h
            bw, bh = (b["xmax"] - b["xmin"]) * w, (b["ymax"] - b["ymin"]) * h
            if bw < a.min_box_px or bh < a.min_box_px:
                continue
            anns.append(
                {
                    "id": aid,
                    "image_id": n,
                    "category_id": CAT_ID[b["cls"]],
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                    "occluded": b["occluded"],
                    "truncated": b["truncated"],
                }
            )
            aid += 1
            kept += 1
        if not kept:
            (img_dir / f"{iid}.jpg").unlink(missing_ok=True)
            continue
        m = meta[iid]
        images.append(
            {
                "id": n,
                "file_name": f"{iid}.jpg",
                "width": w,
                "height": h,
                "session": f"oi_{iid}",
                "source": "openimages_v7",
                "oi_split": image_split[iid],
            }
        )
        attribution.append(
            {
                "image_id": iid,
                "author": m.get("Author", ""),
                "author_profile": m.get("AuthorProfileURL", ""),
                "license": m.get("License", ""),
                "original_url": m.get("OriginalURL", ""),
                "title": m.get("Title", ""),
            }
        )
    a.out.mkdir(parents=True, exist_ok=True)
    coco = {"images": images, "annotations": anns, "categories": CATEGORIES}
    (a.out / "annotations.json").write_text(json.dumps(coco))
    with open(a.out / "attribution.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(attribution[0]) if attribution else ["image_id"])
        wr.writeheader()
        wr.writerows(attribution)
    per = defaultdict(int)
    for an in anns:
        per[an["category_id"]] += 1
    lic = defaultdict(int)
    for r in attribution:
        lic[r["license"]] += 1
    summary = {
        "images": len(images),
        "boxes": len(anns),
        "handgun_boxes": per[1],
        "long_gun_boxes": per[2],
        "image_licenses": dict(lic),
        "failed_downloads": len(keep) - len(results),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
