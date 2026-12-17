"""COCO dataset helpers shared by the dataset, training and evaluation tools.

Pure Python + numpy + OpenCV so they run in both the application env and the training env.
COCO is the interchange format; CVAT "COCO 1.0" exports are read directly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

CANONICAL_CLASSES = ("handgun", "long_gun")
REQUIRED_LICENSE_FIELDS = (
    "name",
    "source_url",
    "version",
    "license",
    "attribution",
    "commercial_use",
    "redistribution",
)


def load_coco(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"{path}: missing COCO list '{key}'")
    return data


def save_coco(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dhash(img_path: Path, size: int = 8) -> int | None:
    """64-bit difference hash for near-duplicate detection."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_class_map(path: Path | None) -> dict[str, str | None]:
    """Source category name -> canonical class (or null to drop)."""
    if path is None:
        return {c: c for c in CANONICAL_CLASSES}
    raw = yaml.safe_load(Path(path).read_text()) or {}
    mapping = raw.get("map", raw)
    for src, dst in mapping.items():
        if dst is not None and dst not in CANONICAL_CLASSES:
            raise ValueError(f"class map target '{dst}' for '{src}' is not canonical {CANONICAL_CLASSES}")
    return mapping


def session_of(image: dict, session_key: str = "auto") -> str:
    """Recording/session identifier used for leakage-free splits.

    Priority: explicit image['session'] (written by prepare_dataset), then the parent
    directory of file_name (CVAT exports per task/video), then the file-name stem prefix
    before the last underscore (e.g. ``cam3_2026-01-02_000123.jpg`` -> ``cam3_2026-01-02``).
    """
    if session_key != "auto" and session_key in image:
        return str(image[session_key])
    if "session" in image:
        return str(image["session"])
    fn = Path(image["file_name"])
    if fn.parent != Path("."):
        return fn.parent.as_posix()
    stem = fn.stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


def validate_coco(
    data: dict, images_dir: Path | None, check_files: bool = True, near_dup_threshold: int = 4
) -> ValidationReport:
    r = ValidationReport()
    cats = {c["id"]: c["name"] for c in data["categories"]}
    unknown = [n for n in cats.values() if n not in CANONICAL_CLASSES]
    if unknown:
        r.errors.append(f"non-canonical categories {unknown}; map them with a class map first")
    img_ids = [im["id"] for im in data["images"]]
    dup_ids = [i for i, n in Counter(img_ids).items() if n > 1]
    if dup_ids:
        r.errors.append(f"duplicate image ids: {dup_ids[:10]}")
    imgs = {im["id"]: im for im in data["images"]}
    ann_ids = Counter(a["id"] for a in data["annotations"])
    if any(n > 1 for n in ann_ids.values()):
        r.errors.append("duplicate annotation ids")

    per_class: Counter = Counter()
    bad_boxes = 0
    for a in data["annotations"]:
        im = imgs.get(a["image_id"])
        if im is None:
            r.errors.append(f"annotation {a['id']} references missing image {a['image_id']}")
            continue
        if a["category_id"] not in cats:
            r.errors.append(f"annotation {a['id']} has unknown category {a['category_id']}")
            continue
        x, y, w, h = a["bbox"]
        W, H = im.get("width"), im.get("height")
        if w <= 1 or h <= 1 or x < -1 or y < -1 or (W and x + w > W + 1) or (H and y + h > H + 1):
            bad_boxes += 1
            if bad_boxes <= 10:
                r.errors.append(f"annotation {a['id']} bbox {a['bbox']} invalid for image {W}x{H}")
        per_class[cats[a["category_id"]]] += 1
    if bad_boxes > 10:
        r.errors.append(f"... {bad_boxes} invalid boxes in total")

    annotated = {a["image_id"] for a in data["annotations"]}
    r.stats = {
        "images": len(imgs),
        "annotations": len(data["annotations"]),
        "per_class": dict(per_class),
        "images_without_annotations": len(set(imgs) - annotated),
        "sessions": len({session_of(im) for im in imgs.values()}),
    }
    for c in CANONICAL_CLASSES:
        if per_class.get(c, 0) == 0:
            r.warnings.append(f"no annotations for class '{c}'")

    if check_files and images_dir is not None:
        missing, hashes, dh = [], defaultdict(list), {}
        for im in imgs.values():
            p = images_dir / im["file_name"]
            if not p.is_file():
                missing.append(im["file_name"])
                continue
            hashes[sha256_file(p)].append(im["file_name"])
            img = cv2.imread(str(p))
            if img is None:
                r.errors.append(f"unreadable image {im['file_name']}")
                continue
            h, w = img.shape[:2]
            if (im.get("width"), im.get("height")) != (w, h):
                r.errors.append(f"{im['file_name']}: size {w}x{h} != COCO {im.get('width')}x{im.get('height')}")
            dh[im["file_name"]] = dhash(p)
        if missing:
            r.errors.append(f"{len(missing)} missing image files, e.g. {missing[:5]}")
        exact = [v for v in hashes.values() if len(v) > 1]
        if exact:
            r.warnings.append(f"{len(exact)} groups of byte-identical images, e.g. {exact[:3]}")
        names = list(dh)
        near = 0
        for i in range(len(names)):  # O(n^2); fine for review-sized datasets
            for j in range(i + 1, min(len(names), i + 200)):
                a, b = dh[names[i]], dh[names[j]]
                if a is not None and b is not None and hamming(a, b) <= near_dup_threshold:
                    near += 1
        r.stats["near_duplicate_pairs_in_window"] = near
    return r


def check_split_leakage(splits: dict[str, dict], images_root: dict[str, Path] | None = None) -> list[str]:
    """Errors if a session or an identical image appears in more than one split."""
    errs: list[str] = []
    seen_session: dict[str, str] = {}
    for name, data in splits.items():
        for im in data["images"]:
            s = session_of(im)
            if s in seen_session and seen_session[s] != name:
                errs.append(f"session '{s}' appears in both '{seen_session[s]}' and '{name}'")
            seen_session.setdefault(s, name)
    if images_root:
        seen_hash: dict[str, str] = {}
        for name, data in splits.items():
            for im in data["images"]:
                p = images_root[name] / im["file_name"]
                if p.is_file():
                    h = sha256_file(p)
                    if h in seen_hash and seen_hash[h] != name:
                        errs.append(f"identical image {im['file_name']} in '{seen_hash[h]}' and '{name}'")
                    seen_hash.setdefault(h, name)
    return sorted(set(errs))[:50]


def validate_license_manifest(path: Path) -> list[str]:
    errs: list[str] = []
    if not Path(path).is_file():
        return [f"license manifest not found: {path}"]
    raw = yaml.safe_load(Path(path).read_text()) or {}
    entries = raw.get("datasets", [])
    if not entries:
        errs.append("license manifest lists no datasets")
    for i, d in enumerate(entries):
        for f in REQUIRED_LICENSE_FIELDS:
            if d.get(f) in (None, "", "TODO", "UNVERIFIED"):
                errs.append(f"datasets[{i}] ({d.get('name', '?')}): field '{f}' missing or unverified")
    return errs


def coco_to_targets(data: dict) -> tuple[dict[int, list[tuple[int, np.ndarray]]], dict[int, str]]:
    """image_id -> [(canonical_index, xyxy)], plus canonical index -> name."""
    cats = {c["id"]: c["name"] for c in data["categories"]}
    idx = {n: i for i, n in enumerate(CANONICAL_CLASSES)}
    out: dict[int, list] = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        out[a["image_id"]].append((idx[cats[a["category_id"]]], np.array([x, y, x + w, y + h], np.float32)))
    return out, {i: n for n, i in idx.items()}
