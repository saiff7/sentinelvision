"""Prepare a COCO/CVAT export for training: map classes, split by session, write manifests.

Example:
  python model/training/prepare_dataset.py \
      --coco datasets/annotations/my_cvat_export/annotations/instances_default.json \
      --images datasets/raw/my_cvat_export/images \
      --class-map configs/class_map.example.yaml \
      --name my-dataset --out datasets/processed/my-dataset \
      --val 0.15 --test 0.15 --seed 13

Splits are assigned per recording/session (see coco_utils.session_of), never per frame,
so near-identical consecutive frames cannot leak between train/val/test.
Images are hard-linked (or copied) into the output; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_utils import (  # noqa: E402
    CANONICAL_CLASSES,
    check_split_leakage,
    load_class_map,
    load_coco,
    save_coco,
    session_of,
    sha256_file,
    validate_coco,
)


def remap(data: dict, class_map: dict[str, str | None]) -> tuple[dict, dict]:
    src = {c["id"]: c["name"] for c in data["categories"]}
    unmapped = sorted({n for n in src.values() if n not in class_map})
    if unmapped:
        raise SystemExit(f"Categories without a mapping (add them to the class map, map to null to drop): {unmapped}")
    new_cats = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(CANONICAL_CLASSES)]
    name_to_id = {c["name"]: c["id"] for c in new_cats}
    anns, dropped = [], 0
    for a in data["annotations"]:
        dst = class_map[src[a["category_id"]]]
        if dst is None:
            dropped += 1
            continue
        a = dict(a, category_id=name_to_id[dst])
        a.pop("segmentation", None)
        anns.append(a)
    out = {"images": [dict(im) for im in data["images"]], "annotations": anns, "categories": new_cats}
    return out, {"dropped_annotations": dropped, "source_categories": sorted(set(src.values()))}


def split_by_session(
    data: dict, val: float, test: float, seed: int, assign: dict[str, str] | None = None
) -> dict[str, dict]:
    """Random split by session; ``assign`` pins sessions matching a glob to a split (e.g. a held-out camera)."""
    sessions: dict[str, list[dict]] = {}
    for im in data["images"]:
        s = session_of(im)
        im["session"] = s
        sessions.setdefault(s, []).append(im)
    pinned: dict[str, str] = {}
    for s in sessions:
        for pattern, split in (assign or {}).items():
            if fnmatch.fnmatch(s, pattern):
                pinned[s] = split
                break
    names = sorted(s for s in sessions if s not in pinned)
    random.Random(seed).shuffle(names)  # noqa: S311 - reproducible split, not crypto
    n = len(names)
    n_test = max(1, round(n * test)) if test > 0 and n >= 3 else 0
    n_val = max(1, round(n * val)) if val > 0 and n - n_test >= 2 else 0
    assign = dict(pinned)
    assign.update({s: "test" for s in names[:n_test]})
    assign.update({s: "val" for s in names[n_test : n_test + n_val]})
    assign.update({s: "train" for s in names[n_test + n_val :]})
    out = {}
    for split in ("train", "val", "test"):
        ims = [im for im in data["images"] if assign[im["session"]] == split]
        ids = {im["id"] for im in ims}
        out[split] = {
            "images": ims,
            "annotations": [a for a in data["annotations"] if a["image_id"] in ids],
            "categories": data["categories"],
        }
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--class-map", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--license-manifest", type=Path, default=Path("datasets/manifests/licenses.yaml"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument(
        "--assign",
        nargs="*",
        default=[],
        metavar="GLOB=SPLIT",
        help="pin sessions matching GLOB to train/val/test, e.g. 'Cam5*=test'",
    )
    a = ap.parse_args(argv)
    pins = {}
    for item in a.assign:
        pattern, _, split = item.rpartition("=")
        if split not in ("train", "val", "test") or not pattern:
            raise SystemExit(f"bad --assign {item!r}")
        pins[pattern] = split

    data, info = remap(load_coco(a.coco), load_class_map(a.class_map))
    rep = validate_coco(data, a.images, check_files=True)
    if not rep.ok:
        print(json.dumps(rep.to_dict(), indent=2))
        raise SystemExit("Dataset failed validation; fix the errors above.")
    splits = split_by_session(data, a.val, a.test, a.seed, pins)
    for split, d in splits.items():
        for im in d["images"]:
            link_or_copy(a.images / im["file_name"], a.out / split / "images" / im["file_name"])
        save_coco(d, a.out / split / "annotations.json")
    leaks = check_split_leakage(splits, {s: a.out / s / "images" for s in splits})
    if leaks:
        raise SystemExit("Split leakage detected:\n" + "\n".join(leaks))
    manifest = {
        "name": a.name,
        "created_at": datetime.now(UTC).isoformat(),
        "source_annotations": str(a.coco),
        "source_annotations_sha256": sha256_file(a.coco),
        "class_map": str(a.class_map) if a.class_map else None,
        "classes": list(CANONICAL_CLASSES),
        "split_method": "by_session",
        "pinned_sessions": pins,
        "seed": a.seed,
        "license_manifest": str(a.license_manifest),
        "splits": {
            s: {
                "images": len(d["images"]),
                "annotations": len(d["annotations"]),
                "sessions": sorted({im["session"] for im in d["images"]}),
            }
            for s, d in splits.items()
        },
        **info,
        "validation_warnings": rep.warnings,
    }
    (a.out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("name", "splits", "dropped_annotations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
