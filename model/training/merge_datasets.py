"""Merge several prepared datasets (output of prepare_dataset.py) split by split.

  python model/training/merge_datasets.py --inputs datasets/processed/a datasets/processed/b \
      --out datasets/processed/merged --license-manifest datasets/manifests/licenses.yaml

Images are hard-linked (copied if linking fails) under <split>/images/<input-name>/... so names
cannot collide. Sessions are prefixed with the input name, so session-level leakage checks still hold.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_utils import CANONICAL_CLASSES, check_split_leakage, load_coco, save_coco, sha256_file  # noqa: E402
from prepare_dataset import link_or_copy  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--license-manifest", type=Path, default=Path("datasets/manifests/licenses.yaml"))
    a = ap.parse_args(argv)
    cats = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(CANONICAL_CLASSES)]
    merged = {}
    for split in ("train", "val", "test"):
        out = {"images": [], "annotations": [], "categories": cats}
        for src in a.inputs:
            ann = src / split / "annotations.json"
            if not ann.is_file():
                continue
            d = load_coco(ann)
            name_by_id = {c["id"]: c["name"] for c in d["categories"]}
            id_map = {}
            for im in d["images"]:
                new_id = len(out["images"]) + 1
                id_map[im["id"]] = new_id
                rel = f"{src.name}/{im['file_name']}"
                link_or_copy(src / split / "images" / im["file_name"], a.out / split / "images" / rel)
                out["images"].append(
                    {
                        **im,
                        "id": new_id,
                        "file_name": rel,
                        "session": f"{src.name}:{im.get('session', im['file_name'])}",
                        "dataset": src.name,
                    }
                )
            for an in d["annotations"]:
                cid = CANONICAL_CLASSES.index(name_by_id[an["category_id"]]) + 1
                out["annotations"].append(
                    {**an, "id": len(out["annotations"]) + 1, "image_id": id_map[an["image_id"]], "category_id": cid}
                )
        save_coco(out, a.out / split / "annotations.json")
        merged[split] = out
    leaks = check_split_leakage(merged)
    if leaks:
        raise SystemExit("leakage:\n" + "\n".join(leaks))
    manifest = {
        "name": a.out.name,
        "created_at": datetime.now(UTC).isoformat(),
        "classes": list(CANONICAL_CLASSES),
        "inputs": [
            {
                "path": str(p),
                "dataset_manifest_sha256": sha256_file(p / "dataset_manifest.json")
                if (p / "dataset_manifest.json").is_file()
                else None,
            }
            for p in a.inputs
        ],
        "license_manifest": str(a.license_manifest),
        "split_method": "by_session (per input)",
        "splits": {
            s: {
                "images": len(d["images"]),
                "annotations": len(d["annotations"]),
                "per_class": {
                    n: sum(1 for x in d["annotations"] if x["category_id"] == i + 1)
                    for i, n in enumerate(CANONICAL_CLASSES)
                },
                "per_dataset_images": {
                    p.name: sum(1 for im in d["images"] if im["dataset"] == p.name) for p in a.inputs
                },
            }
            for s, d in merged.items()
        },
    }
    (a.out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["splits"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
