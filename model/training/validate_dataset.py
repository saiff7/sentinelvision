"""Validate a prepared dataset (or a single COCO file) and its licence records.

  python model/training/validate_dataset.py --dataset datasets/processed/my-dataset
  python model/training/validate_dataset.py --coco ann.json --images imgs/

Exit code 0 = valid, 1 = errors found. Prints a JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_utils import check_split_leakage, load_coco, validate_coco, validate_license_manifest  # noqa: E402


def validate_prepared(root: Path, license_manifest: Path | None) -> dict:
    out: dict = {"splits": {}, "errors": [], "warnings": []}
    splits = {}
    for s in ("train", "val", "test"):
        ann = root / s / "annotations.json"
        if not ann.is_file():
            out["warnings"].append(f"split '{s}' missing")
            continue
        d = load_coco(ann)
        splits[s] = d
        rep = validate_coco(d, root / s / "images")
        out["splits"][s] = rep.to_dict()
        out["errors"] += [f"[{s}] {e}" for e in rep.errors]
        out["warnings"] += [f"[{s}] {w}" for w in rep.warnings]
    out["errors"] += check_split_leakage(splits, {s: root / s / "images" for s in splits})
    if license_manifest is None:
        mf = root / "dataset_manifest.json"
        if mf.is_file():
            license_manifest = Path(json.loads(mf.read_text()).get("license_manifest", ""))
    if license_manifest:
        out["errors"] += validate_license_manifest(license_manifest)
    else:
        out["errors"].append("no license manifest given")
    out["ok"] = not out["errors"]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", type=Path)
    g.add_argument("--coco", type=Path)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--license-manifest", type=Path)
    ap.add_argument("--no-file-check", action="store_true")
    a = ap.parse_args(argv)
    if a.dataset:
        out = validate_prepared(a.dataset, a.license_manifest)
    else:
        rep = validate_coco(load_coco(a.coco), a.images, check_files=not a.no_file_check)
        out = rep.to_dict()
        if a.license_manifest:
            out["errors"] += validate_license_manifest(a.license_manifest)
            out["ok"] = not out["errors"]
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
