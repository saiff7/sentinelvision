"""Tests for model/training and model/evaluation tools (run in the app env)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model" / "training"))
sys.path.insert(0, str(ROOT / "model" / "evaluation"))

import coco_utils  # noqa: E402
import make_smoke_dataset  # noqa: E402
import prepare_dataset  # noqa: E402
import validate_dataset  # noqa: E402
from metrics import ImageEval, average_precision, evaluate_detections, evaluate_events, iou_matrix  # noqa: E402
from reports import write_report  # noqa: E402


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0], rtol=1e-6)


def test_average_precision_perfect_and_half():
    assert average_precision(np.array([True, True]), np.array([0.9, 0.8]), 2) == pytest.approx(1.0)
    # one TP at top, then a FP, one GT missed -> recall reaches 0.5 with precision 1.0
    ap = average_precision(np.array([True, False]), np.array([0.9, 0.8]), 2)
    assert ap == pytest.approx(51 / 101)
    assert math.isnan(average_precision(np.array([]), np.array([]), 0))


def _im(pb, ps, pl, gb, gl):
    f = np.float32
    return ImageEval(
        np.array(pb, f).reshape(-1, 4), np.array(ps, f), np.array(pl), np.array(gb, f).reshape(-1, 4), np.array(gl)
    )


def test_evaluate_detections_per_class():
    images = [
        _im([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.6], [0, 0], [[0, 0, 10, 10]], [0]),  # 1 TP, 1 FP
        _im([[0, 0, 100, 20]], [0.7], [1], [[0, 0, 100, 20], [0, 50, 100, 70]], [1, 1]),  # 1 TP, 1 FN
    ]
    r = evaluate_detections(images, {0: "handgun", 1: "long_gun"}, 0.5)
    hg, lg = r["per_class"]["handgun"], r["per_class"]["long_gun"]
    assert (hg["tp"], hg["fp"], hg["fn"]) == (1, 1, 0)
    assert hg["precision"] == 0.5 and hg["recall"] == 1.0 and hg["f1"] == pytest.approx(2 / 3)
    assert hg["AP50"] == pytest.approx(1.0)
    assert (lg["tp"], lg["fn"]) == (1, 1) and lg["recall"] == 0.5
    assert lg["AP50"] == pytest.approx(51 / 101)
    assert r["mAP50"] == pytest.approx((1.0 + 51 / 101) / 2)


def test_wrong_class_is_not_a_match():
    r = evaluate_detections([_im([[0, 0, 10, 10]], [0.9], [1], [[0, 0, 10, 10]], [0])], {0: "handgun", 1: "long_gun"})
    assert r["per_class"]["handgun"]["recall"] == 0.0 and r["per_class"]["long_gun"]["fp"] == 1


def test_event_metrics():
    gt = [(10, 20, "handgun"), (100, 110, "handgun")]
    pred = [(11, 18, "handgun"), (300, 301, "handgun"), (105, 106, "long_gun")]
    m = evaluate_events(gt, pred, video_seconds=3600)
    assert m["event_recall"] == 0.5
    assert m["event_precision"] == pytest.approx(1 / 3)
    assert m["false_alerts_per_camera_hour"] == 2.0
    assert m["median_time_to_alert_s"] == 1.0


def test_smoke_dataset_prepare_validate_and_leakage(tmp_path):
    make_smoke_dataset.make(tmp_path / "raw", n_sessions=5, per_session=3, size=96)
    cmap = tmp_path / "map.yaml"
    cmap.write_text("map:\n  handgun: handgun\n  long_gun: long_gun\n")
    out = tmp_path / "prep"
    assert (
        prepare_dataset.main(
            [
                "--coco",
                str(tmp_path / "raw/annotations.json"),
                "--images",
                str(tmp_path / "raw/images"),
                "--class-map",
                str(cmap),
                "--name",
                "t",
                "--out",
                str(out),
                "--license-manifest",
                str(tmp_path / "raw/licenses.yaml"),
                "--val",
                "0.2",
                "--test",
                "0.2",
            ]
        )
        == 0
    )
    man = json.loads((out / "dataset_manifest.json").read_text())
    sessions = [set(man["splits"][s]["sessions"]) for s in ("train", "val", "test")]
    assert not (sessions[0] & sessions[1]) and not (sessions[0] & sessions[2]) and not (sessions[1] & sessions[2])
    assert validate_dataset.validate_prepared(out, None)["ok"] is True
    # inject leakage: copy a train image record into val
    val = json.loads((out / "val/annotations.json").read_text())
    train = json.loads((out / "train/annotations.json").read_text())
    val["images"].append(dict(train["images"][0], id=99999))
    (out / "val/annotations.json").write_text(json.dumps(val))
    res = validate_dataset.validate_prepared(out, tmp_path / "raw/licenses.yaml")
    assert res["ok"] is False and any("appears in both" in e for e in res["errors"])


def test_validation_catches_bad_annotations(tmp_path):
    data = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [90, 90, 50, 50]},  # out of bounds
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 5, 5]},  # missing image
            {"id": 3, "image_id": 1, "category_id": 9, "bbox": [0, 0, 5, 5]},  # unknown category
        ],
        "categories": [{"id": 1, "name": "pistol"}],  # non-canonical
    }
    r = coco_utils.validate_coco(data, tmp_path, check_files=True)
    text = " ".join(r.errors)
    assert not r.ok
    for needle in ("non-canonical", "invalid", "missing image", "unknown category", "missing image files"):
        assert needle in text, needle


def test_class_map_and_remap(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("map:\n  pistol: handgun\n  rifle: long_gun\n  person: null\n")
    cm = coco_utils.load_class_map(p)
    data = {
        "images": [],
        "categories": [{"id": 1, "name": "pistol"}, {"id": 2, "name": "rifle"}, {"id": 3, "name": "person"}],
        "annotations": [
            {"id": i, "image_id": 1, "category_id": c, "bbox": [0, 0, 5, 5]} for i, c in enumerate([1, 2, 3], start=1)
        ],
    }
    out, info = prepare_dataset.remap(data, cm)
    assert [c["name"] for c in out["categories"]] == ["handgun", "long_gun"]
    assert [a["category_id"] for a in out["annotations"]] == [1, 2] and info["dropped_annotations"] == 1
    bad = tmp_path / "bad.yaml"
    bad.write_text("map:\n  pistol: firearm\n")
    with pytest.raises(ValueError):
        coco_utils.load_class_map(bad)


def test_license_manifest_validation(tmp_path):
    p = tmp_path / "l.yaml"
    p.write_text(
        "datasets:\n  - name: x\n    source_url: https://example.test\n    version: '1'\n    license: UNVERIFIED\n"
    )
    errs = coco_utils.validate_license_manifest(p)
    assert any("license" in e for e in errs) and any("redistribution" in e for e in errs)
    assert coco_utils.validate_license_manifest(tmp_path / "nope.yaml")


def test_session_of():
    assert coco_utils.session_of({"file_name": "task7/frame_000001.jpg"}) == "task7"
    assert coco_utils.session_of({"file_name": "cam3_2026-01-02_000123.jpg"}) == "cam3_2026-01-02"
    assert coco_utils.session_of({"file_name": "x.jpg", "session": "s9"}) == "s9"


def test_report_writer(tmp_path):
    rep = {
        "model": "m 1",
        "frame_metrics": evaluate_detections(
            [_im([[0, 0, 10, 10]], [0.9], [0], [[0, 0, 10, 10]], [0])], {0: "handgun", 1: "long_gun"}
        ),
    }
    jp, mp = write_report(rep, tmp_path)
    assert json.loads(jp.read_text())["model"] == "m 1"
    md = mp.read_text()
    assert "human review" in md and "| handgun | 1 | 1.000" in md and "| long_gun | 0 | n/a" in md


def test_assign_pins_sessions_and_merge(tmp_path):
    import merge_datasets

    make_smoke_dataset.make(tmp_path / "raw", n_sessions=6, per_session=2, size=96)
    out = tmp_path / "a"
    assert (
        prepare_dataset.main(
            [
                "--coco",
                str(tmp_path / "raw/annotations.json"),
                "--images",
                str(tmp_path / "raw/images"),
                "--name",
                "a",
                "--out",
                str(out),
                "--license-manifest",
                str(tmp_path / "raw/licenses.yaml"),
                "--assign",
                "synthetic_s5=test",
                "synthetic_s4=val",
            ]
        )
        == 0
    )
    man = json.loads((out / "dataset_manifest.json").read_text())
    assert "synthetic_s5" in man["splits"]["test"]["sessions"]
    assert "synthetic_s4" in man["splits"]["val"]["sessions"]
    with pytest.raises(SystemExit):
        prepare_dataset.main(
            [
                "--coco",
                str(tmp_path / "raw/annotations.json"),
                "--images",
                str(tmp_path / "raw/images"),
                "--name",
                "b",
                "--out",
                str(tmp_path / "b"),
                "--assign",
                "x=holdout",
            ]
        )
    merged = tmp_path / "merged"
    assert merge_datasets.main(["--inputs", str(out), "--out", str(merged)]) == 0
    m = json.loads((merged / "dataset_manifest.json").read_text())
    assert m["splits"]["test"]["images"] == man["splits"]["test"]["images"]
    test = json.loads((merged / "test/annotations.json").read_text())
    assert all((merged / "test/images" / im["file_name"]).is_file() for im in test["images"])
    assert all(im["session"].startswith("a:") for im in test["images"])


def test_gt_events_from_frames():
    import evaluate

    frames = [(1, {"handgun"}), (2, {"handgun"}), (4, {"handgun"}), (10, set()), (20, {"handgun", "long_gun"})]
    ev = evaluate.gt_events_from_frames(frames, fps=2.0, gap_frames=2)
    assert ev == [(0.5, 2.0, "handgun"), (10.0, 10.0, "handgun"), (10.0, 10.0, "long_gun")]
    assert evaluate._frame_no("cctv/Cam1-x_Segment_0_x264_frame_17.jpg") == 17
    assert evaluate._frame_no("oi/abc.jpg") is None
