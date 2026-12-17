# FINAL REPORT - SentinelVision, first real model (guns_v1)

Date: 2026-12-14. All numbers below were measured on this machine (MacBook Pro M1 Max, macOS 15.7.3).
Raw reports: `model/reports/guns_v1/` (JSON + Markdown, git-ignored).

> **guns_v1 detects real firearms in real CCTV footage, but it is NOT validated for real-world
> security use, and it is NON-COMMERCIAL** (trained partly on CC BY-NC 4.0 data). Every alert must be
> reviewed by a person.

## 1. Completed

| Task | Result |
|---|---|
| Dataset research and licence verification | 2 sources accepted, 2 rejected (see THIRD_PARTY_AUDIT.md) |
| Low-storage download | Open Images guns: 2,540 images / 3,925 boxes (252 MB); Mock Attack CCTV: 2,599 frames / 2,511 boxes (453 MB). Big files streamed, never stored |
| Dataset build | `datasets/processed/guns_v1`: train 4,125 img (1,888 handgun / 3,136 long_gun boxes), val 394, test 861. Validator: 0 errors, no split leakage |
| Training | RT-DETRv2-r18 (from Apache-2.0 `PekingU/rtdetr_v2_r18vd`), 20 epochs, MPS, 2.81 h, no errors or non-finite losses. Best val loss 6.598 at epoch 5 (selected) |
| Export | `model/weights/guns_v1/model.onnx` + `manifest.yaml`; ONNX vs PyTorch max diff 3.0e-05 (logits) |
| Integration | `.env` points the app at the model; verified end to end (Section 3) |
| Evaluation | frame-level, per-dataset, per-camera, tiling comparison, event-level |
| Tests | `scripts/test.sh`: Ruff clean, 121 pytest passed, 15 frontend tests passed, build OK, compose OK |

Training log (val loss): e1 7.55 · e3 6.90 · **e5 6.60 (best)** · e8 6.61 · e11 7.03 · e15 6.69 (LR ÷10 from here) · e20 6.67.
Train loss fell steadily 19.8 → 6.58. Validation loss plateaued after epoch 5 (mild overfitting / noisy small val set).

## 2. Model performance (test split, score threshold 0.5, no tiling, CoreML)

**Frame level**

| Test subset | Images | mAP50 | mAP50-95 |
|---|---|---|---|
| **Unseen real CCTV camera (Cam1)** | 607 | **0.418** | **0.192** |
| Open Images photos | 254 | 0.777 | 0.594 |
| All test images | 861 | 0.561 | 0.332 |

| Class (all test) | GT | AP50 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| handgun | 324 | 0.501 | 0.659 | 0.423 | 0.515 |
| long_gun | 600 | 0.622 | 0.806 | 0.478 | 0.600 |

**Event level - unseen camera Cam1** (frames replayed at 2 fps through the production event engine; 6 segments, 5.1 min, 0.084 camera-hours)

| Setting | GT events | Alerts | Event recall | Event precision | False alerts |
|---|---|---|---|---|---|
| No tiling (default) | 28 | 14 | 0.857 | 0.857 | 2 |
| Tiling 2x1 | 28 | 13 | 1.000 | 0.769 | 3 |

**Speed** (1280×720 frame, end to end): CoreML p50 31.7 ms / p95 33.2 ms (31 FPS); CPU p50 209 ms (4.8 FPS).
In the running app on the CCTV video: p50 62 ms, 0 frames dropped at 2 fps sampling.

Tiling 2x1 was implemented and measured but **not adopted**: it lowered overall mAP50 (0.561 → 0.459),
added false alerts and tripled latency. It remains opt-in (`SV_TILING=2x1`).

## 3. Verified in the running app

App started with the real model (not DEMO), file camera = `data/media/cctv_cam1_unseen_2fps.mp4` (607 real
frames of the camera never used in training). Result: 607/607 frames processed, **8 real incidents**
(handgun and long_gun, `is_simulated=false`, CoreML backend), evidence images served. Two evidence stills were
inspected visually: boxes were on a handgun held at a person's side and on a long gun being raised.

To see it yourself:

```bash
scripts/start.sh dev
```

Open http://127.0.0.1:5173 → Cameras → Add camera → Local video file → `cctv_cam1_unseen_2fps.mp4`.
The dashboard no longer shows the DEMO banner; incidents are real model detections awaiting review.

## 4. Remaining issues (honest limits)

1. **Not validated for real use.** The unseen test camera is in the same building as the training cameras;
   only 5 minutes of test footage. Performance at other sites, at night, at long range, or with other
   cameras is unknown.
2. **False alarms per hour are unmeasured.** The 2 false alerts come from attack footage only; no long
   gun-free recordings were evaluated, so the rate on normal footage is unknown (the per-hour figure in the
   raw report, 23.7, is an extrapolation from 5 minutes and is not meaningful).
3. **Misses:** at frame level the model finds under half of the gun instances (recall 0.42-0.48); detection
   of an event relies on repeated observations.
4. **Licence:** non-commercial (CC BY-NC 4.0 CCTV training data). Open Images images need per-image attribution
   (`datasets/raw/openimages_guns/attribution.csv`).
5. **Checkpoint choice:** only the best-by-val-loss weights (epoch 5) were saved; later epochs could not be
   evaluated. Fixed for future runs (`checkpoint_last` is now saved too).
6. RTSP/USB still not tested against real cameras; Docker image not rebuilt after this model work (code
   changes are covered by tests; compose config validated).

## 5. Next steps (recommended order)

1. Record 1-2 hours of **normal, gun-free footage from your own authorized cameras** and run
   `evaluate.py events` to measure false alerts per camera-hour before any real use.
2. Collect site-specific clips with **replica** firearms (with everyone informed), annotate in CVAT, add as a
   new dataset and evaluate; fine-tune only if needed.
3. Evaluate `checkpoint_last` vs `checkpoint` in the next training run and pick by test-set mAP on CCTV.
4. For a commercially usable model: retrain on Open Images only (drop the CC BY-NC CCTV input), or obtain
   commercial permission from the Mock Attack dataset authors.
5. Consider a larger input size (e.g. 800-960 px) for small, distant guns, and benchmark latency.

## 6. Artifacts (all kept; none deleted)

| Path | What |
|---|---|
| `model/weights/guns_v1/` | `model.onnx` (80.7 MB, sha256 64a20ce3…) + `manifest.yaml` |
| `data/runs/guns_v1/` | PyTorch checkpoint (epoch 5) + `training_meta.json` |
| `model/reports/guns_v1/` | all evaluation and benchmark reports |
| `datasets/raw/`, `datasets/processed/guns_v1/` | data (processed uses hard links, ~0 extra space) |
| `data/logs/` | fetch and training logs |
| `data/media/cctv_cam1_unseen_2fps.mp4` | real-CCTV test video for the app |
| `data/runs/probe_ep2*`, `data/verify-guns-v1/` | intermediate probe export and end-to-end verification instance |
| `.env` | local config selecting the guns_v1 model (git-ignored) |
