# Model evaluation and benchmarking

Run in the **app** environment so the exact production preprocessing/postprocessing is measured.

## Frame-level metrics

```bash
backend/.venv/bin/python model/evaluation/evaluate.py frames \
  --manifest model/weights/exp1/manifest.yaml \
  --dataset datasets/processed/<dataset-name> --split test --out model/reports/exp1
```

Reports per class and overall: AP50, AP50-95 (COCO 101-point interpolation, IoU 0.50:0.05:0.95),
precision, recall, F1 and TP/FP/FN at the operating threshold (`--threshold`, default 0.5).
Condition slices: `resolution` is automatic; add `lighting`, `distance`, `occlusion`,
`compression`, `weather` or `camera_angle` fields to COCO image entries to get per-value mAP.

## Event-level metrics

Describe ground-truth events per authorized test video:

```yaml
engine: {confirm_observations: 2, event_timeout_s: 15}
videos:
  - path: clips/site1_cam2.mp4
    events:
      - {start_s: 12.0, end_s: 19.5, category: handgun}
```

```bash
backend/.venv/bin/python model/evaluation/evaluate.py events \
  --manifest model/weights/exp1/manifest.yaml --videos eval_videos.yaml --out model/reports/exp1
```

Reports event recall, event precision, false alerts per camera-hour and median time-to-alert, using
the same `EventEngine` as production. Include long negative recordings (no firearms) to estimate
false alerts per camera-hour meaningfully.

## Benchmarks

```bash
backend/.venv/bin/python model/training/benchmark.py model --manifest <manifest> --iters 100 --profile
backend/.venv/bin/python model/training/benchmark.py pipeline --video data/media/<clip>.mp4 \
  --streams 1 2 4 8 --detector onnx-coreml --manifest <manifest>
```

`--profile` counts graph nodes executed per execution provider from ONNX Runtime's profiler.

### Results measured on the development machine (M1 Max, 2026-12-13)

RT-DETRv2-r18vd architecture with **untrained** weights (timing only), 1080p input, end-to-end:

| Input | Provider | p50 | p95 | FPS |
|---|---|---|---|---|
| 640 | CPU | 204.3 ms | 215.6 ms | 4.84 |
| 640 | CoreML+CPU | 45.3 ms | 53.1 ms | 21.81 |
| 320 | CPU | 63.5 ms | 64.8 ms | 15.72 |
| 320 | CoreML+CPU | 21.9 ms | 29.9 ms | 44.06 |

Pipeline at 2 fps per stream with the CoreML 640 model: up to 8 streams served with no drops;
16 streams saturate at ~20.9 inferences/s with bounded backlog. Full tables in BUILD_STATUS.md.

**There are no accuracy results**: no firearm model has been trained or evaluated. Do not set
targets or claim production readiness without real measurements.
