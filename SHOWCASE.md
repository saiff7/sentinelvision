# SentinelVision: AI-assisted firearm detection for CCTV

SentinelVision is a **local-first** video analytics app. It watches camera feeds, looks for visible
**handguns** and **long guns** (rifles and shotguns), and raises an alert that a **person reviews**. It runs entirely
on your own computer, so no video goes to the cloud.

![Incident with the detected handgun boxed](docs/images/incident-detail.png)

> **Honest status:** this is a working prototype with a real, trained model, but it is **not validated for
> real-world security use**. It's a decision-support tool: it never accuses anyone and never contacts
> emergency services. A human checks every alert.

---

## What I built

| Part | What it does |
|---|---|
| **Camera pipeline** | Reads several cameras at once (video file, RTSP IP camera, USB webcam), samples frames, reconnects automatically, and drops old frames instead of falling behind |
| **AI detector** | Custom-trained **RT-DETRv2** object detector, exported to **ONNX** and accelerated with Apple **CoreML** (about 32 ms per 720p frame on an M1 Max) |
| **Event engine** | Turns noisy frame-by-frame detections into one incident (for example, "seen 79 times in 90 s"), so a single flicker doesn't raise an alarm |
| **Evidence** | Saves a snapshot with the detection box and a SHA-256 hash, so you can check it wasn't altered |
| **Review workflow** | Acknowledge, verify, dismiss as false positive, escalate or close, with a full audit trail |
| **Alerts** | Optional email and signed webhooks to the people you configure |
| **Web dashboard** | React app with live updates, camera monitor and system health |
| **Security** | User roles (admin, operator, viewer), Argon2 passwords, CSRF protection, camera passwords encrypted and never shown |
| **Privacy by design** | No face recognition, no identity or demographic guessing, no person tracking |
| **Deployment** | Runs natively on macOS or Linux, or in Docker |

**Tech stack:** Python · FastAPI · SQLAlchemy/SQLite · OpenCV · ONNX Runtime (CoreML) · PyTorch (MPS) ·
Hugging Face Transformers · React · TypeScript · Vite · Docker.

## How it works

```mermaid
flowchart LR
    A[Camera<br/>RTSP / USB / file] --> B[Camera worker<br/>reads & samples frames]
    B --> C[AI detector<br/>RT-DETRv2 · ONNX · CoreML]
    C --> D[Event engine<br/>needs repeated sightings]
    D --> E[Incident + evidence<br/>snapshot, box, SHA-256]
    E --> F[Dashboard<br/>live updates]
    E --> G[Optional alerts<br/>email / webhook]
    F --> H{Human review}
    H -->|real| I[Verify / Escalate]
    H -->|not a gun| J[Dismiss as false positive]
```

1. Each camera has its own worker that reads frames, by default about 2 per second for analysis.
2. One shared AI model looks at each frame and outputs boxes labelled `handgun` or `long_gun` with a score.
3. The event engine only opens an incident when a gun is seen **repeatedly**, or once with a very high
   score. Detections from the same moment are grouped into one incident.
4. The incident appears on the dashboard right away with a snapshot. An operator decides what it is.

## The model: from data to detector

| Step | Details |
|---|---|
| Data | **5,139 images**: 2,540 gun photos from Google **Open Images V7** and 2,599 frames from the **US Mock Attack CCTV** dataset (a real university CCTV system recording a staged attack). Downloaded with streaming to save disk space (about 0.7 GB in total) |
| Split | Train 4,125 · Validation 394 · Test 861. One CCTV camera (**Cam1**) was held out completely for testing, so the test shows performance on a camera the model never saw |
| Base model | `PekingU/rtdetr_v2_r18vd` (Apache-2.0), fine-tuned for 2 classes |
| Training | 20 epochs on the Mac's GPU (PyTorch MPS) in 2.8 h, with CCTV-style image degradation as augmentation |
| Export | ONNX, checked against PyTorch: max difference 3e-05 |

![Real detections on the held-out CCTV camera](docs/images/detection-examples.jpg)

### Results (measured, test set)

| Test | Score |
|---|---|
| Unseen CCTV camera, per frame | mAP50 **0.418** |
| Open Images photos, per frame | mAP50 **0.777** |
| Unseen CCTV camera, **per incident** (5 min of footage, 28 gun appearances) | **86%** of gun appearances raised an alert; **86%** of alerts were real |
| Speed, 1280×720 frame | **31.7 ms** with CoreML (about 31 FPS); 209 ms CPU-only |

**What this means:** single frames are hard; the model finds fewer than half of the guns in individual
CCTV frames. Because a gun is usually visible across many frames, most incidents are still caught. I also
built and measured image *tiling* (for small, distant guns). It caught every incident but caused more false
alarms and was 3× slower, so it stays off by default.

## Screenshots

| Dashboard | Incident list |
|---|---|
| ![Dashboard](docs/images/dashboard.png) | ![Incidents](docs/images/incidents.png) |

| Live camera monitor | System health |
|---|---|
| ![Camera monitor](docs/images/camera-live.png) | ![System health](docs/images/system-health.png) |

## Can it work on real live CCTV?

**Technically, yes.** Most IP cameras and NVRs provide an **RTSP** stream, and SentinelVision can connect to
RTSP or a USB webcam the same way it plays the test video. On an M1 Max it analyses about 31 frames a
second, which is enough for many cameras at 2 frames a second each.

**But it's not ready to protect a real site yet:**

- It was tested on **5 minutes** of footage from **one** camera in the same building as the training data.
  Other places, night-time, rain or very distant people are untested.
- The **false alarm rate on normal, gun-free footage hasn't been measured yet**. That's the most important
  number before any real deployment.
- RTSP and USB support is implemented and unit-tested but hasn't yet been tried on a physical camera.
- Part of the training data is **non-commercial only** (CC BY-NC 4.0), so this model can't be sold or used
  commercially.

**Good uses today:** learning, research, demos, and testing on recorded footage you're allowed to use.

## What's next

1. **Measure false alarms**: run 1–2 hours of normal footage from authorized cameras and count
   false alerts per camera-hour.
2. **Site-specific data**: record clips with **replica** guns (everyone informed), label them and
   fine-tune.
3. **Commercial-friendly model**: retrain on Open Images only, or get permission from the CCTV dataset
   authors.
4. **Small, distant guns**: try a larger input size and compare accuracy against speed.
5. **Real camera trials**: connect to actual RTSP cameras, then add ONVIF auto-discovery.
6. **Edge deployment**: package for small always-on devices, with mobile push notifications for operators.

## Responsible-AI choices

- Every alert is a **candidate for human review**. Scores are model outputs, not "probability of danger".
- No facial recognition, identity, age, gender or ethnicity inference, and no person tracking.
- Never contacts police or emergency services automatically.
- Simulated or demo detections are always labelled so they can't be mistaken for real ones.
- Every review action is recorded in an audit log.

## Credits and licences

- App code: Apache-2.0 (see `LICENSE`).
- Base model: `PekingU/rtdetr_v2_r18vd`, Apache-2.0.
- Open Images V7 (Google): annotations CC BY 4.0, images CC BY 2.0; per-image credits in
  `datasets/raw/openimages_guns/attribution.csv`.
- CCTV frames in the images above: **US Mock Attack dataset** (Salazar-González et al., *Real-time gun
  detection in CCTV: An open problem*, 2020), **CC BY-NC 4.0**. Shown here for non-commercial
  demonstration with attribution. The people in it are participants in a staged exercise.

Full technical details: [README.md](README.md) · [FINAL_REPORT.md](FINAL_REPORT.md) ·
[docs/architecture.md](docs/architecture.md) · [docs/model_training.md](docs/model_training.md)
