"""Fine-tune RT-DETRv2 (Hugging Face Transformers implementation) on handgun / long_gun.

Runs in the separate training environment (model/.venv-train), NOT the app environment.

Real training (downloads the ~81 MB COCO-pretrained checkpoint from the Hugging Face Hub):
  model/.venv-train/bin/python model/training/train.py \
      --dataset datasets/processed/my-dataset --out model/runs/exp1 \
      --pretrained PekingU/rtdetr_v2_r18vd --revision 5650961749fa93567c0d46fc7f43ea4f9e914107 \
      --epochs 50 --batch-size 8 --img-size 640

Smoke test (random init, architecture config only; proves mechanics, detects nothing):
  model/.venv-train/bin/python model/training/train.py --dataset <smoke> --out <dir> \
      --config-only PekingU/rtdetr_v2_r18vd --revision 5650961749fa93567c0d46fc7f43ea4f9e914107 \
      --epochs 1 --img-size 320 --max-steps 4

COCO-pretrained weights know nothing about handgun/long_gun; the classification head is
re-initialised for the 2 canonical classes and must be trained on authorised data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_utils import CANONICAL_CLASSES, load_coco, validate_coco  # noqa: E402

ID2LABEL = dict(enumerate(CANONICAL_CLASSES))
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


class CocoDetection(torch.utils.data.Dataset):
    """Stretch-resize to img_size, RGB, x/255 - identical to the runtime manifest preprocessing."""

    def __init__(self, split_dir: Path, img_size: int, augment: bool, cctv_aug: bool = False):
        self.dir = split_dir
        self.data = load_coco(split_dir / "annotations.json")
        cats = {c["id"]: c["name"] for c in self.data["categories"]}
        self.cat_to_idx = {cid: LABEL2ID[name] for cid, name in cats.items()}
        self.by_image: dict[int, list] = {}
        for a in self.data["annotations"]:
            self.by_image.setdefault(a["image_id"], []).append(a)
        self.images = self.data["images"]
        self.size = img_size
        self.augment = augment
        self.cctv_aug = cctv_aug

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        im = self.images[i]
        bgr = cv2.imread(str(self.dir / "images" / im["file_name"]))
        if bgr is None:
            raise FileNotFoundError(im["file_name"])
        h, w = bgr.shape[:2]
        boxes, labels = [], []
        for a in self.by_image.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            labels.append(self.cat_to_idx[a["category_id"]])
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augment:
            if random.random() < 0.5:  # noqa: S311
                rgb = rgb[:, ::-1].copy()
                boxes_t[:, 0] = 1.0 - boxes_t[:, 0]
            if random.random() < 0.5:  # noqa: S311
                alpha, beta = random.uniform(0.75, 1.25), random.uniform(-20, 20)  # noqa: S311
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if self.cctv_aug:
                rgb = cctv_degrade(rgb)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return x, {"class_labels": torch.tensor(labels, dtype=torch.long), "boxes": boxes_t.clamp(0, 1)}


def cctv_degrade(rgb: np.ndarray) -> np.ndarray:
    """Randomly make a photo look like surveillance footage: low resolution, blur, sensor noise,
    desaturation and video-codec style JPEG artefacts. Geometry is unchanged, so boxes stay valid."""
    h, w = rgb.shape[:2]
    if random.random() < 0.5:  # noqa: S311 - down/up-scale (distant, low-res camera)
        s = random.uniform(0.3, 0.7)  # noqa: S311
        small = cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.3:  # noqa: S311 - motion/focus blur
        k = random.choice([3, 5])  # noqa: S311
        rgb = cv2.GaussianBlur(rgb, (k, k), 0)
    if random.random() < 0.3:  # noqa: S311 - desaturate (IR / washed-out cameras)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb = cv2.addWeighted(rgb, 0.3, cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), 0.7, 0)
    if random.random() < 0.3:  # noqa: S311 - sensor noise
        noise = np.random.normal(0, 6, rgb.shape).astype(np.int16)
        rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.5:  # noqa: S311 - compression artefacts
        ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, random.randint(25, 70)])  # noqa: S311
        if ok:
            rgb = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return np.ascontiguousarray(rgb)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def build_model(a: argparse.Namespace):
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

    if a.pretrained:
        model = RTDetrV2ForObjectDetection.from_pretrained(
            a.pretrained,
            revision=a.revision,
            num_labels=len(ID2LABEL),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        )
        source = {"type": "pretrained", "repo": a.pretrained, "revision": a.revision}
    else:
        cfg = RTDetrV2Config.from_pretrained(a.config_only, revision=a.revision)
        cfg.num_labels = len(ID2LABEL)
        cfg.id2label, cfg.label2id = ID2LABEL, LABEL2ID
        cfg.use_pretrained_backbone = False
        model = RTDetrV2ForObjectDetection(cfg)
        source = {"type": "random_init_from_config", "repo": a.config_only, "revision": a.revision}
    return model, source


def run_epoch(model, loader, device, opt=None, max_steps: int | None = None, clip: float = 0.1) -> float:
    train = opt is not None
    model.train(train)
    losses = []
    for step, (x, targets) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        x = x.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.set_grad_enabled(train):
            out = model(pixel_values=x, labels=targets)
            loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss {loss.item()} at step {step}")
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="prepared dataset dir with train/ and val/")
    ap.add_argument("--out", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pretrained", help="HF repo id of a pretrained RT-DETRv2 checkpoint")
    src.add_argument("--config-only", help="HF repo id whose config defines the architecture (random init)")
    ap.add_argument("--revision", required=True, help="pin an exact Hub commit for reproducibility")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-steps", type=int, help="limit steps per epoch (smoke tests)")
    ap.add_argument("--cctv-aug", action="store_true", help="add surveillance-style degradation augmentation")
    ap.add_argument("--lr-drop-epoch", type=int, help="multiply learning rates by 0.1 from this epoch")
    a = ap.parse_args(argv)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    for split in ("train", "val"):
        rep = validate_coco(
            load_coco(a.dataset / split / "annotations.json"), a.dataset / split / "images", check_files=True
        )
        if not rep.ok:
            raise SystemExit(f"{split} split invalid: {rep.errors[:5]}")

    device = pick_device(a.device)
    model, source = build_model(a)
    model.to(device)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": a.lr}, {"params": backbone, "lr": a.backbone_lr}], weight_decay=a.weight_decay
    )
    train_dl = torch.utils.data.DataLoader(
        CocoDetection(a.dataset / "train", a.img_size, True, a.cctv_aug),
        batch_size=a.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=a.workers,
    )
    val_dl = torch.utils.data.DataLoader(
        CocoDetection(a.dataset / "val", a.img_size, False),
        batch_size=a.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=a.workers,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        if a.lr_drop_epoch and epoch == a.lr_drop_epoch:
            for g in opt.param_groups:
                g["lr"] *= 0.1
        te = time.time()
        tr = run_epoch(model, train_dl, device, opt, a.max_steps)
        va = run_epoch(model, val_dl, device, None, a.max_steps)
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va, "seconds": round(time.time() - te, 1)})
        print(json.dumps(history[-1]), flush=True)
        if va < best:
            best = va
            model.save_pretrained(a.out / "checkpoint")
        model.save_pretrained(a.out / "checkpoint_last")  # val loss is a noisy proxy; keep the final weights too
    ds_manifest = a.dataset / "dataset_manifest.json"
    import transformers

    meta = {
        "architecture": "RT-DETRv2 (transformers.RTDetrV2ForObjectDetection)",
        "classes": list(CANONICAL_CLASSES),
        "source": source,
        "img_size": a.img_size,
        "preprocessing": {
            "resize": "stretch",
            "color_order": "RGB",
            "scale": 1 / 255,
            "mean": [0, 0, 0],
            "std": [1, 1, 1],
        },
        "args": {k: str(v) for k, v in vars(a).items()},
        "device": str(device),
        "history": history,
        "best_val_loss": best,
        "total_seconds": round(time.time() - t0, 1),
        "finished_at": datetime.now(UTC).isoformat(),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "dataset_manifest": str(ds_manifest) if ds_manifest.is_file() else None,
        "dataset_manifest_sha256": hashlib.sha256(ds_manifest.read_bytes()).hexdigest()
        if ds_manifest.is_file()
        else None,
    }
    (a.out / "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved best checkpoint (val_loss={best:.4f}) to {a.out / 'checkpoint'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
