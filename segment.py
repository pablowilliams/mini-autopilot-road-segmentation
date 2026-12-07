"""Mini 'autopilot' perception: per-pixel road segmentation on comma10k.

Five classes per pixel: road, lane marking, undrivable, movable (cars, people),
my car (the bonnet). A U-Net gives every pixel a class; we score with IoU.

    python prepare_data.py          # once: 1,000 random frames, shrunk to 192x144
    python segment.py train         # train, evaluate, write figures (~5 min on an M2)
    python segment.py predict a.jpg b.png ...   # paint your own dashcam frames
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "comma" / "comma1k_192.npz"
CLASSES = ["road", "lane marking", "undrivable", "movable", "my car"]
PALETTE = np.array([[64, 32, 32], [255, 0, 0], [128, 128, 96], [0, 255, 102], [204, 0, 255]], np.uint8)
W, H = 192, 144


# --- Harness: IoU per class, written before the model -------------------------

def confusion(pred: np.ndarray, truth: np.ndarray, k: int = 5) -> np.ndarray:
    return np.bincount(truth.ravel() * k + pred.ravel(), minlength=k * k).reshape(k, k)


def scores(cm: np.ndarray) -> dict:
    """IoU = TP / (TP + FP + FN) per class, and its mean."""
    tp = np.diag(cm).astype(float)
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    out = {f"iou_{c.replace(' ', '_')}": float(v) for c, v in zip(CLASSES, iou)}
    out["mean_iou"] = float(iou.mean())
    out["pixel_accuracy"] = float(tp.sum() / cm.sum())
    return out


# --- Model --------------------------------------------------------------------

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256), classes=5):
        super().__init__()
        self.downs = nn.ModuleList(); cin = 3
        for c in ch:
            self.downs.append(block(cin, c)); cin = c
        self.mid = block(cin, cin * 2); cin *= 2
        self.ups, self.convs = nn.ModuleList(), nn.ModuleList()
        for c in reversed(ch):
            self.ups.append(nn.ConvTranspose2d(cin, c, 2, stride=2)); self.convs.append(block(2 * c, c)); cin = c
        self.head = nn.Conv2d(cin, classes, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, conv, s in zip(self.ups, self.convs, reversed(skips)):
            x = conv(torch.cat([up(x), s], 1))
        return self.head(x)  # logits (B, 5, H, W)


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    # .contiguous() matters: on MPS a permuted (channels-last) input trains silently to nothing.
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().float() / 255.0


@torch.no_grad()
def predict(model, x: torch.Tensor, dev, bs=32) -> np.ndarray:
    model.eval()
    return np.concatenate([model(x[i:i + bs].to(dev)).argmax(1).cpu().numpy() for i in range(0, len(x), bs)]).astype(np.uint8)


def paint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (0.5 * img + 0.5 * PALETTE[mask]).astype(np.uint8)   # overlay = 0.5 frame + 0.5 palette


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train(epochs: int = 30) -> None:
    torch.manual_seed(0)
    dev = device()
    d = np.load(DATA)
    imgs, masks = d["images"], d["masks"]
    perm = np.random.default_rng(0).permutation(len(imgs))
    te, tr = perm[:150], perm[150:]
    x, y = to_tensor(imgs), torch.from_numpy(masks).long()

    # Baseline: always predict the most common class at each pixel position (a fixed "average road").
    prior = np.apply_along_axis(lambda v: np.bincount(v, minlength=5).argmax(), 0, masks[tr]).astype(np.uint8)
    base = scores(confusion(np.broadcast_to(prior, masks[te].shape), masks[te]))
    print(f"baseline 'same mask every frame': mIoU {base['mean_iou']:.3f}, pixel acc {base['pixel_accuracy']:.3f}")

    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(tr) + 15) // 16))
    for ep in range(epochs):
        model.train(); start = time.time()
        order = tr[np.random.default_rng(ep).permutation(len(tr))]
        for i in range(0, len(order), 16):
            idx = order[i:i + 16]
            xb, yb = x[idx].to(dev), y[idx].to(dev)
            if np.random.rand() < 0.5:
                xb, yb = xb.flip(-1), yb.flip(-1)
            xb = xb * (0.7 + 0.6 * torch.rand(len(xb), 1, 1, 1, device=dev))   # brightness jitter
            loss = F.cross_entropy(model(xb.clamp(0, 1)), yb)                  # -sum log p(y_ij | x)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            m = scores(confusion(predict(model, x[te], dev), masks[te]))["mean_iou"]
            print(f"epoch {ep + 1}/{epochs}  loss {loss.item():.3f}  test mIoU {m:.3f}  {time.time() - start:.0f}s", flush=True)
    torch.save(model.state_dict(), HERE / "segment.pt")

    pred = predict(model, x[te], dev)
    result = scores(confusion(pred, masks[te]))
    result["baseline_fixed_mask"] = base
    result["n_train"], result["n_test"] = int(len(tr)), int(len(te))
    (HERE / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    rows = [np.concatenate([imgs[i], paint(imgs[i], masks[i]), paint(imgs[i], pred[j])], 1)
            for j, i in enumerate(te[:4])]
    Image.fromarray(np.concatenate(rows, 0)).resize((W * 3 * 2, H * 4 * 2), Image.NEAREST).save(HERE / "test_examples.png")
    print("wrote results.json, test_examples.png (columns: frame | human labels | model)")


def predict_files(paths: list[str]) -> None:
    dev = device()
    model = UNet().to(dev)
    model.load_state_dict(torch.load(HERE / "segment.pt", map_location=dev))
    for p in paths:
        img = np.array(Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR))
        mask = predict(model, to_tensor(img[None]), dev)[0]
        out = Path(p).with_name(Path(p).stem + "_segmented.png")
        Image.fromarray(np.concatenate([img, paint(img, mask)], 1)).save(out)
        print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=30)
    pr = sub.add_parser("predict"); pr.add_argument("files", nargs="+")
    a = ap.parse_args()
    train(a.epochs) if a.cmd == "train" else predict_files(a.files)
