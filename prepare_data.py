"""Fetch a random 1,000-image sample of comma10k (comma.ai, MIT licence) and shrink it.

comma10k is 10,000 dashcam frames (1164x874) with every pixel hand-labelled
as one of five classes. Each image and mask is streamed, resized to 192x144
and kept in memory; nothing full-size is written to disk.

Output: ../data/comma/comma1k_192.npz  (images uint8 NxHxWx3, masks uint8 NxHxW, names)
"""
from __future__ import annotations

import io
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 192, 144
RAW = "https://raw.githubusercontent.com/commaai/comma10k/master"
OUT = Path(__file__).resolve().parent / "data" / "comma"

# Mask colours from the comma10k README, in class-index order.
CLASSES = ["road", "lane marking", "undrivable", "movable", "my car"]
COLOURS = np.array([[0x40, 0x20, 0x20], [0xFF, 0x00, 0x00], [0x80, 0x80, 0x60],
                    [0x00, 0xFF, 0x66], [0xCC, 0x00, 0xFF]], dtype=np.int32)


def list_images() -> list[str]:
    # files_trainable lists every finished mask; the folder is too big for GitHub's tree API.
    with urllib.request.urlopen(f"{RAW}/files_trainable") as r:
        lines = r.read().decode().split()
    return sorted(p.split("/", 1)[1] for p in lines if p.startswith("masks/"))


def mask_to_classes(rgb: np.ndarray) -> np.ndarray:
    d = ((rgb[:, :, None, :].astype(np.int32) - COLOURS[None, None]) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


def fetch(name: str):
    def get(path):
        with urllib.request.urlopen(f"{RAW}/{path}/{name}", timeout=60) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    img = np.array(get("imgs").resize((W, H), Image.BILINEAR))
    mask = mask_to_classes(np.array(get("masks").resize((W, H), Image.NEAREST)))
    return name, img, mask


def main(n: int = 1000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = list_images()
    print(f"{len(names)} images listed; sampling {n}", flush=True)
    sample = random.Random(0).sample(names, n)
    rows = []
    with ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(fetch, sample), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"  {i}/{n}", flush=True)
    np.savez_compressed(OUT / "comma1k_192.npz", names=np.array([r[0] for r in rows]),
                        images=np.stack([r[1] for r in rows]), masks=np.stack([r[2] for r in rows]))
    print(f"saved {len(rows)} -> {OUT / 'comma1k_192.npz'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
