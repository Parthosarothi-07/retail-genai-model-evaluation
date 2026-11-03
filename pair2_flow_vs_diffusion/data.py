"""Fashion-MNIST (Xiao et al., 2017): 70,000 greyscale 28x28 clothing images in
10 classes. Stands in for a fashion marketplace's product catalogue.

Downloaded directly from the official Zalando mirrors (no torchvision needed).
Images are scaled to [-1, 1], the usual range for diffusion and flow models.
"""
from __future__ import annotations

import gzip
import urllib.request

import numpy as np
import torch

from common.utils import DATA_DIR

RAW_DIR = DATA_DIR / "raw" / "fashion_mnist"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
]
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
NUM_CLASSES = 10


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FILES.values():
        path = RAW_DIR / fname
        if path.exists():
            continue
        for base in MIRRORS:
            try:
                print(f"Downloading {fname} from {base}")
                urllib.request.urlretrieve(base + fname, path)
                break
            except Exception as e:  # try the next mirror
                print(f"  failed ({e}); trying next mirror")
        else:
            raise RuntimeError(f"Could not download {fname}")


def _read_idx(path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[2:4], "big")
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load(split: str = "train") -> tuple[torch.Tensor, torch.Tensor]:
    """Returns images [N,1,28,28] in [-1,1] (float32) and labels [N] (long)."""
    download()
    x = _read_idx(RAW_DIR / FILES[f"{split}_x"]).astype(np.float32) / 127.5 - 1.0
    y = _read_idx(RAW_DIR / FILES[f"{split}_y"]).astype(np.int64)
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1,1] tensor -> uint8 numpy for saving images."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
