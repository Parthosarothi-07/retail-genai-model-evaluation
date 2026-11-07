"""Product photos from the DreamBooth dataset (Ruiz et al., CVPR 2023).

We use the five fashion products in the dataset. Each has 5-6 real photos.
Images were taken by the paper authors or come from Unsplash; see
dataset/references_and_licenses.txt in github.com/google/dreambooth.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

from PIL import Image

from common.utils import DATA_DIR

RAW_DIR = DATA_DIR / "raw" / "dreambooth"
BASE_URL = "https://raw.githubusercontent.com/google/dreambooth/main/dataset/"

# subject folder -> class noun used in prompts
SUBJECTS = {
    "backpack": "backpack",
    "colorful_sneaker": "sneaker",
    "fancy_boot": "boot",
    "pink_sunglasses": "sunglasses",
    "shiny_sneaker": "sneaker",
}

# Marketing scenes. Most are from the DreamBooth paper's object prompt list
# (Ruiz et al., 2023); the two retail scenes were added for this scenario.
PROMPTS = [
    "a {} on a white marble table, studio product photo",
    "a {} on a shop shelf in a clothing store",
    "a {} on a cobblestone street",
    "a {} on the beach",
    "a {} in the snow",
    "a {} on top of a wooden floor",
    "a {} with a city in the background",
    "a {} on top of pink fabric",
    "a {} floating on top of water",
    "a red {}",
]


def download(subject: str) -> Path:
    out = RAW_DIR / subject
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.jpg")):
        return out
    for i in range(20):
        name = f"{i:02d}.jpg"
        try:
            urllib.request.urlretrieve(BASE_URL + f"{subject}/{name}", out / name)
        except Exception:
            break  # no more images for this subject
    print(f"Downloaded {len(list(out.glob('*.jpg')))} images for {subject}")
    return out


def center_square(img: Image.Image, size: int = 512) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((size, size), Image.BICUBIC)


def load_images(subject: str, size: int = 512) -> list[Image.Image]:
    folder = download(subject)
    return [center_square(Image.open(p).convert("RGB"), size) for p in sorted(folder.glob("*.jpg"))]
