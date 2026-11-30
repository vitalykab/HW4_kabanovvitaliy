"""Image/mask matching, preprocessing and native-resolution segmentation metric."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _paths(root, suffixes):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    files = []
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.suffix.lower() not in suffixes or not path.is_file():
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in rel.parts):
            continue
        files.append(rel)
    if not files:
        raise ValueError(f"No supported files in {root}")
    return sorted(files)


def _by_stem(paths):
    by_stem = {}
    for rel in paths:
        key = rel.with_suffix("")
        if key in by_stem:
            raise ValueError(f"Duplicate relative stem: {by_stem[key]} and {rel}")
        by_stem[key] = rel
    return by_stem


def image_files(root):
    paths = _paths(root, IMAGE_SUFFIXES)
    _by_stem(paths)  # Two images must never map to the same output PNG.
    return paths


def pair_files(images_root, masks_root):
    images = _by_stem(_paths(images_root, IMAGE_SUFFIXES))
    masks = _by_stem(_paths(masks_root, {".png"}))
    if images.keys() != masks.keys():
        missing = sorted(images.keys() - masks.keys())
        extra = sorted(masks.keys() - images.keys())
        raise ValueError(f"Unpaired files: missing masks {missing[:5]}, extra masks {extra[:5]}")
    return [(images[key], masks[key]) for key in sorted(images)]


def read_mask(path):
    """Boolean native mask. Treat a palette as colors, then use its first channel."""
    with Image.open(path) as image:
        if image.mode == "P":
            image = image.convert("RGB")
        first = np.asarray(image.getchannel(0))
        if first.dtype == np.bool_:
            return first.copy()
        return first > 127


def _normalized_tensor(rgb, size):
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    pixels = np.array(resized, dtype=np.float32)
    pixels /= 255.0
    pixels -= MEAN
    pixels /= STD
    return torch.from_numpy(pixels.transpose(2, 0, 1))


def prepare_image(path, size):
    with Image.open(path) as source:
        w, h = source.size
        return _normalized_tensor(source.convert("RGB"), size), (h, w)


def image_iou(pred, gt):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask size mismatch: {pred.shape} vs {gt.shape}")
    intersection = np.count_nonzero(pred & gt)
    union = np.count_nonzero(pred | gt)
    return float(intersection / union) if union else 1.0


class BirdDataset(Dataset):
    """Return one normalized CHW image and its aligned binary 1HW training target."""

    def __init__(self, data_root, split, size, augment=False):
        root = Path(data_root) / split
        self.images_root = root / "images"
        self.masks_root = root / "gt"
        self.files = pair_files(self.images_root, self.masks_root)
        self.size = int(size)
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image_rel, mask_rel = self.files[index]
        with Image.open(self.images_root / image_rel) as source:
            image = source.convert("RGB")
        mask = Image.fromarray(read_mask(self.masks_root / mask_rel))
        if image.size != mask.size:
            raise ValueError(f"Size mismatch for {image_rel}: {image.size} vs {mask.size}")
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        target = torch.from_numpy(np.array(mask, dtype=np.float32))[None]
        return _normalized_tensor(image, self.size), target
