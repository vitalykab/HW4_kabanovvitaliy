"""Predict bird masks without ground truth. Use the same postprocessing for evaluation."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data import image_files, image_iou, pair_files, prepare_image, read_mask


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device):
    from model import create_model

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint["config"]


def restore_mask(logits_1hw, shape_hw, threshold=0.5):
    """Interpolate continuous logits on the pixel grid before applying the threshold."""
    if not 0 < threshold < 1:
        raise ValueError("Probability threshold must be strictly between 0 and 1.")
    if logits_1hw.ndim != 3 or logits_1hw.shape[0] != 1:
        raise ValueError("Expected single-channel logits with shape [1,H,W].")
    logits = logits_1hw.detach().to(device="cpu", dtype=torch.float32)
    resized = F.interpolate(logits[None], size=shape_hw, mode="bilinear", align_corners=False)
    return resized[0, 0].numpy() >= math.log(threshold / (1 - threshold))


def score_batch(logits, masks, threshold=0.5):
    if len(logits) != len(masks):
        raise ValueError("Logits and target batch sizes differ.")
    logits = logits.detach().cpu()
    return [image_iou(restore_mask(logit, mask.shape, threshold), mask)
            for logit, mask in zip(logits, masks)]


@torch.inference_mode()
def iter_predictions(model, images_root, paths, size, device, batch_size=8):
    if batch_size < 1:
        raise ValueError("Batch size must be at least one.")
    model.eval()
    root = Path(images_root)
    for offset in range(0, len(paths), batch_size):
        batch_paths = paths[offset:offset + batch_size]
        images, shapes = zip(*(prepare_image(root / p, size) for p in batch_paths))
        logits = model(torch.stack(images).to(device)).detach().cpu()
        for rel, logit, shape in zip(batch_paths, logits, shapes):
            yield rel, restore_mask(logit, shape)


def evaluate_model(model, images_root, masks_root, size, device, batch_size=8):
    pairs = pair_files(images_root, masks_root)
    targets = dict(pairs)
    predictions = iter_predictions(model, images_root, list(targets), size, device, batch_size)
    scores = [image_iou(pred, read_mask(Path(masks_root) / targets[rel]))
              for rel, pred in predictions]
    return float(np.mean(scores))


def write_predictions(model, images_root, output_root, size, device, batch_size=8):
    images_root = Path(images_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root.is_relative_to(images_root) or images_root.is_relative_to(output_root):
        raise ValueError("Input and output image trees must be disjoint; choose sibling directories.")
    paths = image_files(images_root)
    expected = {rel.with_suffix(".png") for rel in paths}
    existing = {
        path.relative_to(output_root) for path in output_root.rglob("*")
        if path.suffix.lower() == ".png" and (path.is_file() or path.is_symlink())
    }
    extra = sorted(existing - expected)
    if extra:
        raise ValueError(f"Output contains PNGs outside the requested set, including {extra[0]}. "
                         "Choose a separate output directory.")
    for rel in expected:
        destination = output_root / rel
        if destination.resolve() != destination:
            raise ValueError(f"Choose an output path without symlinks: {destination}")
    for rel, pred in iter_predictions(model, images_root, paths, size, device, batch_size):
        out = output_root / rel.with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8) * 255).save(out)
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, cfg = load_checkpoint(args.weights, device)
    n = write_predictions(model, args.images, args.output, cfg["size"], device, args.batch_size)
    print(f"Saved {n} PNG masks to {args.output}")


if __name__ == "__main__":
    main()
