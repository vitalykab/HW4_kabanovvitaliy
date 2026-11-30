"""Score saved PNG predictions at native resolution, including alternate GT cutoffs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def png_tree(root):
    paths = {}
    for file in root.rglob("*"):
        rel = file.relative_to(root)
        if file.suffix.lower() != ".png" or not file.is_file():
            continue
        if any(s.startswith(".") or s == "__MACOSX" for s in rel.parts):
            continue
        key = rel.with_suffix("")
        if key in paths:
            raise ValueError(f"Duplicate PNG stem in {root}: {key}")
        paths[key] = file
    if not paths:
        raise ValueError(f"No PNG files under {root}")
    return paths


def score_masks(predictions, masks):
    pred_files = png_tree(predictions)
    gt_files = png_tree(masks)
    if pred_files.keys() != gt_files.keys():
        missing = sorted(gt_files.keys() - pred_files.keys())
        extra = sorted(pred_files.keys() - gt_files.keys())
        raise ValueError(f"Different PNG sets: missing {missing[:5]}, extra {extra[:5]}")

    names = ("gt>0", "gt>127", "gt==255")
    totals = dict.fromkeys(names, 0.0)
    empty = dict.fromkeys(names, 0)
    for key in sorted(gt_files):
        with Image.open(pred_files[key]) as im:
            if im.format != "PNG" or im.mode != "L":
                raise ValueError(f"Expected an 8-bit grayscale PNG: {pred_files[key]}")
            raw = np.array(im)
        if not np.all((raw == 0) | (raw == 255)):
            raise ValueError(f"Nonbinary prediction: {key}")
        pred = raw == 255
        with Image.open(gt_files[key]) as im:
            if im.mode == "P":
                im = im.convert("RGB")
            gt = np.array(im.getchannel(0))
        if gt.dtype == np.bool_:
            gt = gt.astype(np.uint8) * 255
        if gt.shape != pred.shape:
            raise ValueError(f"Size mismatch for {key}: {pred.shape} vs {gt.shape}")
        for name, target in zip(names, (gt > 0, gt > 127, gt == 255)):
            intersection = np.count_nonzero(pred & target)
            union = np.count_nonzero(pred | target)
            totals[name] += intersection / union if union else 1.0
            empty[name] += int(not target.any())

    n = len(gt_files)
    means = {k: v / n for k, v in totals.items()}
    return {"n": n, "mean_iou": means["gt>127"], "mean_iou_by_gt_rule": means,
            "empty_gt_by_rule": empty, "verified_png_values": [0, 255],
            "native_shapes_and_paths_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(score_masks(args.predictions, args.masks), indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
