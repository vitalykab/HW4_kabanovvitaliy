"""Draw true and predicted mask boundaries for three reproducible validation examples."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from data import image_iou, pair_files, read_mask
from inference import iter_predictions, load_checkpoint, resolve_device


def draw_outline(ax, mask, *, color, linestyle):
    if mask.any():
        # Pad to close contours even when the object touches an image edge.
        ax.contour(
            np.arange(-1, mask.shape[1] + 1),
            np.arange(-1, mask.shape[0] + 1),
            np.pad(mask, 1),
            levels=[0.5],
            colors=[color],
            linestyles=[linestyle],
            linewidths=1.6,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    masks = dict(pair_files(args.images, args.masks))
    paths = sorted(masks, key=lambda p: hashlib.sha256(p.as_posix().encode()).digest())[
        :63
    ]
    if len(paths) < 3:
        raise ValueError("At least three paired validation images are required.")
    device = resolve_device(args.device)
    model, cfg = load_checkpoint(args.weights, device)
    rows = []
    contours = {}
    for rel, pred in iter_predictions(model, args.images, paths, cfg["size"], device):
        gt = read_mask(args.masks / masks[rel])
        name = rel.as_posix()
        rows.append(
            dict(
                image=name,
                iou=image_iou(pred, gt),
                height=gt.shape[0],
                width=gt.shape[1],
                true_positive=int((pred & gt).sum()),
                false_positive=int((pred & ~gt).sum()),
                false_negative=int((~pred & gt).sum()),
            )
        )
        contours[name] = (gt, pred)

    rows.sort(key=lambda row: (row["iou"], row["image"]))
    cases = [rows[0], rows[(len(rows) - 1) // 2], rows[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4))
    colors = ("#006599", "#cf4300")
    for ax, row, rank in zip(axes, cases, ["Минимум", "Медиана", "Максимум"]):
        gt, pred = contours[row["image"]]
        draw_outline(ax, gt, color=colors[0], linestyle="-")
        draw_outline(ax, pred, color=colors[1], linestyle="--")
        ax.set(xlim=(-1, gt.shape[1]), ylim=(gt.shape[0], -1), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#d3d8dc")
        ax.set_title(f"{rank} · IoU {row['iou']:.3f}")
    fig.legend(
        [
            Line2D([], [], color=colors[0]),
            Line2D([], [], color=colors[1], linestyle="--"),
        ],
        ["Разметка", "Предсказание"],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.15, wspace=0.12, left=0.03, right=0.97)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "example_contours.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    description = dict(
        sample="First 63 images sorted by SHA-256 of UTF-8 POSIX relative path, or all if fewer.",
        selection="Sort by native-resolution IoU, then relative path. Show minimum, lower median, maximum.",
        n_available=len(masks),
        n_sample=len(rows),
        device=str(device),
        size=cfg["size"],
        selected=cases,
        sample_scores=rows,
    )
    (args.output / "examples.json").write_text(
        json.dumps(description, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
