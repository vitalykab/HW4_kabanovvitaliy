"""Plot the epoch histories saved by train.py."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_histories(runs_dir: Path, output: Path) -> None:
    histories = sorted(runs_dir.glob("*/history.csv"))
    if not histories:
        raise FileNotFoundError(f"No */history.csv files in {runs_dir}")

    fig, (loss_ax, iou_ax) = plt.subplots(1, 2, figsize=(10.5, 5))
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6A4C93")
    handles = []
    for index, path in enumerate(histories):
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"No epochs in {path}")
        epochs = [int(row["epoch"]) for row in rows]
        losses = [float(row["train_loss"]) for row in rows]
        scores = [float(row["val_iou"]) for row in rows]
        best = max(range(len(rows)), key=scores.__getitem__)
        color = colors[index % len(colors)]

        style = dict(color=color, marker=".", linewidth=2, markersize=6)
        loss_ax.plot(epochs, losses, **style)
        label = f"{path.parent.name} · IoU {scores[best]:.3f} (эп. {epochs[best]})"
        line, = iou_ax.plot(epochs, scores, label=label, **style)
        handles.append(line)
        iou_ax.scatter(epochs[best], scores[best], facecolor="white", edgecolor=color,
                       linewidth=2, s=48, zorder=3)

    loss_ax.set_title("Ошибка на train")
    loss_ax.set_ylabel("Значение функции потерь")
    iou_ax.set_title("Качество на val")
    iou_ax.set_ylabel("Средний IoU по изображениям")
    for ax in (loss_ax, iou_ax):
        ax.set_xlabel("Эпоха в эксперименте")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False)
    fig.tight_layout(rect=(0, min(0.1 + 0.045 * len(handles), 0.45), 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/learning_curves.png"))
    args = parser.parse_args()
    plot_histories(args.runs_dir, args.output)
