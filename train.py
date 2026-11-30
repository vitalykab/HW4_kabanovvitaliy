"""Train a bird U-Net, selecting weights by mean per-image IoU at native resolution."""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from data import BirdDataset
from inference import evaluate_model, resolve_device
from model import create_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def segmentation_loss(logits, targets, dice_weight):
    """Mix pixelwise BCE and a soft Dice loss averaged over images."""
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = logits.sigmoid()
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    total = probs.sum(dims) + targets.sum(dims)
    dice_loss = 1 - ((2 * intersection + 1) / (total + 1)).mean()
    return (1 - dice_weight) * bce + dice_weight * dice_loss


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def write_history(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def train(config, data_root, runs_dir, device, resume=False):
    run_dir = runs_dir / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    last = (
        torch.load(last_path, map_location="cpu", weights_only=True) if resume else None
    )
    if not resume and (last_path.exists() or best_path.exists()):
        raise FileExistsError(
            f"Run {run_dir} exists. Use --resume or a new runs directory."
        )
    if resume and last["config"] != config:
        raise ValueError("The checkpoint and YAML configuration differ.")

    seed = config["seed"]
    seed_all(seed)
    initial_run = config.get("init_from")
    model = create_model(pretrained=config["imagenet"] and not (initial_run or resume))
    if last:
        model.load_state_dict(last["model"])
    elif initial_run:
        initial = torch.load(
            runs_dir / initial_run / "best.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(initial["model"])
        print(f"Initialized from {initial_run}, epoch {initial['epoch']}.", flush=True)
        del initial
    model.to(device)

    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    decoder = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder, "lr": config["encoder_lr"]},
            {"params": decoder, "lr": config["decoder_lr"]},
        ],
        weight_decay=config["weight_decay"],
    )

    dataset = BirdDataset(data_root, "train", config["size"], augment=config["augment"])
    epochs = config["epochs"]

    def lr_multiplier(epoch):
        # Epoch 1 gets its full rate. Last epoch gets 10% of it.
        phase = min(epoch, epochs - 1) / max(1, epochs - 1)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    rows = []
    best_iou = -1.0
    if last:
        optimizer.load_state_dict(last["optimizer"])
        schedule.load_state_dict(last["schedule"])
        rows, best_iou = last["history"], last["best_iou"]
        del last

    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    hardware = {
        "torch": str(torch.__version__),
        "device": str(device),
        "train_images": len(dataset),
    }
    (run_dir / "environment.json").write_text(json.dumps(hardware, indent=2) + "\n")

    for epoch in range(len(rows) + 1, epochs + 1):
        tic = time.perf_counter()
        # A fresh seed per epoch also makes the shuffle and augmentations resumable.
        seed_all(seed + epoch)
        loader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config["workers"],
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        model.train()
        lrs = [group["lr"] for group in optimizer.param_groups]
        running = torch.zeros((), device=device)
        count = 0
        for images, masks in loader:
            images = images.to(device, memory_format=torch.contiguous_format)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = segmentation_loss(logits, masks, config["dice_weight"])
            loss.backward()
            optimizer.step()
            running += loss.detach() * len(images)
            count += len(images)

        model.eval()
        val_iou = float(
            evaluate_model(
                model,
                data_root / "val" / "images",
                data_root / "val" / "gt",
                config["size"],
                device,
                batch_size=config["eval_batch_size"],
            )
        )
        epoch_loss = running.item() / count
        if not math.isfinite(epoch_loss) or not math.isfinite(val_iou):
            raise FloatingPointError(
                f"Nonfinite loss or validation IoU at epoch {epoch}"
            )
        rows.append(
            dict(
                epoch=epoch,
                train_loss=epoch_loss,
                val_iou=val_iou,
                encoder_lr=lrs[0],
                decoder_lr=lrs[1],
                elapsed_seconds=round(time.perf_counter() - tic, 3),
            )
        )
        schedule.step()
        checkpoint = {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "val_iou": val_iou,
        }
        if val_iou > best_iou:
            best_iou = val_iou
            save_checkpoint(best_path, checkpoint)
        save_checkpoint(
            last_path,
            dict(
                **checkpoint,
                optimizer=optimizer.state_dict(),
                schedule=schedule.state_dict(),
                history=rows,
                best_iou=best_iou,
            ),
        )
        write_history(run_dir / "history.csv", rows)
        print(
            f"{config['name']} {epoch}/{epochs}: loss={epoch_loss:.5f}, "
            f"val IoU={val_iou:.5f}, best={best_iou:.5f}, {rows[-1]['elapsed_seconds']}s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from the last completed epoch."
    )
    args = parser.parse_args()
    train(
        yaml.safe_load(args.config.read_text()),
        args.data_root,
        args.runs_dir,
        resolve_device(args.device),
        args.resume,
    )


if __name__ == "__main__":
    main()
