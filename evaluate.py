"""Measure mean per-image bird IoU in native resolution from an image and a mask tree."""

import argparse
from pathlib import Path
from inference import evaluate_model, load_checkpoint, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, cfg = load_checkpoint(args.weights, device)
    score = evaluate_model(model, args.images, args.masks, cfg["size"], device, args.batch_size)
    print(f"Mean per-image IoU: {score:.8f}")


if __name__ == "__main__":
    main()
