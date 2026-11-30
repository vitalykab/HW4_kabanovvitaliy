"""Compare eager FP32 batch-1 and batched inference on identical validation images."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import image_iou, pair_files, prepare_image, read_mask
from inference import iter_predictions, load_checkpoint, score_batch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_pair(ordinary, fast, repeats, device, count):
    """Warm both paths and alternate the order to reduce thermal/order effects."""
    paths = {"ordinary": ordinary, "fast": fast}
    seconds = {name: [] for name in paths}
    for run in paths.values():
        run()
        synchronize(device)
    for repeat in range(repeats):
        order = ("ordinary", "fast") if repeat % 2 == 0 else ("fast", "ordinary")
        for name in order:
            synchronize(device)
            start = time.perf_counter()
            paths[name]()
            synchronize(device)
            seconds[name].append(time.perf_counter() - start)
    per_image = {
        name: [1000 * s / count for s in times] for name, times in seconds.items()
    }
    means = {name: statistics.mean(values) for name, values in per_image.items()}
    medians = {name: statistics.median(values) for name, values in per_image.items()}
    ranges = {name: [min(values), max(values)] for name, values in per_image.items()}
    return {
        "seconds_per_pass": seconds,
        "mean_ms_per_image": means,
        "median_ms_per_image": medians,
        "min_max_ms_per_image_across_passes": ranges,
        "speedup_ratio": means["ordinary"] / means["fast"],
        "time_reduction_pct": 100 * (1 - means["fast"] / means["ordinary"]),
    }


def evenly_spaced(pairs, limit):
    if limit is None or limit >= len(pairs):
        return pairs
    indices = np.linspace(0, len(pairs) - 1, num=limit, dtype=np.int64)
    return [pairs[i] for i in indices]


@torch.inference_mode()
def benchmark(args):
    device = torch.device(args.device)
    model, config = load_checkpoint(args.weights, device)
    model.eval()
    size = int(config["size"])
    pairs = evenly_spaced(pair_files(args.images, args.masks), args.limit)
    if not pairs:
        raise ValueError("No validation images")
    paths = [image for image, _ in pairs]
    masks = [read_mask(args.masks / mask) for _, mask in pairs]
    inputs = torch.stack([prepare_image(args.images / path, size)[0] for path in paths])
    inputs = inputs.to(device)
    single_batches = inputs.split(1)
    fast_batches = inputs.split(args.batch_size)

    def forward(batches):
        for batch in batches:
            model(batch)

    def native_masks(batch_size):
        for _ in iter_predictions(model, args.images, paths, size, device, batch_size):
            pass

    n = len(paths)
    timings = measure_pair(
        lambda: forward(single_batches),
        lambda: forward(fast_batches),
        args.repeats,
        device,
        n,
    )
    pipeline_timings = measure_pair(
        lambda: native_masks(1),
        lambda: native_masks(args.batch_size),
        args.repeats,
        device,
        n,
    )

    # Quality is measured separately from timing in each source image's own resolution.
    mean_iou = {}
    ablation = {0.3: [], 0.7: []}
    nearest = []
    for mode, batches in [("ordinary", single_batches), ("fast", fast_batches)]:
        scores = []
        start = 0
        for batch in batches:
            logits = model(batch).float().cpu()
            targets = masks[start : start + len(batch)]
            scores.extend(score_batch(logits, targets))
            if mode == "ordinary":
                for threshold, values in ablation.items():
                    values.extend(score_batch(logits, targets, threshold=threshold))
                for logit, gt in zip(logits, targets):
                    hard = (logit >= 0).float().view(1, 1, *logit.shape[-2:])
                    restored = F.interpolate(hard, size=gt.shape, mode="nearest")
                    nearest.append(image_iou(restored[0, 0].bool().numpy(), gt))
            start += len(batch)
        mean_iou[mode] = statistics.mean(scores)

    return {
        "device": str(device),
        "machine": platform.machine(),
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "input_size": size,
        "dtype": str(inputs.dtype),
        "ordinary_batch_size": 1,
        "fast_batch_size": args.batch_size,
        "count": n,
        "selection": "Evenly spaced over sorted validation relative paths",
        "image_paths": [str(path) for path in paths],
        "warmup_passes_per_mode": 1,
        "measured_passes_per_mode": args.repeats,
        "forward_only": timings,
        "image_to_native_mask_without_disk_write": pipeline_timings,
        "mean_native_iou": mean_iou,
        "iou_loss": mean_iou["ordinary"] - mean_iou["fast"],
        "postprocessing_mean_native_iou": {
            "bilinear_threshold_0.3": statistics.mean(ablation[0.3]),
            "bilinear_threshold_0.5": mean_iou["ordinary"],
            "bilinear_threshold_0.7": statistics.mean(ablation[0.7]),
            "threshold_0.5_then_nearest": statistics.mean(nearest),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=128,
        help="Use this many evenly spaced images. Set 0 for all images.",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    args = parser.parse_args()
    if args.repeats < 3 or args.limit < 0 or args.batch_size < 2:
        parser.error(
            "Pass at least 3 repeats, batch size at least 2 and a nonnegative limit."
        )
    args.limit = args.limit or None
    result = benchmark(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for mode in ("forward_only", "image_to_native_mask_without_disk_write"):
        print(
            mode,
            "mean ms/image",
            result[mode]["mean_ms_per_image"],
            "speedup",
            result[mode]["speedup_ratio"],
        )
    print("Mean native IoU", result["mean_native_iou"])


if __name__ == "__main__":
    main()
