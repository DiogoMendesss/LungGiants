"""Save CT intensity histograms for nodule voxels in the configured datasets."""

import argparse
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml

from data.dataset_index import index_folders


DOWNSTREAM = Path(__file__).resolve().parent
DEBUG_CASES = 10
SEED = 42
BINS = np.linspace(0, 1, 51)


def matched_pairs(root, name, folders):
    images = index_folders(root, folders["images"], kind="image")
    masks = index_folders(root, folders["nod_masks"], kind="mask")
    case_ids = sorted(images.keys() & masks.keys())
    missing = len(images) - len(case_ids)
    if missing:
        print(f"{name}: skipped {missing} CTs without a matching nodule mask")
    return [(images[case_id], masks[case_id]) for case_id in case_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true", help="Sample up to 10 pairs per subplot.")
    parser.add_argument("--data-root", type=Path, help="Override the root in datasets.yaml.")
    parser.add_argument("--output", type=Path,
                        default=DOWNSTREAM / "reports" / "nodule_intensity_histograms.png",
                        help="Path for the saved figure.")
    args = parser.parse_args()

    matplotlib.use("Agg")
    with (DOWNSTREAM / "configs" / "datasets.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    root = args.data_root or Path(config["root"])

    groups = {}
    for split, datasets in config["real"].items():
        groups[f"Real {split}"] = [
            pair
            for name, folders in datasets.items()
            for pair in matched_pairs(root, f"{split}/{name}", folders)
        ]

    for name, folders in config["synthetic"].items():
        if "m2w_rlsn" not in name:
            groups[name] = matched_pairs(root, name, folders)

    if args.debug:
        rng = random.Random(SEED)
        groups = {
            name: rng.sample(pairs, min(DEBUG_CASES, len(pairs)))
            for name, pairs in groups.items()
        }

    histograms = {}
    for name, pairs in groups.items():
        counts = np.zeros(len(BINS) - 1, dtype=np.int64)
        for image_path, mask_path in pairs:
            ct = nib.load(image_path)
            mask = nib.load(mask_path)
            if ct.shape != mask.shape:
                raise ValueError(f"CT and nodule mask shapes differ for {image_path}")

            nodule_values = np.asarray(ct.dataobj)[np.asarray(mask.dataobj) > 0]
            case_counts, _ = np.histogram(nodule_values, bins=BINS)
            if case_counts.sum() != nodule_values.size:
                raise ValueError(f"Nodule intensities must be finite and in [0, 1]: {image_path}")
            counts += case_counts

        histograms[name] = counts
        print(f"{name}: {len(pairs)} cases, {counts.sum():,} nodule voxels")

    nrows = (len(histograms) + 1) // 2
    fig, axes = plt.subplots(
        nrows, 2, figsize=(10, 2.8 * nrows), sharex=True, sharey=True,
        squeeze=False, layout="constrained",
    )

    for ax, (name, counts) in zip(axes.flat, histograms.items()):
        ax.set_title(f"{name} ({len(groups[name])} cases)")
        ax.tick_params(labelbottom=True, labelleft=True)
        total = counts.sum()
        if total:
            ax.stairs(100 * counts / total, BINS, fill=True)
        else:
            ax.text(0.5, 0.5, "No nodule voxels", ha="center", transform=ax.transAxes)

    axes[0, 0].set_xlim(0, 1)
    fig.supxlabel("CT intensity")
    fig.supylabel("Nodule voxels (%)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
