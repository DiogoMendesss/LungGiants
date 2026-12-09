"""Resolve generated CTs to the masks belonging to their case IDs."""

import math
from pathlib import Path

from data.dataset_index import index_folders
from tasks import configured_lung_mask_key, mask_keys


def build_synthetic_cases(root, name, settings, selected_ids, images, classes,
                          real_train):
    """Load paths for the selected IDs; extra conditioning masks are permitted."""
    root = Path(root)
    masks = {
        key: index_folders(root, settings[f"{key}s"], kind="mask")
        for key in mask_keys(classes, configured_lung_mask_key(settings))
    }
    for key, paths in {"image": images, **masks}.items():
        missing = sorted(set(selected_ids) - paths.keys())
        if missing:
            raise ValueError(
                f"{name}: missing {key} for {len(missing)} selected cases: {missing[:10]}"
            )
    intensity = {}
    if "intensity_range" in settings:
        bounds = settings["intensity_range"]
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(bound) not in (int, float) or not math.isfinite(bound)
                       for bound in bounds) or bounds[0] >= bounds[1]):
            raise ValueError(f"{name}: intensity_range must contain two increasing finite bounds.")
        intensity["intensity_range"] = bounds

    conditioned = settings["conditioned_on_real"]
    records = []
    for case_id in sorted(selected_ids):
        if conditioned and case_id not in real_train:
            raise ValueError(f"{name}: conditioning patient is outside training: {case_id}")
        records.append({
            "case_id": case_id,
            "patient_id": case_id,
            "dataset": name,
            "source": "synthetic",
            "sample_id": f"synthetic/{name}/{case_id}",
            "source_patient_id": case_id if conditioned else "",
            "source_dataset": real_train[case_id]["dataset"] if conditioned else "",
            "image": images[case_id],
            **intensity,
            **{key: paths[case_id] for key, paths in masks.items()},
        })
    return records
