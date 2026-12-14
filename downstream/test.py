"""Evaluate selected training runs on the fixed real test set and update an XLSX."""

import argparse
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from filelock import FileLock
from openpyxl import Workbook, load_workbook

import evaluate
from data.experiment_data import FOLDS


HERE = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = HERE / "runs_lung+nodule"
DEFAULT_TEST_SPLIT = HERE / "configs/splits/real_split.json"
BASELINE = "real_100"
EXPERIMENT_NAME = re.compile(r"real_(50|100)_([a-z0-9_-]+)_\1")
TIMESTAMP = re.compile(r"\d{8}_\d{6}_\d{6}")
SCORED_CHECKPOINT = re.compile(r"epoch=(\d+)-nodule_dice=(-?\d+(?:\.\d+)?)\.ckpt")
SHEETS = {
    "Case DSC": ("case_metrics", "dataset case_id class dsc model".split()),
    "Nodule DSC": (
        "nodule_metrics",
        ("label_id annotation attribute_issues size_class sphericity_class spiculation_class "
         "status target_voxels predicted_voxels true_positive_voxels assigned_components dsc "
         "dataset case_id model").split(),
    ),
    "Component Diagnostics": (
        "component_warnings", "model dataset case_id component_id voxel_count reason gt_labels".split(),
    ),
}


def selected_runs(data, splits, datasets, runs_dir):
    """Yield the workbook model ID, training experiment, and optional fold."""
    yield BASELINE, BASELINE, None
    experiment_names = {path.stem for path in (HERE / "configs/experiments").glob("*.yaml")}
    experiment_names.update(path.name for path in runs_dir.glob("real_*") if path.is_dir())
    for percent in ("50", "100"):
        if percent not in data and "both" not in data:
            continue
        if "all" in datasets:
            experiments = sorted(name for name in experiment_names
                                 if EXPERIMENT_NAME.fullmatch(name) and name.startswith(f"real_{percent}_"))
        else:
            experiments = [f"real_{percent}_{dataset}_{percent}" for dataset in dict.fromkeys(datasets)]
        for experiment in experiments:
            if percent == "50":
                for fold in dict.fromkeys(splits):
                    yield f"{experiment}_{fold}", experiment, fold
            else:
                yield experiment, experiment, None


def best_checkpoint(run_dir):
    checkpoints = run_dir / "checkpoints"
    if not checkpoints.is_dir():
        return None
    summary = run_dir / "report/summary.json"
    if summary.is_file():
        recorded = json.loads(summary.read_text(encoding="utf-8")).get("checkpoint")
        if recorded:
            checkpoint = checkpoints / Path(recorded.replace("\\", "/")).name
            if checkpoint.is_file():
                return checkpoint

    scored = []
    for checkpoint in checkpoints.glob("*.ckpt"):
        match = SCORED_CHECKPOINT.fullmatch(checkpoint.name)
        if match and checkpoint.is_file():
            epoch, dice = match.groups()
            scored.append((float(dice), -int(epoch), checkpoint))
    if scored:
        return max(scored)[2]
    for name in ("best.ckpt", "last.ckpt"):
        path = checkpoints / name
        if path.is_file():
            return path
    remaining = [path for path in checkpoints.glob("*.ckpt") if path.is_file()]
    if len(remaining) == 1:
        return remaining[0]
    return None


def find_checkpoint(experiment_dir, fold):
    """Look for the latest attempt with a checkpoint in the requested run."""
    if not experiment_dir.is_dir():
        return None
    runs = [path for path in experiment_dir.iterdir() if path.is_dir()]
    if fold:
        fold_name = re.compile(rf"{fold}(?:_(\d+))?")
        attempts = [(int(match.group(1) or 1), run) for run in runs
                    if (match := fold_name.fullmatch(run.name))]
    else:
        attempts = [(run.name, run) for run in runs if TIMESTAMP.fullmatch(run.name)]
    for _, run in sorted(attempts, reverse=True):
        checkpoint = best_checkpoint(run)
        if checkpoint is not None:
            return checkpoint
    return None


def infer(checkpoint, args, expected_ids):
    import torch

    config_dir = evaluate.config_directory(checkpoint)
    saved_split = json.loads((config_dir / "real_split.json").read_text(encoding="utf-8"))
    if set(saved_split["test"]) != expected_ids:
        raise ValueError(f"Saved test IDs for {checkpoint} differ from {DEFAULT_TEST_SPLIT}.")
    manifest_path = config_dir / "selected_cases.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ids = [row["case_id"] for row in manifest["test"]]
        if len(ids) != len(expected_ids) or set(ids) != expected_ids:
            raise ValueError(f"The saved manifest and test split disagree for {checkpoint}.")

    datasets = evaluate.read_yaml(config_dir / "datasets.yaml")
    training = evaluate.read_yaml(config_dir / "training.yaml")
    root = evaluate.resolve_data_root(args.data_root or datasets["root"])
    annotations = args.annotations_root or root.parent / "Lung_Nodule"
    model, classes = evaluate.load_model(checkpoint)
    cases = evaluate.evaluation_cases(datasets, saved_split, root, classes, annotations, ("test",))["test"]
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = args.precision
    if precision == "auto":
        precision = training.get("trainer", {}).get("precision", "32-true")
        if str(precision) in ("32", "32.0"):
            precision = "32-true"
    if precision not in ("32-true", "16-mixed", "bf16-mixed"):
        raise ValueError(f"{checkpoint} uses unsupported precision {precision}. Specify --precision.")
    if device.type != "cuda":
        precision = "32-true"
    return evaluate.evaluate_split(model, cases, classes, "test", args.output_file.parent,
                                   training["data"], device, precision, {"model_path": str(checkpoint)})


def open_results(path):
    if path.exists():
        workbook = load_workbook(path)
    else:
        workbook = Workbook()
        workbook.remove(workbook.active)
    for name, (_, fields) in SHEETS.items():
        sheet = workbook[name] if name in workbook else workbook.create_sheet(name)
        headers = [cell.value for cell in sheet[1]]
        if headers == [None] and sheet.max_row == 1:
            for column, field in enumerate(fields, 1):
                sheet.cell(1, column, field)
            sheet.freeze_panes = "A2"
        elif not set(fields).issubset(headers) or headers.count("model") != 1:
            workbook.close()
            raise ValueError(f"Unexpected columns in the {name!r} worksheet of {path}.")
    return workbook


def rows_with_models(sheet):
    column = [cell.value for cell in sheet[1]].index("model") + 1
    values = sheet.iter_rows(min_row=2, min_col=column, max_col=column, values_only=True)
    return ((row, model) for row, (model,) in enumerate(values, 2) if model is not None)


def replace_rows(sheet, model, records):
    matches = [row for row, name in rows_with_models(sheet) if name == model]
    while matches:
        end = start = matches.pop()
        while matches and matches[-1] == start - 1:
            start = matches.pop()
        sheet.delete_rows(start, end - start + 1)

    fields = [cell.value for cell in sheet[1]]
    for row in records:
        values = {**row, "model": model}
        sheet.append([json.dumps(value) if isinstance(value, (list, dict, tuple)) else value
                      for value in (values.get(field) for field in fields)])


def save_results(path, model, result, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reload under the lock so other jobs can append while this one runs inference.
    with FileLock(f"{path}.lock"):
        workbook = open_results(path)
        temporary = None
        try:
            if not overwrite and any(name == model for _, name in rows_with_models(workbook["Case DSC"])):
                return False
            for sheet_name, (key, _) in SHEETS.items():
                rows = result[key]
                if key == "case_metrics":
                    rows = [row for row in rows if row["status"] != "unavailable"]
                elif key == "nodule_metrics":
                    rows = [{**row, "dsc": round(row["dsc"], 4)} if row["dsc"] is not None else row
                            for row in rows]
                replace_rows(workbook[sheet_name], model, rows)

            with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as file:
                temporary = Path(file.name)
            workbook.save(temporary)
            temporary.replace(path)
        finally:
            workbook.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return True


def parse_bool(value):
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise argparse.ArgumentTypeError("expected true or false")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", choices=("50", "100", "both"), default=["50"],
                        help="Real training percentage. The real_100 baseline is always included.")
    parser.add_argument("--split", nargs="+", choices=FOLDS, default=FOLDS,
                        help="Training folds for 50/50 experiments (default: all four).")
    parser.add_argument("--dataset", nargs="+", default=["all"], metavar="DATASET",
                        help="Training datasets by name, e.g. land m2w_rlrn maisi_ct, or all.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-file", type=Path, default=HERE / "test_evaluation_folds.xlsx")
    parser.add_argument("--overwrite", type=parse_bool, default=False,
                        help="Replace existing metrics for selected models (default: false).")
    parser.add_argument("--data-root", type=Path, help="Override datasets.yaml root (LungNodule-nifti).")
    parser.add_argument("--annotations-root", type=Path, help="Override the original Lung_Nodule root.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("auto", "32-true", "16-mixed", "bf16-mixed"), default="auto")
    args = parser.parse_args(argv)
    args.dataset = [name.lower() for name in args.dataset]
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in args.dataset):
        parser.error("--dataset names may contain letters, numbers, underscores, and hyphens.")
    if args.output_file.suffix.lower() != ".xlsx":
        parser.error("--output-file must end in .xlsx.")
    args.output_file = args.output_file.resolve()

    existing = set()
    if args.output_file.exists() and not args.overwrite:
        with FileLock(f"{args.output_file}.lock"):
            workbook = open_results(args.output_file)
            try:
                existing = {name for _, name in rows_with_models(workbook["Case DSC"])}
            finally:
                workbook.close()
    expected_ids = set(json.loads(DEFAULT_TEST_SPLIT.read_text(encoding="utf-8"))["test"])
    for model, experiment, fold in selected_runs(args.data, args.split, args.dataset, args.runs_dir):
        checkpoint = find_checkpoint(args.runs_dir / experiment, fold)
        if checkpoint is None:
            print(f"Skipping {model} because no checkpoint was found in {args.runs_dir / experiment}", flush=True)
        elif model in existing:
            print(f"Skipping {model} because its metrics are already in {args.output_file}", flush=True)
        else:
            print(f"Evaluating {model} with {checkpoint}", flush=True)
            result = infer(checkpoint, args, expected_ids)
            if save_results(args.output_file, model, result, args.overwrite):
                print(f"Saved {model} to {args.output_file}", flush=True)
            else:
                print(f"Another job already saved the metrics for {model}", flush=True)


if __name__ == "__main__":
    main()
