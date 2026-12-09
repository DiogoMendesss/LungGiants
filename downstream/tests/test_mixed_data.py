"""Patient-level mix selection, mask resolution, and real-only evaluation."""

import json
from pathlib import Path

import pytest
import yaml

from data.dataset_index import build_real_index
from data.experiment_data import FOLDS, build_experiment_data, save_case_manifest, select_synthetic_ids


def make_folders(root, prefix, ids):
    folders = {}
    for key, leaf in (("images", "ct"), ("nod_masks", "nodulemask"), ("ts_masks", "ts_out")):
        folder = root / prefix / leaf
        folder.mkdir(parents=True)
        for case_id in ids:
            (folder / f"{case_id}.nii.gz").touch()
        folders[key] = str(folder.relative_to(root))
    return folders


@pytest.fixture
def cohort(tmp_path):
    real = {"train": {}, "test": {}}
    all_ids = []
    for name in ("LIDC", "LNDb"):
        ids = [f"{name}-{i:04d}" for i in range(10)]
        test_ids = [f"{name}-9999"]
        real["train"][name] = make_folders(tmp_path, f"real/train/{name}", ids)
        real["test"][name] = make_folders(tmp_path, f"real/test/{name}", test_ids)
        all_ids.extend(ids + test_ids)
    # Include generated validation/test IDs: neither may enter training.
    conditioned = make_folders(tmp_path, "conditioned", all_ids)
    independent = make_folders(tmp_path, "independent", [f"gen-{i:04d}" for i in range(30)])
    config = {
        "root": str(tmp_path),
        "split": {"seed": 42, "validation_fraction": .2, "stratify_by_dataset": True},
        "real": real,
        "synthetic": {
            "conditioned": {**conditioned, "conditioned_on_real": True},
            "other_generator": {**conditioned, "conditioned_on_real": True},
            "independent": {**independent, "conditioned_on_real": False},
        },
    }
    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(yaml.safe_dump(config))
    split_path = tmp_path / "split.json"
    index = build_real_index(config_path, split_path)

    def build(real_percent=50, synthetic_percent=50, name="conditioned", classes="nodule",
              *, fold=None):
        config_path.write_text(yaml.safe_dump(config))
        experiment = tmp_path / "experiment.yaml"
        experiment.write_text(yaml.safe_dump({"data": {
            "real_percent": real_percent, "synthetic_percent": synthetic_percent,
            "synthetic_dataset": name,
        }}))
        return build_experiment_data(config_path, experiment, split_path, classes, fold=fold)

    return tmp_path, config, index, build


def ids(cases):
    return {case["patient_id"] for case in cases}


@pytest.mark.parametrize("percent", [25, 50, 75])
def test_complementary_mix_and_fixed_evaluation(cohort, percent):
    _, _, index, build = cohort
    baseline = build(100, 0, None)
    train, val, test = build(percent, 100 - percent)
    real = [case for case in train if case["source"] == "real"]
    synthetic = [case for case in train if case["source"] == "synthetic"]
    assert len(real) == 16 * percent / 100
    assert len(train) == 16
    assert not ids(real) & ids(synthetic)
    assert ids(train) == ids(index["train"])
    assert not ids(train) & (ids(val) | ids(test))
    assert val == baseline[1] and test == baseline[2]
    assert all(case["source"] == "real" for case in val + test)
    assert train == build(percent, 100 - percent)[0]
    other = build(percent, 100 - percent, "other_generator")[0]
    assert ids([case for case in other if case["source"] == "synthetic"]) == ids(synthetic)
    assert {dataset: sum(case["source_dataset"] == dataset for case in real)
            for dataset in ("LIDC", "LNDb")} == {"LIDC": len(real) // 2, "LNDb": len(real) // 2}


def test_odd_complement_does_not_duplicate_rounded_case():
    cases = [{"patient_id": str(i), "dataset": "LIDC"} for i in range(5)]
    index = {"train": cases, "val": [], "test": []}
    selected = select_synthetic_ids(index, cases[:3], {"conditioned_on_real": True},
                                    50, 50, {str(i): "path" for i in range(5)}, 42)
    assert selected == ["3", "4"]


@pytest.mark.parametrize("real_percent,synthetic_percent,expected,overlap", [
    (100, 50, 24, 8), (50, 100, 24, 8), (100, 100, 32, 16), (0, 100, 16, 0),
    (0, 25, 4, 0),
])
def test_full_pool_exception_still_excludes_held_out(cohort, real_percent, synthetic_percent,
                                                   expected, overlap):
    _, _, index, build = cohort
    train, val, test = build(real_percent, synthetic_percent)
    real = [case for case in train if case["source"] == "real"]
    synthetic = [case for case in train if case["source"] == "synthetic"]
    assert len(train) == expected
    assert len(ids(real) & ids(synthetic)) == overlap
    assert ids(train) <= ids(index["train"])
    assert not ids(train) & (ids(val) | ids(test))
    assert len({case["sample_id"] for case in train}) == len(train)


def test_independent_uses_real_baseline_and_saves_provenance(cohort):
    root, _, _, build = cohort
    result = build(name="independent")
    synthetic = [case for case in result[0] if case["source"] == "synthetic"]
    assert len(synthetic) == 8  # Half of 16 real training cases, not half of 30 generated cases.
    assert all(case["source_patient_id"] == "" for case in synthetic)
    assert result == build(name="independent")
    manifest = root / "selected.json"
    save_case_manifest(manifest, result)
    saved = json.loads(manifest.read_text())
    assert saved == dict(zip(("train", "val", "test"), result))


@pytest.mark.parametrize("name,baseline_fold", [
    ("conditioned", "R1S2"),
    ("independent", "R1S1"),
])
def test_50_50_folds_reuse_baseline_and_holdouts(cohort, name, baseline_fold):
    _, _, index, build = cohort
    baseline = build(name=name)
    r1 = ids(case for case in baseline[0] if case["source"] == "real")
    r2 = ids(index["train"]) - r1
    old_synthetic = ids(case for case in baseline[0] if case["source"] == "synthetic")
    mixes = {fold: build(name=name, fold=fold) for fold in FOLDS}
    assert mixes[baseline_fold] == baseline

    if name == "conditioned":
        synthetic_halves = {"1": r1, "2": r2}
    else:
        s2 = ids(case for case in mixes["R1S2"][0] if case["source"] == "synthetic")
        synthetic_halves = {"1": old_synthetic, "2": s2}
    assert not synthetic_halves["1"] & synthetic_halves["2"]

    for fold, (train, val, test) in mixes.items():
        real = [case for case in train if case["source"] == "real"]
        synthetic = [case for case in train if case["source"] == "synthetic"]
        assert len(real) == len(synthetic) == 8
        assert ids(real) == {"1": r1, "2": r2}[fold[1]]
        assert ids(synthetic) == synthetic_halves[fold[3]]
        assert len({case["sample_id"] for case in train}) == len(train)
        assert not ids(train) & (ids(val) | ids(test))
        assert (val, test) == baseline[1:]


def test_second_independent_half_needs_enough_distinct_cases(cohort):
    root, config, _, build = cohort
    folder = root / config["synthetic"]["independent"]["images"]
    for path in sorted(folder.iterdir())[15:]:
        path.unlink()
    build(name="independent", fold="R1S1")
    with pytest.raises(ValueError, match="only 15 available"):
        build(name="independent", fold="R1S2")


@pytest.mark.parametrize("real_percent,synthetic_percent,name", [(100, 0, None), (100, 100, "conditioned")])
def test_fold_requires_50_50_mix(cohort, real_percent, synthetic_percent, name):
    with pytest.raises(ValueError, match="requires a 50/50"):
        cohort[3](real_percent, synthetic_percent, name, fold="R1S1")


def test_independent_rejects_insufficient_pool(cohort):
    root, config, _, build = cohort
    folder = root / config["synthetic"]["independent"]["images"]
    for path in sorted(folder.iterdir())[5:]:
        path.unlink()
    with pytest.raises(ValueError, match="only 5 available"):
        build(name="independent")


@pytest.mark.parametrize("key,description", [("images", "image"), ("nod_masks", "nod_mask"),
                                             ("ts_masks", "ts_mask")])
def test_missing_selected_files_fail_without_resampling(cohort, key, description):
    root, config, _, build = cohort
    train, _, _ = build(classes="lung+nodule")
    selected = next(case for case in train if case["source"] == "synthetic")
    (root / config["synthetic"]["conditioned"][key] / f"{selected['case_id']}.nii.gz").unlink()
    with pytest.raises(ValueError, match=f"missing {description}"):
        build(classes="lung+nodule")


def test_multiple_mask_folders_and_optional_ts(cohort):
    root, config, _, build = cohort
    settings = config["synthetic"]["conditioned"]
    for key in ("nod_masks", "ts_masks"):
        settings[key] = [config["real"]["train"][dataset][key] for dataset in ("LIDC", "LNDb")]
    train, _, _ = build(classes="lung+nodule")
    synthetic = [case for case in train if case["source"] == "synthetic"]
    assert all("real" in Path(case["nod_mask"]).parts for case in synthetic)
    settings["ts_masks"] = "nonexistent"
    build(classes="nodule")
    with pytest.raises(FileNotFoundError):
        build(classes="lung+nodule")
    settings["nod_masks"] *= 2
    with pytest.raises(ValueError, match="Duplicate mask IDs"):
        build()


def test_unknown_conditioning_id_rejected(cohort):
    root, config, _, build = cohort
    (root / config["synthetic"]["conditioned"]["images"] / "unknown.nii.gz").touch()
    with pytest.raises(ValueError, match="Unknown synthetic conditioning"):
        build()


@pytest.mark.parametrize("value", [-1, 101, float("nan"), float("inf"), "50", True])
@pytest.mark.parametrize("field", ["real_percent", "synthetic_percent"])
def test_invalid_percentages(cohort, value, field):
    with pytest.raises(ValueError, match=field):
        cohort[3](**{field: value})


def test_invalid_experiments(cohort):
    build = cohort[3]
    for real, synth, name, message in (
        (0, 0, None, "no training cases"),
        (100, 0, "conditioned", "null"),
        (50, 50, None, "configured synthetic_dataset"),
        (50, 50, "typo", "configured synthetic_dataset"),
        (25, 50, "conditioned", "must sum to 100"),
        (75, 75, "conditioned", "must sum to 100"),
    ):
        with pytest.raises(ValueError, match=message):
            build(real, synth, name)


@pytest.mark.parametrize("classes", ["nodule", "lung+nodule"])
@pytest.mark.parametrize("name,lung_key", [
    ("conditioned", "ts_mask"), ("independent", "ts_mask"), ("independent", "lung_mask"),
])
def test_mixed_nifti_batch_loads(cohort, classes, name, lung_key):
    np = pytest.importorskip("numpy")
    nib = pytest.importorskip("nibabel")
    pytest.importorskip("monai")
    from monai.data import Dataset, DataLoader
    from data.transforms import build_transforms

    _, config, _, build = cohort
    settings = config["synthetic"][name]
    settings["intensity_range"] = [-1000, 1000]
    if lung_key == "lung_mask":
        settings["images"] = [settings["images"]]
        settings["lung_masks"] = [settings.pop("ts_masks")]
    train, _, _ = build(name=name, classes=classes)
    records = [next(case for case in train if case["source"] == source)
               for source in ("real", "synthetic")]
    assert "intensity_range" not in records[0]
    assert records[1]["intensity_range"] == [-1000, 1000]
    for case in records:
        for key in ("image", "nod_mask", "ts_mask", "lung_mask"):
            if key not in case:
                continue
            array = np.zeros((4, 4, 4), dtype=np.float32)
            if key == "image":
                array[:] = 0.25 if case["source"] == "real" else -500
            elif key == "nod_mask":
                array[1, 1, 1] = 1  # Binary masks also work for generated cases.
            else:
                array[:3, :3, :3] = 1 if key == "lung_mask" else 28
            nib.save(nib.Nifti1Image(array, np.eye(4)), case[key])
    dataset = Dataset(records, build_transforms(
        expected_shape=(4, 4, 4), classes=classes,
    ))
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["source"] == ["real", "synthetic"]
    assert tuple(batch["image"].shape) == (2, 1, 4, 4, 4)
    assert (batch["image"] == .25).all()
    assert "intensity_range" not in batch
    assert set(batch["label"].unique().tolist()) == ({0, 1} if classes == "nodule" else {0, 1, 2})
    assert (batch["label"][0] == batch["label"][1]).all()
    assert not batch.keys() & {"nod_mask", "ts_mask", "lung_mask"}


@pytest.mark.parametrize("classes", ["nodule", "lung+nodule"])
@pytest.mark.parametrize("repeat_percent", [50, 100])
def test_real_repeat_preserves_inputs_and_excludes_held_out(cohort, classes, repeat_percent):
    _, config, index, build = cohort
    baseline = build(100, 0, None, classes=classes)
    # The real alias requires no synthetic dataset configuration.
    config.pop("synthetic")
    train, val, test = build(100, repeat_percent, "real", classes=classes)
    count = len(baseline[0])
    assert train[:count] == baseline[0]
    repeated = train[count:]
    assert len(repeated) == count * repeat_percent // 100
    originals = {case["patient_id"]: case for case in baseline[0]}
    for case in repeated:
        assert case == {
            **originals[case["patient_id"]],
            "sample_id": f"real_repeat/{case['patient_id']}",
        }
    assert ids(train) == ids(index["train"])
    assert not ids(train) & (ids(val) | ids(test))
    assert len({case["sample_id"] for case in train}) == len(train)
    assert all(case["source"] == "real" for case in train)
    assert (val, test) == baseline[1:]
    assert (train, val, test) == build(100, repeat_percent, "real", classes=classes)
