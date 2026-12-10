"""Checks for the person-level experiment (run_person_mia.py, attacks/person_level.py).

On made-up recordings: no download needed. Run with: uv run pytest
"""

import glob
import sys

import numpy as np
import pandas as pd
import torch

import datasets
import run_person_mia
import train
from attacks import person_level
from datasets.segments import SPLITS
from tests.test_mi_dementia import write_fake_mi


def test_person_windows_are_the_windows_of_splits(tmp_path):
    write_fake_mi(tmp_path, n_subjects=3, days=2)
    dataset = datasets.load_dataset("openbmi", data_dir=str(tmp_path))
    people = dataset.participants
    windows = dataset.person_windows(people, np.random.default_rng(4))
    splits = dataset.splits(people, np.random.default_rng(4))
    for k, split in enumerate(SPLITS):
        chosen = windows["part"] == k
        X, y = splits[split]
        assert np.array_equal(windows["X"][chosen], X) and np.array_equal(windows["y"][chosen], y)
    for position in range(len(people)):           # every person has windows in every part
        assert set(windows["part"][windows["person"] == position]) == {0, 1, 2}
    seen = list(zip(windows["recording"], windows["start"]))
    assert len(seen) == len(set(seen))            # no window twice


def test_halves_are_exact_and_every_person_is_in_half_of_the_models():
    halves = run_person_mia.make_halves(40, 64, np.random.default_rng(0))
    assert halves.shape == (64, 40)
    assert (halves.sum(axis=1) == 20).all()                       # 20 people per model
    assert (halves.sum(axis=0) == 32).all()                       # every person in 32 of 64
    assert len({h.tobytes() for h in halves}) == 64               # all different


def test_person_lira_uses_only_models_that_did_not_train_on_the_person():
    rng = np.random.default_rng(1)
    n_people, per_person = 6, 5
    halves = run_person_mia.make_halves(n_people, 10, rng)
    person = np.repeat(np.arange(n_people), per_person)
    part = np.zeros(len(person), dtype=int)
    y = rng.integers(0, 2, len(person)).astype(float)
    logits = rng.normal(size=(len(halves), len(person)))
    target = 0
    before = person_level.lira_scores(logits, y, person, part, halves, target, 0)

    changed = logits.copy()
    for m in range(1, len(halves)):
        for p in np.flatnonzero(halves[m]):          # models that trained on person p
            changed[m, person == p] += 100.0
    after = person_level.lira_scores(changed, y, person, part, halves, target, 0)
    assert np.allclose(before, after)

    # by hand for person 0: Gaussian of the other models that left person 0 out
    sign = np.where(y == 1, 1.0, -1.0)
    stat = (logits * sign)[:, person == 0].mean(axis=1)
    out = [m for m in range(1, len(halves)) if not halves[m, 0]]
    expected = (stat[target] - stat[out].mean()) / (stat[out].std() + 1e-6)
    assert np.isclose(before[0], expected)


def test_person_loss_is_the_mean_loss_of_the_queried_part():
    person = np.array([0, 0, 1, 1, 0])
    part = np.array([0, 0, 0, 2, 2])
    y = np.array([1.0, 0.0, 1.0, 1.0, 1.0])
    logits = np.array([2.0, -1.0, 0.5, 3.0, -2.0])
    loss = np.logaddexp(0, -np.where(y == 1, logits, -logits))
    scores = person_level.loss_scores(logits, y, person, part, 3, query_part=0)
    assert np.allclose(scores[:2], [-loss[:2].mean(), -loss[2]]) and np.isnan(scores[2])


def test_short_run_trains_only_on_train_blocks_of_its_half(tmp_path, monkeypatch):
    data_dir, out = tmp_path / "data", tmp_path / "out"
    write_fake_mi(data_dir, n_subjects=4, days=1)
    trained_on = []
    real_train = train.train_model

    def recording_train(model, train_data, val_data, *args, **kwargs):
        trained_on.append((train_data[0].cpu().numpy(), val_data[0].cpu().numpy()))
        return real_train(model, train_data, val_data, *args, **kwargs)

    monkeypatch.setattr(train, "train_model", recording_train)
    monkeypatch.setattr(sys, "argv", ["run_person_mia.py", "--dataset", "openbmi", "--models", "EEGNet",
                                      "--people", "4", "--targets", "6", "--epochs", "1", "--device", "cpu",
                                      "--data-dir", str(data_dir), "--out", str(out)])
    run_person_mia.main()

    saved = np.load(glob.glob(str(out / "*_EEGNet_outputs.npz"))[0])
    dataset = datasets.load_dataset("openbmi", data_dir=str(data_dir))
    windows = dataset.person_windows(list(saved["pool"].astype(int)), np.random.default_rng(0))
    assert np.array_equal(windows["y"], saved["y"]) and saved["logits"].shape == (6, len(saved["y"]))
    for half, (X_train, X_val) in zip(saved["halves"], trained_on):
        in_half = half[saved["person"]]
        assert np.array_equal(X_train, windows["X"][in_half & (saved["part"] == 0)])
        assert np.array_equal(X_val, windows["X"][in_half & (saved["part"] == 1)])

    targets = pd.read_csv(glob.glob(str(out / "*_targets.csv"))[0])
    assert len(targets) == 6 and targets["person_test_lira_auc"].notna().all()
    assert targets["window_loss_auc"].between(0, 1).all()
    pooled = pd.read_csv(glob.glob(str(out / "*_pooled.csv"))[0])
    assert set(pooled["query"]) == {"train", "test", "window"}
    assert (pooled.loc[pooled["query"] != "window", "n_person_scores"] == 6 * 4).all()
