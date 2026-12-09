"""Checks for WBCIC-SHU, OpenBMI and the dementia dataset on made-up recordings.

No download needed. Run with: uv run pytest
"""

import mne
import numpy as np
import pytest
import torch

import datasets
import pipeline
import prepare_data
from datasets import motor_imagery as mi
from datasets.segments import SPLITS

FS = mi.SAMPLING_RATE
WINDOW = mi.WINDOW_SECONDS * FS
TRIAL = 8 * FS                       # a trial every 8 s
DAY_MINUTES = 10


def write_fake_mi(folder, n_subjects=3, days=3):
    """Fake motor-imagery days: a 4-s labelled period every 8 s, left and right in random order."""
    rng = np.random.default_rng(3)
    n = DAY_MINUTES * 60 * FS
    for subject in range(1, n_subjects + 1):
        for day in range(1, days + 1):
            labels = np.full(n, -1, dtype=np.int8)
            for begin in range(FS, n - WINDOW, TRIAL):
                labels[begin:begin + WINDOW] = rng.integers(2)
            signal = rng.normal(size=(len(mi.CHANNELS), n)) * 15
            prepare_data.save(str(folder), f"S{subject:03d}_D{day}_R0", signal, labels, subject,
                              float(FS), mi.CHANNELS, day=day, run="0")


def day_and_start(rec, start):
    return int(rec.name.split("_D")[1].split("_")[0]), start


@pytest.mark.parametrize("name", ["wbcic", "openbmi"])
def test_mi_windows_are_trials_and_splits_cover_every_day(tmp_path, name):
    write_fake_mi(tmp_path)
    dataset = datasets.load_dataset(name, data_dir=str(tmp_path))
    assert dataset.n_channels == 16 and dataset.n_times == WINDOW and dataset.sampling_rate == FS
    trials_per_day = len(range(FS, DAY_MINUTES * 60 * FS - WINDOW, TRIAL))
    assert all(len(rec.starts) == trials_per_day for recs in dataset.recordings.values() for rec in recs)

    for subject in dataset.participants:
        per_split = dataset.time_split(subject)
        days = {split: {day_and_start(rec, s)[0] for rec, s, _ in per_split[split]} for split in SPLITS}
        assert days["train"] == days["val"] == days["test"] == {1, 2, 3}     # every split, every day
        seen = [day_and_start(rec, s) for split in SPLITS for rec, s, _ in per_split[split]]
        assert len(seen) == len(set(seen))                                    # no window twice
        n = {split: len(per_split[split]) for split in SPLITS}
        assert 0.5 < n["train"] / sum(n.values()) < 0.8

    splits = dataset.splits(dataset.participants, np.random.default_rng(0))
    for X, y in splits.values():
        assert X.shape[1:] == (16, WINDOW) and y.mean() == 0.5


def test_half_overlap_stride_still_gives_one_window_per_trial(tmp_path):
    write_fake_mi(tmp_path, n_subjects=1, days=1)
    a = datasets.load_dataset("wbcic", data_dir=str(tmp_path))
    b = datasets.load_dataset("wbcic", data_dir=str(tmp_path), stride=WINDOW // 2)
    assert [list(r.starts) for r in a.recordings[1]] == [list(r.starts) for r in b.recordings[1]]


def test_microvolt_windows_undo_the_normalization(tmp_path):
    write_fake_mi(tmp_path, n_subjects=2, days=2)
    dataset = datasets.load_dataset("wbcic", data_dir=str(tmp_path))
    normalized = dataset.splits(dataset.participants, np.random.default_rng(5))
    microvolts = dataset.splits(dataset.participants, np.random.default_rng(5), units="microvolts")
    for split in SPLITS:
        assert np.array_equal(normalized[split][1], microvolts[split][1])       # same windows
        ratio = microvolts[split][0].std() / normalized[split][0].std()
        assert 10 < ratio < 20                                                    # fake EEG: 15 uV
    with pytest.raises(ValueError, match="units"):
        dataset.splits(dataset.participants, np.random.default_rng(5), units="volts")


def fake_raw(fs=1000.0, seconds=60, stim=False):
    names = ["Cz"] + [ch.lower() if i % 2 else ch for i, ch in enumerate(mi.CHANNELS)]   # any case
    data = np.random.default_rng(0).normal(size=(len(names), int(fs * seconds))) * 20e-6
    info = mne.create_info(names, fs, "eeg")
    onsets, classes = [5.0, 15.0, 25.0], ["left_hand", "right_hand", "left_hand"]
    if stim:
        codes = {"left_hand": 2, "right_hand": 1}
        events = np.zeros((1, data.shape[1]))
        for onset, name in zip(onsets, classes):
            events[0, int(onset * fs)] = codes[name]
        raw = mne.io.RawArray(np.vstack([data, events]), mne.create_info(names + ["STI 014"], fs,
                                                                         ["eeg"] * len(names) + ["stim"]))
        return raw, codes
    raw = mne.io.RawArray(data, info)
    raw.set_annotations(mne.Annotations(onsets, [4.0] * 3, classes))
    return raw, {"left_hand": 1, "right_hand": 2}


@pytest.mark.parametrize("stim", [False, True])
@pytest.mark.parametrize("mi_start", [0.0, 1.5])
def test_mi_recording_labels_the_imagery_period(stim, mi_start):
    raw, event_id = fake_raw(stim=stim)
    signal, labels, n_trials = prepare_data.mi_recording(raw, event_id, mi_start)
    assert n_trials == 3 and signal.shape == (16, 60 * FS) and labels.shape == (60 * FS,)
    for onset, label in zip([5.0, 15.0, 25.0], [mi.LEFT, mi.RIGHT, mi.LEFT]):
        begin = int((onset + mi_start) * FS)
        assert (labels[begin:begin + WINDOW] == label).all()
        assert labels[begin - 1] == -1 and labels[begin + WINDOW] == -1
    assert (labels >= 0).sum() == 3 * WINDOW
    assert 5 < signal.std() < 30                                             # microvolts


def test_missing_channels_are_an_error():
    raw = mne.io.RawArray(np.zeros((2, 100)), mne.create_info(["C3", "C4"], 100.0, "eeg"))
    with pytest.raises(ValueError, match="not in the recording"):
        prepare_data.pick_channels(raw, mi.CHANNELS)


def write_fake_dementia(folder, n_people=20):
    rng = np.random.default_rng(4)
    for i in range(1, n_people + 1):
        label = i % 2
        n = 3 * 60 * FS
        signal = rng.normal(size=(19, n)) * (25 if label else 15)
        prepare_data.save(str(folder), f"sub-{i:03d}", signal, np.full(n, label), i, float(FS),
                          [f"ch{c}" for c in range(19)], group="A" if label else "C")


def test_dementia_splits_by_person(tmp_path):
    write_fake_dementia(tmp_path)
    dataset = datasets.load_dataset("dementia", data_dir=str(tmp_path))
    assert dataset.split_mode == "subject" and dataset.n_channels == 19 and dataset.n_times == 800
    splits = dataset.splits(dataset.participants, np.random.default_rng(0))
    for X, y in splits.values():
        assert len(y) > 0 and y.mean() == 0.5
    # 3 minutes per person = 45 windows; 50% overlap gives 89
    assert len(dataset.recordings[1][0].starts) == 45
    half = datasets.load_dataset("dementia", data_dir=str(tmp_path), stride=400)
    assert len(half.recordings[1][0].starts) == 89


def test_same_seed_gives_same_person_split_for_every_model(tmp_path):
    """The sweep gives each model run a generator made from the group's seed, so every model
    gets the same people in train/val/test; a shared generator would give a new split."""
    write_fake_dementia(tmp_path)
    dataset = datasets.load_dataset("dementia", data_dir=str(tmp_path))
    first = dataset.splits(dataset.participants, np.random.default_rng(7))
    again = dataset.splits(dataset.participants, np.random.default_rng(7), units="microvolts")
    for split in first:
        assert np.array_equal(first[split][1], again[split][1])
        # same windows (microvolt windows are the normalized ones times a per-channel scale)
        assert np.array_equal(np.sign(first[split][0]), np.sign(again[split][0]))
    shared = np.random.default_rng(7)
    dataset.splits(dataset.participants, shared)
    second_model = dataset.splits(dataset.participants, shared)
    assert not all(np.array_equal(first[s][0], second_model[s][0]) for s in first)


@pytest.mark.parametrize("model_name", ["Deep4Net", "CBraMod"])
def test_short_run_on_fake_mi_data_with_timing(tmp_path, model_name):
    write_fake_mi(tmp_path, n_subjects=2, days=2)
    dataset = datasets.load_dataset("wbcic", data_dir=str(tmp_path))
    options = {"pretrained": False} if model_name == "CBraMod" else None
    result = pipeline.run_one(model_name, dataset.participants, dataset, ["loss", "max_confidence"],
                              np.random.default_rng(0), seed=0, device=torch.device("cpu"), epochs=2,
                              model_options=options)
    assert result["epochs_run"] == 2
    for key in ["seconds_data", "seconds_build", "seconds_train", "seconds_per_epoch",
                "seconds_eval", "seconds_attacks", "seconds", "loss_seconds"]:
        assert result[key] >= 0, key
    assert result["seconds_train"] > 0 and np.isnan(result["peak_gpu_mb"])
    assert result["seconds"] >= result["seconds_train"]
    if model_name == "CBraMod":
        assert result["optimizer"] == "adamw" and result["batch_size"] == 64
        assert result["input_units"] == "microvolts" and result["pretrained"] == ""
    else:
        assert result["optimizer"] == "adam" and result["input_units"] == "normalized"
