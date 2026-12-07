"""One experiment run: get the windows, train a target model, attack it, and time each step."""

import time
from functools import partial

import numpy as np
import torch

import attacks
import config
import models
import train

SPLITS = ["train", "val", "test"]


class Stopwatch:
    """Seconds between laps; waits for the GPU first, so its queued work is counted."""

    def __init__(self, device):
        self.device = device
        self.start = self.last = time.perf_counter()

    def lap(self):
        train.synchronize(self.device)
        now = time.perf_counter()
        seconds, self.last = now - self.last, now
        return round(seconds, 2)

    def total(self):
        return round(time.perf_counter() - self.start, 1)


def run_one(model_name, participant_ids, dataset, attack_names, rng, seed, device,
            epochs=config.EPOCHS, attack_options=None, model_options=None):
    """Train `model_name` on `participant_ids` of `dataset` and run the attacks in `attack_names`.

    Members are training windows, non-members are test windows (val windows were seen by
    early stopping, so they are left out). `model_options` go to the model's build()
    (e.g. {"pretrained": False}). Returns a dict of results, or None if a split has
    fewer than MIN_SPLIT_SIZE windows.

    Timing columns: seconds_data (cutting and balancing the windows), seconds_build,
    seconds_train (and seconds_per_epoch), seconds_eval (all windows of the 3 splits),
    seconds_attacks (LiRA's shadow models included; per attack in <attack>_seconds),
    seconds (all of it), peak_gpu_mb (most GPU memory in use at any point of the run).
    """
    clock = Stopwatch(device)
    on_gpu = torch.device(device).type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    units = models.input_units(model_name)
    if units == "normalized":
        splits = dataset.splits(participant_ids, rng)
    else:
        splits = dataset.splits(participant_ids, rng, units=units)
    if min(len(y) for _, y in splits.values()) < config.MIN_SPLIT_SIZE:
        return None

    tensors = {}
    for split, (X, y) in splits.items():
        tensors[split] = (torch.from_numpy(X).to(device), torch.from_numpy(y).to(device))
    seconds_data = clock.lap()

    settings = models.training_settings(model_name)
    model_options = model_options or {}
    torch.manual_seed(seed)
    model = build(model_name, dataset, device, model_options)
    seconds_build = clock.lap()
    epochs_run = train.train_model(model, tensors["train"], tensors["val"], epochs, seed, settings)
    seconds_train = clock.lap()

    module = models.get_module(model_name)
    result = {
        "model": model_name,
        "n_participants": len(participant_ids),
        "participants": "-".join(str(s) for s in participant_ids),
        "seed": seed,
        "n_params": models.count_params(model),
        "pretrained": getattr(module, "REPO", "") if model_options.get("pretrained", True) else "",
        "input_units": units,
        **settings,
        "epochs_run": epochs_run,
    }
    for split in SPLITS:
        result[f"n_{split}_windows"] = len(splits[split][1])

    logits = {}
    for split in SPLITS:
        logits[split], losses, accuracy = train.evaluate(model, *tensors[split], settings["batch_size"])
        result[f"{split}_loss"] = float(losses.mean())
        result[f"{split}_acc"] = accuracy
    result["loss_gap"] = result["test_loss"] - result["train_loss"]
    result["acc_gap"] = result["train_acc"] - result["test_acc"]
    seconds_eval = clock.lap()

    # attack windows: equally many members (train) and non-members (test)
    y_train, y_test = splits["train"][1], splits["test"][1]
    members, nonmembers = attacks.pick_balanced(len(y_train), len(y_test), rng)
    attack_data = attacks.AttackData(
        logits=np.concatenate([logits["train"][members], logits["test"][nonmembers]]),
        y=np.concatenate([y_train[members], y_test[nonmembers]]),
        is_member=np.concatenate([np.ones(len(members)), np.zeros(len(nonmembers))]),
        seed=seed,
        # shadow models (LiRA) may train on the train windows followed by the test windows
        pool_size=len(y_train) + len(y_test),
        pool_index=np.concatenate([members, len(y_train) + nonmembers]),
        train_shadow=partial(train_shadow, model_name, dataset, tensors, members, nonmembers,
                             device, epochs, settings, model_options),
    )
    result.update(attacks.run_attacks(attack_names, attack_data, attack_options))
    seconds_attacks = clock.lap()

    result.update({
        "seconds_data": seconds_data,
        "seconds_build": seconds_build,
        "seconds_train": seconds_train,
        "seconds_per_epoch": round(seconds_train / epochs_run, 3),
        "seconds_eval": seconds_eval,
        "seconds_attacks": seconds_attacks,
        "seconds": clock.total(),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated(device) / 2**20) if on_gpu else np.nan,
    })
    return result


def build(model_name, dataset, device, model_options=None):
    return models.build_model(model_name, dataset.n_channels, dataset.n_times, dataset.sampling_rate,
                              config.DROPOUT, channel_names=getattr(dataset, "channels", None),
                              **(model_options or {})).to(device)


def train_shadow(model_name, dataset, tensors, members, nonmembers, device, epochs, settings,
                 model_options, in_pool, seed):
    """Train a shadow model exactly like the target, on the pool windows where `in_pool` is True.

    The pool is the train windows followed by the test windows. Returns the shadow model's
    logits on the attack windows (members, then non-members).
    """
    X_train, y_train = tensors["train"]
    X_test, y_test = tensors["test"]
    n_train = len(y_train)
    pick_train = torch.from_numpy(np.flatnonzero(in_pool[:n_train])).to(device)
    pick_test = torch.from_numpy(np.flatnonzero(in_pool[n_train:])).to(device)
    X = torch.cat([X_train[pick_train], X_test[pick_test]])
    y = torch.cat([y_train[pick_train], y_test[pick_test]])

    torch.manual_seed(seed)
    shadow = build(model_name, dataset, device, model_options)
    train.train_model(shadow, (X, y), tensors["val"], epochs, seed, settings)

    attack_X = torch.cat([X_train[torch.from_numpy(members).to(device)],
                          X_test[torch.from_numpy(nonmembers).to(device)]])
    return train.predict_logits(shadow, attack_X, settings["batch_size"]).cpu().numpy()
