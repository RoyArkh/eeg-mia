"""How long will training take? A quick benchmark of every model on a dataset's window shape.

    uv run python time_models.py --dataset wbcic
    uv run python time_models.py --dataset dementia --models Deep4Net CBraMod LaBraM

No full training: each model takes `--steps` training steps and as many prediction
batches on random data of the dataset's shape (channels x window), with its own batch
size and optimizer. From the measured time per step and the number of windows in the
dataset's train and val splits (all participants, or --participants), it estimates:
- the time per epoch (training steps + validation),
- the time per run if early stopping ends it after `--typical-epochs` epochs, and at the
  maximum `--epochs` (the upper bound),
- the time per run with LiRA (1 target + `--shadows` shadow models, each trained like
  the target on about as many windows).
Peak GPU memory is for the model with one batch; a real run also keeps all windows on
the GPU (data_mb). Real runs record their measured times (seconds_* columns).
Saved to results/timing_<dataset>-stride<N>_<date>.csv.
"""

import argparse
import datetime
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import datasets
import models
import pipeline
import recording
import train
from attacks import lira


def time_model(model_name, dataset, device, steps, model_options):
    """Seconds to build, seconds per training step and per prediction batch, peak GPU MB."""
    settings = models.training_settings(model_name)
    batch_size = settings["batch_size"]
    on_gpu = device.type == "cuda"
    if on_gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    torch.manual_seed(0)
    model = pipeline.build(model_name, dataset, device, model_options)
    seconds_build = time.perf_counter() - start

    scale = 20.0 if models.input_units(model_name) == "microvolts" else 1.0
    x = torch.randn(batch_size, dataset.n_channels, dataset.n_times, device=device) * scale
    y = torch.randint(0, 2, (batch_size,), device=device).float()
    optimizer = train.make_optimizer(model, settings)

    def train_step():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(models.forward_logits(model, x), y)
        loss.backward()
        optimizer.step()

    model.train()
    for _ in range(3):                       # warm-up (CUDA kernels, memory pools)
        train_step()
    train.synchronize(device)
    start = time.perf_counter()
    for _ in range(steps):
        train_step()
    train.synchronize(device)
    seconds_step = (time.perf_counter() - start) / steps

    model.eval()
    with torch.no_grad():
        for _ in range(2):
            models.forward_logits(model, x)
        train.synchronize(device)
        start = time.perf_counter()
        for _ in range(steps):
            models.forward_logits(model, x)
        train.synchronize(device)
    seconds_predict = (time.perf_counter() - start) / steps

    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if on_gpu else np.nan
    return {"model": model_name, "n_params": models.count_params(model), "batch_size": batch_size,
            "optimizer": settings["optimizer"], "learning_rate": settings["learning_rate"],
            "seconds_build": seconds_build, "ms_per_train_step": 1000 * seconds_step,
            "ms_per_predict_batch": 1000 * seconds_predict, "peak_gpu_mb": peak_mb}


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=config.DATASET, choices=list(datasets.DATASETS))
    parser.add_argument("--models", nargs="+", default=["all"], help=f"any of: {', '.join(models.MODELS)}; or all")
    parser.add_argument("--participants", nargs="+", default=None, help="default: all of the dataset")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--steps", type=int, default=20, help="timed training steps per model")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="maximum epochs of a run")
    parser.add_argument("--typical-epochs", type=int, default=20,
                        help="epochs a run usually takes before early stopping")
    parser.add_argument("--shadows", type=int, default=lira.N_SHADOWS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    device = train.get_device(args.device)
    recording.print_environment(device)
    participants = args.participants
    if participants is not None and args.dataset != "tuab":
        participants = [int(p) for p in participants]
    dataset = datasets.load_dataset(args.dataset, data_dir=args.data_dir, stride=args.stride,
                                    participants=participants)
    splits = dataset.splits(dataset.participants, np.random.default_rng(config.SEED))
    n = {split: len(y) for split, (_, y) in splits.items()}
    data_mb = sum(n.values()) * dataset.n_channels * dataset.n_times * 4 / 2**20
    print(f"{dataset.label}: {len(dataset.participants)} participants, {dataset.n_channels} channels x "
          f"{dataset.n_times} samples at {dataset.sampling_rate:g} Hz; windows: train {n['train']}, "
          f"val {n['val']}, test {n['test']} ({data_mb:,.0f} MB as float32)\n")

    rows = []
    for model_name in models.resolve_names(args.models):
        try:
            row = time_model(model_name, dataset, device, args.steps, {})
        except Exception as error:   # e.g. Conv1DModel with 19 channels, CBraMod on 100 Hz data
            print(f"{model_name:<15} cannot run here: {str(error).splitlines()[0][:150]}")
            continue
        steps_per_epoch = math.ceil(n["train"] / row["batch_size"])
        predict_batches = math.ceil(n["val"] / row["batch_size"])
        all_batches = math.ceil(sum(n.values()) / row["batch_size"])
        epoch = (steps_per_epoch * row["ms_per_train_step"] + predict_batches * row["ms_per_predict_batch"]) / 1000
        evaluation = all_batches * row["ms_per_predict_batch"] / 1000
        run_typical = row["seconds_build"] + args.typical_epochs * epoch + evaluation
        row.update({"seconds_per_epoch": epoch, "minutes_per_run_typical": run_typical / 60,
                    "minutes_per_run_max": (row["seconds_build"] + args.epochs * epoch + evaluation) / 60,
                    "hours_per_lira_run_typical": (1 + args.shadows) * run_typical / 3600,
                    "data_mb": data_mb, "n_train_windows": n["train"]})
        rows.append(row)
        print(f"{model_name:<15} {row['n_params']:>11,} params | train step {row['ms_per_train_step']:7.1f} ms, "
              f"predict {row['ms_per_predict_batch']:6.1f} ms (batch {row['batch_size']}) | epoch "
              f"{epoch:6.1f} s | run {run_typical / 60:5.1f} min ({args.typical_epochs} ep), "
              f"{row['minutes_per_run_max']:5.1f} min ({args.epochs} ep) | LiRA x{args.shadows}: "
              f"{row['hours_per_lira_run_typical']:5.1f} h | GPU {row['peak_gpu_mb']:,.0f} MB")

    if rows:
        now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(config.RESULTS_DIR, f"timing_{dataset.label}_{now}.csv")
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        info = {"dataset": dataset.label, "device": str(device), "gpu": recording.run_info(
            "timing", dataset, device, args.epochs)["gpu"], "steps": args.steps}
        pd.DataFrame([{**info, **row} for row in rows]).to_csv(path, index=False)
        print(f"\nsaved to {path}")
        print("Estimates for runs on all these participants; a sweep's smaller runs take less.")


if __name__ == "__main__":
    main()
