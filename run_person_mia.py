"""Person-level membership inference: did the model train on ANY data of this person?

For one dataset: a fixed pool of --people people (default 40), drawn at random. For every
model type, --targets models (default 64) are trained, each on a different half of the
pool: --targets/2 random halves and their opposite halves, so every person is trained on
by exactly half of the models. Each person's recordings are split as usual (train, val
and test blocks, see the dataset's file); a model trains on the train blocks of its half
and stops early on their val blocks. No model ever trains on a test block, or on any
window of a person outside its half.

Every model is then attacked as the target:
- window level: members = train windows of its people, non-members = test windows of
  the same people, with the usual attacks (as run_participant_sweep.py, here with 20
  people). Equally many members and non-members are picked at random.
- person level: members = its people, non-members = the other half of the pool; one
  score per person, from the person's train blocks (person_train_*) or test blocks
  (person_test_*). Attacks "loss" and "lira"; LiRA uses the other models of the pool as
  shadow models, so it needs no extra training. See attacks/person_level.py.

Per target, AUC and TPR at 1% FPR are over its 20 + 20 people. The pooled file puts the
person scores of all targets of a model type together.

Output in results/person_level/ (or --out), file names starting with <date>_<time>_<dataset>:
  _targets.csv        one row per target model: training, accuracies, timing, attacks
  _pooled.csv         per model type and person-level attack: pooled AUC and TPR, and
                      the mean and standard deviation of the per-target AUC
  _<model>_outputs.npz  every model's logit on every window of the pool (with each
                      window's person, part, label, recording and start, and which
                      people each model trained on), so new attacks can be tried later
                      without retraining
Files are re-written after every trained model, so a crash keeps what was done.
"""

import argparse
import datetime
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import attacks
import config
import datasets
import models
import pipeline
import recording
import train
from attacks import person_level

WINDOW_ATTACKS = ["loss", "confidence", "max_confidence", "modified_entropy"]
PERSON_ATTACKS = ["loss", "lira"]
QUERIES = {"train": 0, "test": 2}     # person-level query -> part of the person's split
PARTS = {"train": 0, "val": 1, "test": 2}


def make_halves(n_people, n_models, rng):
    """`n_models` different halves of the pool [n_models, n_people] bool: random halves and their opposites."""
    if n_people % 2 or n_models % 2:
        raise ValueError("the number of people and of models must be even")
    halves, seen = [], set()
    while len(halves) < n_models:
        half = np.zeros(n_people, dtype=bool)
        half[rng.permutation(n_people)[:n_people // 2]] = True
        if half.tobytes() in seen:
            continue
        seen.update({half.tobytes(), (~half).tobytes()})
        halves += [half, ~half]
    return np.array(halves)


def scores_to_metrics(is_member, scores):
    """AUC and TPR at 1% FPR over the people (or windows) that have a score."""
    scored = np.isfinite(scores)
    is_member, scores = is_member[scored], scores[scored]
    if len(set(is_member)) < 2:     # e.g. LiRA with too few models to have OUT models
        return {"auc": np.nan, "tpr": np.nan, "n_scored": int(scored.sum())}
    return {"auc": float(roc_auc_score(is_member, scores)),
            "tpr": attacks.tpr_at_fpr(is_member, scores),
            "n_scored": int(scored.sum())}


def train_one(model_name, dataset, data, half, seed, device, epochs, settings):
    """Train one model on the train blocks of the people in `half`; its logits on every window."""
    in_half = torch.from_numpy(half[data["person_np"]]).to(device)
    pick = {name: torch.nonzero(in_half & (data["part"] == k)).ravel() for name, k in PARTS.items()}
    torch.manual_seed(seed)
    model = pipeline.build(model_name, dataset, device)
    start = time.perf_counter()
    epochs_run = train.train_model(model, (data["X"][pick["train"]], data["y"][pick["train"]]),
                                   (data["X"][pick["val"]], data["y"][pick["val"]]), epochs, seed, settings)
    train.synchronize(device)
    seconds_train = time.perf_counter() - start
    logits = train.predict_logits(model, data["X"], settings["batch_size"]).cpu().numpy()
    seconds_predict = time.perf_counter() - start - seconds_train
    return model, logits, epochs_run, seconds_train, seconds_predict


def accuracies(logits, windows, half):
    """Accuracy and loss on each part, for the people of the half and the others."""
    y, person, part = windows["y"], windows["person"], windows["part"]
    correct = (logits >= 0) == (y == 1)
    losses = np.logaddexp(0.0, -np.where(y == 1, logits, -logits))
    in_half = half[person]
    result = {}
    for name, k in PARTS.items():
        chosen = in_half & (part == k)
        result[f"{name}_acc"] = float(correct[chosen].mean())
        result[f"{name}_loss"] = float(losses[chosen].mean())
        result[f"n_{name}_windows"] = int(chosen.sum())
    for name, k in QUERIES.items():
        chosen = ~in_half & (part == k)
        result[f"unseen_{name}_acc"] = float(correct[chosen].mean())
        result[f"unseen_{name}_loss"] = float(losses[chosen].mean())
    result["acc_gap"] = result["train_acc"] - result["test_acc"]
    # within-person minus cross-person accuracy: how much better the model does on its own people
    result["person_acc_gap"] = result["test_acc"] - result["unseen_test_acc"]
    return result


def window_attacks(logits, windows, half, seed):
    """The usual window-level attacks: train vs test windows of the people the target trained on."""
    y, person, part = windows["y"], windows["person"], windows["part"]
    in_half = half[person]
    member_idx = np.flatnonzero(in_half & (part == 0))
    nonmember_idx = np.flatnonzero(in_half & (part == 2))
    members, nonmembers = attacks.pick_balanced(len(member_idx), len(nonmember_idx),
                                                np.random.default_rng(seed))
    chosen = np.concatenate([member_idx[members], nonmember_idx[nonmembers]])
    data = attacks.AttackData(logits=logits[chosen], y=y[chosen],
                              is_member=np.concatenate([np.ones(len(members)), np.zeros(len(nonmembers))]),
                              seed=seed)
    result = attacks.run_attacks(WINDOW_ATTACKS, data)
    return {f"window_{key}": value for key, value in result.items() if not key.endswith("_seconds")}


def person_attacks(all_logits, windows, halves, target):
    """Person-level attacks on model `target`: per-target metrics and the person scores."""
    result, scores = {}, {}
    for query, query_part in QUERIES.items():
        for attack in PERSON_ATTACKS:
            s = person_level.score(attack, all_logits, windows["y"], windows["person"], windows["part"],
                                   halves, target, query_part)
            scores[(query, attack)] = s
            metrics = scores_to_metrics(halves[target], s)
            for key, value in metrics.items():
                result[f"person_{query}_{attack}_{key}"] = value
    return result, scores


def pooled_rows(model_name, person_scores, halves, target_rows):
    """Per person-level attack: all targets' person scores together, plus the per-target AUC spread."""
    rows = []
    for (query, attack), per_target in person_scores.items():
        is_member = np.concatenate([halves[k] for k in range(len(per_target))])
        metrics = scores_to_metrics(is_member, np.concatenate(per_target))
        aucs = np.array([row[f"person_{query}_{attack}_auc"] for row in target_rows])
        rows.append({"model": model_name, "query": query, "attack": attack, "n_targets": len(per_target),
                     "pooled_auc": metrics["auc"], "pooled_tpr": metrics["tpr"],
                     "n_person_scores": metrics["n_scored"],
                     "mean_target_auc": float(aucs.mean()), "sd_target_auc": float(aucs.std(ddof=1))})
    for attack in WINDOW_ATTACKS:
        aucs = np.array([row[f"window_{attack}_auc"] for row in target_rows])
        tprs = np.array([row[f"window_{attack}_tpr"] for row in target_rows])
        rows.append({"model": model_name, "query": "window", "attack": attack, "n_targets": len(aucs),
                     "mean_target_auc": float(aucs.mean()), "sd_target_auc": float(aucs.std(ddof=1)),
                     "mean_target_tpr": float(tprs.mean())})
    return rows


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(datasets.DATASETS))
    parser.add_argument("--models", nargs="+", required=True, help=f"any of: {', '.join(models.MODELS)}")
    parser.add_argument("--people", type=int, default=40, help="people in the pool (even)")
    parser.add_argument("--targets", type=int, default=64, help="models per model type (even)")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--data-dir", default=None, help="default: data/<dataset>")
    parser.add_argument("--out", default=os.path.join(config.RESULTS_DIR, "person_level"))
    args = parser.parse_args()
    model_names = models.resolve_names(args.models)

    device = train.get_device(args.device)
    recording.print_environment(device)
    dataset = datasets.load_dataset(args.dataset, data_dir=args.data_dir)
    if len(dataset.participants) < args.people:
        raise ValueError(f"{dataset.name} has {len(dataset.participants)} people, fewer than --people {args.people}")
    rng = np.random.default_rng(args.seed)
    pool = [dataset.participants[i] for i in sorted(rng.choice(len(dataset.participants), args.people, replace=False))]
    halves = make_halves(args.people, args.targets, rng)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    prefix = os.path.join(args.out, f"{stamp}_{dataset.label}")
    os.makedirs(args.out, exist_ok=True)
    info = {**recording.run_info("person_level", dataset, device, args.epochs),
            "n_people": args.people, "n_targets": args.targets, "pool": "-".join(str(p) for p in pool)}
    print(f"{dataset.label}: pool of {args.people} people {pool}")
    print(f"{len(model_names)} model types x {args.targets} models, each on {args.people // 2} people")
    print(f"saving to {prefix}_*\n")

    window_cache = {}          # units -> windows (numpy); the same windows in either units
    target_rows, pooled = [], []
    for model_name in model_names:
        units = models.input_units(model_name)
        if units not in window_cache:
            # a fresh generator per units, so both units get the same windows
            window_cache[units] = dataset.person_windows(pool, np.random.default_rng(args.seed), units=units)
        windows = window_cache[units]
        data = {"X": torch.from_numpy(windows["X"]).to(device), "y": torch.from_numpy(windows["y"]).to(device),
                "part": torch.from_numpy(windows["part"]).to(device), "person_np": windows["person"]}
        settings = models.training_settings(model_name)
        module = models.get_module(model_name)
        n_windows = len(windows["y"])
        all_logits = np.full((args.targets, n_windows), np.nan, dtype=np.float32)
        epochs_run = np.zeros(args.targets, dtype=int)
        rows = []
        for k, half in enumerate(halves):
            seed = args.seed + k
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model, logits, epochs_run[k], seconds_train, seconds_predict = train_one(
                model_name, dataset, data, half, seed, device, args.epochs, settings)
            all_logits[k] = logits
            row = {**info, "model": model_name, "target": k, "seed": seed,
                   "people_in": "-".join(str(pool[i]) for i in np.flatnonzero(half)),
                   "n_params": models.count_params(model), "pretrained": getattr(module, "REPO", ""),
                   "input_units": units, **settings, "epochs_run": int(epochs_run[k]),
                   **accuracies(logits, windows, half),
                   "seconds_train": round(seconds_train, 2),
                   "seconds_per_epoch": round(seconds_train / epochs_run[k], 3),
                   "seconds_predict": round(seconds_predict, 2),
                   "peak_gpu_mb": (round(torch.cuda.max_memory_allocated(device) / 2**20)
                                   if torch.device(device).type == "cuda" else np.nan)}
            row.update(window_attacks(logits, windows, half, seed))
            rows.append(row)
            del model
            np.savez_compressed(f"{prefix}_{model_name}_outputs.npz", logits=all_logits[:k + 1],
                                halves=halves[:k + 1], epochs_run=epochs_run[:k + 1],
                                pool=np.array([str(p) for p in pool]), y=windows["y"],
                                person=windows["person"], part=windows["part"],
                                recording=windows["recording"], start=windows["start"])
            recording.save(target_rows + rows, f"{prefix}_targets.csv")
            print(f"[{model_name} {k + 1}/{args.targets}] test_acc={row['test_acc']:.3f} "
                  f"unseen_test_acc={row['unseen_test_acc']:.3f} window_loss_auc={row['window_loss_auc']:.3f} "
                  f"| {row['epochs_run']} epochs x {row['seconds_per_epoch']:.2f} s")

        # person-level attacks need every model of the pool (LiRA's shadow models)
        person_scores = {}
        for k, row in enumerate(rows):
            result, scores = person_attacks(all_logits, windows, halves, k)
            row.update(result)
            for key, s in scores.items():
                person_scores.setdefault(key, []).append(s)
        target_rows += rows
        recording.save(target_rows, f"{prefix}_targets.csv")
        model_pooled = pooled_rows(model_name, person_scores, halves, rows)
        pooled += model_pooled
        recording.save(pooled, f"{prefix}_pooled.csv")
        summary = pd.DataFrame(model_pooled)
        print(f"\n{model_name}:\n{summary[['query', 'attack', 'pooled_auc', 'pooled_tpr', 'mean_target_auc', 'sd_target_auc']].to_string(index=False)}\n")
        del data
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved {len(target_rows)} models to {prefix}_targets.csv and {prefix}_pooled.csv")


if __name__ == "__main__":
    main()
