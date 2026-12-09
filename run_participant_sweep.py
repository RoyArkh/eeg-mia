"""Attack strength vs number of training participants.

Cobilean et al. Experiment 1, HEALTHINF section 4.2 (Figs 2 and 4). The saved
train/test gaps also give HEALTHINF Fig 1 (attack AUC vs generalization gap).
Results are saved as a new file in results/, re-written after every trained model.

All models of one participant group get the same split and the same attack windows: each
model run gets its own random generator, made from the group's seed. (Before 12-09 the
models shared one generator in turn, so with the person split (dementia) every model got
different train/val/test people, and on the other datasets a different balanced subsample.)
"""

import argparse
import itertools
import math
import sys

import numpy as np

import attacks
import config
import datasets
import models
import pipeline
import recording
import train
from attacks import lira


MAX_LISTED = 100_000   # list every combination only when there are at most this many


def choose_combinations(participants, n, max_combos, rng):
    """All combinations of n participants, or `max_combos` random ones if there are more.

    With few participants (MoBI: at most 462 combinations) every combination is listed and
    `max_combos` are picked from the list. With many (EEGMMIDB, Sleep-EDF: up to 10^29) that
    list would never finish, so random combinations are drawn until enough different ones
    are found.
    """
    if math.comb(len(participants), n) <= MAX_LISTED:
        all_combos = list(itertools.combinations(participants, n))
        if len(all_combos) <= max_combos:
            return all_combos
        picked = rng.choice(len(all_combos), max_combos, replace=False)
        return [all_combos[i] for i in sorted(picked)]
    combos = []
    while len(combos) < max_combos:
        combo = tuple(participants[i] for i in sorted(rng.choice(len(participants), n, replace=False)))
        if combo not in combos:
            combos.append(combo)
    return combos


def main():
    sys.stdout.reconfigure(line_buffering=True)   # show progress at once, also through `| tee`
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=config.DATASET, choices=list(datasets.DATASETS))
    parser.add_argument("--models", nargs="+", default=config.MODELS,
                        help=f"any of: {', '.join(models.MODELS)}; or all")
    parser.add_argument("--attacks", nargs="+", default=config.ATTACKS,
                        help=f"any of: {', '.join(attacks.ATTACKS)}; or all")
    parser.add_argument("--counts", type=int, nargs="+", default=None,
                        help="numbers of participants to train on (default: 2 to all but one)")
    parser.add_argument("--combos", type=int, default=5, help="participant combinations per count")
    parser.add_argument("--stride", type=int, default=None,
                        help="window stride in samples (default: the dataset's)")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--shadows", type=int, default=lira.N_SHADOWS, help="number of shadow models for LiRA")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--data-dir", default=None, help="default: data/<dataset>")
    args = parser.parse_args()
    model_names = models.resolve_names(args.models)
    attack_names = attacks.resolve_names(args.attacks)

    device = train.get_device(args.device)
    recording.print_environment(device)
    dataset = datasets.load_dataset(args.dataset, data_dir=args.data_dir, stride=args.stride)
    path = recording.results_path(model_names, attack_names, dataset, args.epochs)
    info = recording.run_info("participant_sweep", dataset, device, args.epochs)

    participants = dataset.participants
    counts = args.counts or getattr(dataset, "default_counts", None) or list(range(2, len(participants)))
    counts = [n for n in counts if n <= len(participants)]
    rng = np.random.default_rng(args.seed)
    plan = []
    for n in counts:
        for combo_id, combo in enumerate(choose_combinations(participants, n, args.combos, rng)):
            plan.append((n, combo_id, list(combo)))
    total = len(plan) * len(model_names)
    print(f"{dataset.label}: {len(plan)} participant combinations x {len(model_names)} models = {total} runs")
    print(f"attacks: {', '.join(attack_names)}")
    print(f"saving to {path}\n")

    rows = []
    done = 0
    for n, combo_id, combo in plan:
        seed = args.seed + 1000 * n + combo_id
        for model_name in model_names:
            done += 1
            # same generator state for every model of this group -> same split and attack windows
            result = pipeline.run_one(model_name, combo, dataset, attack_names, np.random.default_rng(seed),
                                      seed, device, args.epochs,
                                      attack_options={"lira": {"n_shadows": args.shadows}})
            if result is None:
                print(f"[{done}/{total}] n={n} combo={combo_id} {model_name}: skipped (too few windows)")
                continue

            rows.append({**info, "combo_id": combo_id, **result})
            recording.save(rows, path)
            aucs = " ".join(f"{name}={result[name + '_auc']:.3f}" for name in attack_names)
            print(f"[{done}/{total}] n={n} combo={combo_id} {model_name:<15} "
                  f"test_acc={result['test_acc']:.3f} AUC: {aucs} | {result['epochs_run']} epochs x "
                  f"{result['seconds_per_epoch']:.2f} s, total {result['seconds']:.0f} s")

    if not rows:
        print("\nNo successful runs.")
        return
    print(f"\nSaved {len(rows)} runs to {path}")
    print(f"Summarize with: uv run python summarize.py {path}")


if __name__ == "__main__":
    main()
