"""Person-level membership inference: did the model train on ANY data of this person?

Setup (run_person_mia.py): a fixed pool of people and many models of one type, each
trained on a different half of the pool. For one of them, the target, members are the
people of its half and non-members the people of the other half. The attacker queries
the target with some windows of each person and gets one score per person; a HIGHER
score means "more likely a member".

Which windows of a person the attacker queries (`part`):
- 0, the person's train blocks: for members exactly the windows the target trained on,
  for non-members the same blocks of their recordings, which no model used.
- 2, the person's test blocks, which no model ever trains on: an attacker who has some
  other EEG of the person. This asks whether the model learned the person, not the
  windows.

Attacks:
- loss: minus the person's mean loss over the queried windows (the LOSS attack, averaged
  over the person's windows).
- lira: offline LiRA (Carlini et al. 2022) on the person's mean statistic. The statistic
  of a window is the logit of the true class (as in attacks/lira.py); a person's statistic
  is its mean over the queried windows. The other models of the pool that did not train
  on the person are the OUT models: fit a Gaussian to their values of the person's
  statistic, and the score is how many standard deviations the target's value lies
  above its mean. No extra training: the models of the pool are each other's shadow
  models. People with fewer than 2 OUT models get no score (NaN).

People without any window in the queried part get no score (NaN) and are left out.
"""

import numpy as np

from attacks.lira import window_statistic


def person_mean(values, person, part, n_people, query_part):
    """Mean of `values` [..., windows] over each person's windows of `query_part`: [..., n_people].

    NaN for people without such windows.
    """
    chosen = part == query_part
    onehot = np.zeros((int(chosen.sum()), n_people))
    onehot[np.arange(onehot.shape[0]), person[chosen]] = 1.0
    counts = onehot.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (values[..., chosen] @ onehot) / counts


def loss_scores(target_logits, y, person, part, n_people, query_part):
    """Minus each person's mean BCE loss on the queried windows."""
    losses = window_statistic(target_logits, y, "loss")
    return -person_mean(losses, person, part, n_people, query_part)


def lira_scores(all_logits, y, person, part, is_in, target, query_part):
    """Offline LiRA per person for model `target`, with the other models as shadow models.

    all_logits: [models, windows], every model's logit on every window of the pool.
    is_in: [models, people] bool, True where the model trained on the person.
    """
    n_models, n_people = is_in.shape
    stat = person_mean(window_statistic(all_logits, y, "logit"), person, part, n_people, query_part)
    is_out = ~is_in & (np.arange(n_models) != target)[:, None]
    out_values = np.where(is_out, stat, np.nan)
    n_out = np.sum(np.isfinite(out_values), axis=0)
    scores = np.full(n_people, np.nan)
    usable = n_out >= 2
    mean = np.nanmean(out_values[:, usable], axis=0)
    std = np.nanstd(out_values[:, usable], axis=0) + 1e-6
    scores[usable] = (stat[target, usable] - mean) / std
    return scores


ATTACKS = {"loss": loss_scores, "lira": lira_scores}


def score(attack, all_logits, y, person, part, is_in, target, query_part):
    """Person scores of `attack` ("loss" or "lira") against model `target`."""
    if attack == "loss":
        return loss_scores(all_logits[target], y, person, part, is_in.shape[1], query_part)
    if attack == "lira":
        return lira_scores(all_logits, y, person, part, is_in, target, query_part)
    raise ValueError(f"Unknown person-level attack {attack!r}. Available: {', '.join(ATTACKS)}")
