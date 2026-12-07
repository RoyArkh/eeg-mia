"""Train a binary classifier and evaluate it window by window."""

import copy

import torch
import torch.nn.functional as F

import config
from models import forward_logits

DEFAULT_SETTINGS = {"optimizer": config.OPTIMIZER, "learning_rate": config.LEARNING_RATE,
                    "weight_decay": config.WEIGHT_DECAY, "batch_size": config.BATCH_SIZE}


def get_device(name="auto"):
    """'auto' uses CUDA if available, otherwise CPU. Pass 'mps' for the Apple GPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def synchronize(device):
    """Wait until the GPU has finished its queued work, so that timings are right."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def predict_logits(model, X, batch_size=config.BATCH_SIZE):
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits.append(forward_logits(model, X[i:i + batch_size]))
    return torch.cat(logits)


def evaluate(model, X, y, batch_size=config.BATCH_SIZE):
    """Per-window logits and losses (numpy arrays) and accuracy."""
    logits = predict_logits(model, X, batch_size)
    losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    predictions = (logits >= 0).float()
    accuracy = (predictions == y).float().mean().item()
    return logits.cpu().numpy(), losses.cpu().numpy(), accuracy


def make_optimizer(model, settings):
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if settings["optimizer"] not in optimizers:
        raise ValueError(f"optimizer must be one of {list(optimizers)}, not {settings['optimizer']!r}")
    return optimizers[settings["optimizer"]](model.parameters(), lr=settings["learning_rate"],
                                             weight_decay=settings["weight_decay"])


def train_model(model, train_data, val_data, epochs, seed, settings=None):
    """Binary cross-entropy with early stopping on validation loss.

    `settings`: optimizer ("adam"/"adamw"), learning_rate, weight_decay, batch_size; the
    defaults are config.py's (Adam, 1e-3, 0, 128). Restores the weights with the lowest
    validation loss. Returns the number of epochs run.
    """
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    batch_size = settings["batch_size"]
    X_train, y_train = train_data
    X_val, y_val = val_data
    optimizer = make_optimizer(model, settings)
    shuffle_generator = torch.Generator().manual_seed(seed)

    best_val_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_train), generator=shuffle_generator).to(X_train.device)
        for i in range(0, len(X_train), batch_size):
            batch = order[i:i + batch_size]
            optimizer.zero_grad()
            logits = forward_logits(model, X_train[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y_train[batch])
            loss.backward()
            optimizer.step()

        _, val_losses, _ = evaluate(model, X_val, y_val, batch_size)
        val_loss = val_losses.mean()
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.PATIENCE:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return epoch
