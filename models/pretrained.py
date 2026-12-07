"""Shared code for the pretrained EEG foundation models (CBraMod, LaBraM).

Both are fine-tuned: the pretrained weights (from the Hugging Face Hub, through
braindecode) are loaded, a new one-logit head is put on top, and ALL layers are trained.
LiRA's shadow models start from the same pretrained weights, as an attacker's would.

What they need from the data:
- 200 Hz, and a window that is a whole number of seconds (they cut it into 1-s patches);
- input in the units they were pretrained on, 100 microvolts. The pipeline asks the
  dataset for windows in microvolts (INPUT_UNITS) and ScaledInput divides by 100.

The weights are downloaded once (to ~/.cache/huggingface) and kept in memory, so building
the 64 shadow models of a LiRA run does not read them 64 times.
"""

import copy

import torch.nn as nn

SAMPLING_RATE = 200          # Hz, as in pretraining
PATCH_SECONDS = 1
INPUT_UNITS = "microvolts"   # what the model's forward() takes (see datasets/segments.py)
UV_PER_UNIT = 100.0          # the models were pretrained on EEG in units of 100 microvolts

# fine-tuning settings, used instead of config.py's (Adam, lr 1e-3, batch 128) for these models
TRAINING = {"optimizer": "adamw", "learning_rate": 1e-4, "weight_decay": 0.05, "batch_size": 64}


class ScaledInput(nn.Module):
    """Takes microvolts, gives the wrapped model 100-microvolt units (and channel names, for LaBraM)."""

    def __init__(self, model, channel_names=None):
        super().__init__()
        self.model = model
        self.channel_names = list(channel_names) if channel_names is not None else None

    def forward(self, x):
        x = x / UV_PER_UNIT
        if self.channel_names is None:
            return self.model(x)
        return self.model(x, ch_names=self.channel_names)


def check_input(name, n_times, sampling_rate):
    if sampling_rate != SAMPLING_RATE:
        raise ValueError(f"{name} needs data at {SAMPLING_RATE} Hz (as in pretraining), not "
                         f"{sampling_rate:g} Hz. Use a dataset prepared at 200 Hz "
                         f"(wbcic, openbmi, dementia).")
    if n_times % (PATCH_SECONDS * SAMPLING_RATE):
        raise ValueError(f"{name} needs a window of whole seconds, not {n_times} samples")


def channel_info(channel_names):
    return [{"ch_name": name} for name in channel_names] if channel_names else None


def fresh_copy(pretrained, head):
    """A copy of the cached pretrained model with a newly initialized head.

    `head` picks the head out of the copy. Its initialization uses torch's global random
    state, which the pipeline seeds before building each model.
    """
    model = copy.deepcopy(pretrained)
    for module in head(model).modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    return model
