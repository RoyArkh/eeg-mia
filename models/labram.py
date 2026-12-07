"""LaBraM-Base (Jiang et al., ICLR 2024), pretrained, from braindecode; fine-tuned with a new head.

A transformer over 1-s patches of every channel, with learned embeddings for each
electrode (by name) and each time patch, pretrained on ~2,500 hours of EEG from about 16
public datasets by predicting masked "neural tokens". Weights:
huggingface.co/braindecode/labram-pretrained (BSD-3). The head is one linear layer on the
mean of the patch tokens. Dropout: drop-path 0.1, as in LaBraM's fine-tuning scripts.

The checkpoint holds time embeddings for up to 15 patches (15 s); a shorter window uses
the first ones, as in the original code. braindecode's from_pretrained() cannot do that
itself, so the weights are loaded into a 15-s model and copied over.
Its pretraining included TUEP (TUAB was left out). See models/pretrained.py for input
units and training settings.
"""

import functools

from braindecode.models import Labram

from models import pretrained as fm

REPO = "braindecode/labram-pretrained"
DROPOUT = 0.1                 # drop-path rate
MAX_PATCHES = 15              # time patches in the pretrained checkpoint
INPUT_UNITS = fm.INPUT_UNITS
SAMPLING_RATE = fm.SAMPLING_RATE
TRAINING = {**fm.TRAINING, "dropout": DROPOUT}


def build(n_channels, n_times, sampling_rate, dropout, channel_names=None, pretrained=True):
    """`dropout` (config.py's, for the CNNs) is not used; see DROPOUT."""
    fm.check_input("LaBraM", n_times, sampling_rate)
    if not channel_names:
        raise ValueError("LaBraM needs the channel names (it has an embedding per electrode)")
    names = tuple(name.upper() for name in channel_names)
    if n_times // fm.SAMPLING_RATE > MAX_PATCHES:
        raise ValueError(f"LaBraM's checkpoint covers at most {MAX_PATCHES} s windows")
    if pretrained:
        model = fm.fresh_copy(load_pretrained(n_channels, n_times, names), lambda m: m.final_layer)
    else:
        model = new_model(n_channels, n_times, names)
    return fm.ScaledInput(model, channel_names=names)


def new_model(n_channels, n_times, names):
    return Labram(n_outputs=1, n_chans=n_channels, n_times=n_times, sfreq=fm.SAMPLING_RATE,
                  chs_info=fm.channel_info(names), drop_path_prob=DROPOUT)


@functools.lru_cache(maxsize=4)
def load_pretrained(n_channels, n_times, channel_names):
    full = Labram.from_pretrained(REPO, n_outputs=1, n_chans=n_channels,
                                  n_times=MAX_PATCHES * fm.SAMPLING_RATE, sfreq=fm.SAMPLING_RATE,
                                  chs_info=fm.channel_info(channel_names), drop_path_prob=DROPOUT)
    model = new_model(n_channels, n_times, channel_names)
    state = full.state_dict()
    n_time_embeddings = model.temporal_embedding.shape[1]
    state["temporal_embedding"] = state["temporal_embedding"][:, :n_time_embeddings]
    model.load_state_dict(state)
    return model
