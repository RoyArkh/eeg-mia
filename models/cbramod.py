"""CBraMod (Wang et al., ICLR 2025), pretrained, from braindecode; fine-tuned with a new head.

A criss-cross transformer (separate attention across channels and across 1-s patches),
pretrained on the TUH EEG corpus by masked patch reconstruction. Weights:
huggingface.co/braindecode/cbramod-pretrained (BSD-3). The head is braindecode's: all
patch tokens flattened into one linear layer. Dropout 0.1 (CBraMod's default).
Because it was pretrained on TUH, do not use it on TUAB/TUEP data: their recordings are in
the pretraining set. See models/pretrained.py for input units and training settings.
"""

import functools

from braindecode.models import CBraMod

from models import pretrained as fm

REPO = "braindecode/cbramod-pretrained"
DROPOUT = 0.1
INPUT_UNITS = fm.INPUT_UNITS
SAMPLING_RATE = fm.SAMPLING_RATE
TRAINING = {**fm.TRAINING, "dropout": DROPOUT}


def build(n_channels, n_times, sampling_rate, dropout, channel_names=None, pretrained=True):
    """`dropout` (config.py's, for the CNNs) is not used; CBraMod keeps its own."""
    fm.check_input("CBraMod", n_times, sampling_rate)
    names = tuple(channel_names) if channel_names else None
    if pretrained:
        model = fm.fresh_copy(load_pretrained(n_channels, n_times, names), lambda m: m.final_layer)
    else:
        model = CBraMod(n_outputs=1, n_chans=n_channels, n_times=n_times, sfreq=sampling_rate,
                        chs_info=fm.channel_info(names), drop_prob=DROPOUT)
    return fm.ScaledInput(model)


@functools.lru_cache(maxsize=4)
def load_pretrained(n_channels, n_times, channel_names):
    return CBraMod.from_pretrained(REPO, n_outputs=1, n_chans=n_channels, n_times=n_times,
                                   sfreq=fm.SAMPLING_RATE, chs_info=fm.channel_info(channel_names),
                                   drop_prob=DROPOUT)
