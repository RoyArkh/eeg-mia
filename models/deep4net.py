"""DeepConvNet (Schirrmeister et al. 2017), braindecode's Deep4Net, trained from scratch.

The deep companion of ShallowConvNet: four conv-pool blocks (25, 50, 100, 200 filters).
braindecode's default settings, one logit, and config.py's dropout (0.2, as for the other
CNNs; braindecode's default is 0.5). Needs windows of about 2 s or more: each block
divides the time axis by 3.
"""

from braindecode.models import Deep4Net


def build(n_channels, n_times, sampling_rate, dropout):
    return Deep4Net(n_chans=n_channels, n_outputs=1, n_times=n_times, drop_prob=dropout)
