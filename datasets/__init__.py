"""Datasets. Each file in this folder holds one dataset.

A dataset is a class. It is created with `(data_dir=None, stride=None, participants=None)`
(None means the dataset's default) and provides:

    name, n_channels, n_times, sampling_rate, participants
    splits(participant_ids, rng)  -> {"train": (X, y), "val": (X, y), "test": (X, y)}
                                     X: float32 [windows, channels, time], y: float32 [windows] (0/1)
    channels (prepared datasets)  -> channel names
    splits(..., units="microvolts")  (prepared datasets only) windows in microvolts, for the
                                     pretrained models
    settings()                    -> dict of its settings, saved with every result
    label                         -> short text for the results file name, e.g. "mobi-stride275"
    default_counts (optional)     -> participant counts for run_participant_sweep.py

MoBI reads the preprocessed files from mia_bci. The other datasets read the .npz files
that prepare_data.py writes, through datasets/segments.py. WBCIC-SHU and OpenBMI share
their settings in datasets/motor_imagery.py.

To add a dataset, write datasets/<name>.py and add it to DATASETS below.
"""

from datasets.dementia import Dementia
from datasets.eegmmidb import EEGMMIDB
from datasets.mobi import MoBI
from datasets.openbmi import OpenBMI
from datasets.sleepedf import SleepEDF
from datasets.tuab import TUAB
from datasets.wbcic import WBCIC

DATASETS = {
    "mobi": MoBI,
    "sleepedf": SleepEDF,
    "eegmmidb": EEGMMIDB,
    "tuab": TUAB,
    "wbcic": WBCIC,
    "openbmi": OpenBMI,
    "dementia": Dementia,
}


def load_dataset(name, **options):
    """Load dataset `name`. Options left at None use the dataset's defaults."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Available: {', '.join(DATASETS)}")
    options = {key: value for key, value in options.items() if value is not None}
    return DATASETS[name](**options)
