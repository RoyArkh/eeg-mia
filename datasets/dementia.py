"""Alzheimer's disease vs healthy controls, resting EEG (Miltiadous et al. 2023; OpenNeuro ds004504).

Eyes-closed resting EEG of 36 people with Alzheimer's disease (label 1) and 29 healthy
controls (label 0), about 13 minutes each. The 23 people with frontotemporal dementia are
left out. 19 channels (10-20 system), recorded at 500 Hz. prepare_data.py uses the
authors' preprocessed recordings (derivatives/: re-referenced to A1-A2, band-passed
0.5-45 Hz, cleaned with ASR and ICA) and resamples them to 200 Hz.

A window is 4 s (800 samples). Stride 800 = no overlap, 400 = 50% overlap.
The label belongs to the person, so the split is by PERSON, as for TUAB: members are
windows of training patients, non-members windows of held-out patients (70/15/15,
stratified by label). With 19 channels, Conv1DModel cannot be used (it needs a channel
count that divides 32).
Source: openneuro.org/datasets/ds004504 (open, CC0).
"""

from datasets.segments import PreparedDataset

NAME = "dementia"
SAMPLING_RATE = 200
HEALTHY, ALZHEIMER = 0, 1
GROUPS = {"C": HEALTHY, "A": ALZHEIMER}     # participants.tsv "Group"; "F" (FTD) is left out


class Dementia(PreparedDataset):
    name = NAME
    window = 4 * SAMPLING_RATE    # 800 samples
    default_stride = 4 * SAMPLING_RATE
    label_map = {HEALTHY: 0, ALZHEIMER: 1}
    split_mode = "subject"
    default_counts = [20, 30, 45, 65]
