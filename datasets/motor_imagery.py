"""Settings shared by the two motor-imagery datasets from MOABB (WBCIC-SHU and OpenBMI).

Task: imagined left (label 0) vs right (label 1) hand movement, as for EEGMMIDB.

prepare_data.py keeps the 16 channels over the motor cortex that both datasets have
(CHANNELS), band-passes 1-40 Hz (as EEGMMIDB) and resamples to 200 Hz, the rate the
pretrained models (CBraMod, LaBraM) expect. Each day's recording is one .npz file.
16 rather than all 19 shared motor channels, because Conv1DModel needs a channel count
that divides 32; the 3 left out are the midline Cz (CPz and FCz are each missing in one
dataset) and FC5/FC6.

A window is the 4 s motor-imagery period of one trial (800 samples), so there is exactly
one window per trial and no overlap at any stride.

Split: each day is cut into 1-minute blocks that go to train, val and test (70/15/15) in
a random order fixed per day, so every split holds trials from every day and from all
through each day. Members and non-members are trials of the same people. (With MoBI's
split, the test trials would be the end of the last day, and the attack could pick up
drift over the days instead of memorization.) The day of each recording is stored in its
.npz file (`day`), for experiments that leave out whole days.
"""

from datasets.segments import PreparedDataset

SAMPLING_RATE = 200
WINDOW_SECONDS = 4
FILTER = (1.0, 40.0)
CHANNELS = ["FC3", "FC1", "FC2", "FC4",
            "C5", "C3", "C1", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CP2", "CP4", "CP6"]
LEFT, RIGHT = 0, 1           # stored labels; between trials -1
EVENT_NAMES = {"left_hand": LEFT, "right_hand": RIGHT}


class MotorImagery(PreparedDataset):
    window = WINDOW_SECONDS * SAMPLING_RATE      # 800 samples
    default_stride = WINDOW_SECONDS * SAMPLING_RATE
    label_map = {LEFT: 0, RIGHT: 1}
    split_mode = "blocks"
    time_split_unit = "recording"                 # each day split on its own
    block = 60 * SAMPLING_RATE                   # 1 minute (about 6 trials). With 2-minute
                                                 # blocks an OpenBMI day has only ~10 blocks with
                                                 # trials, and rounding made the split 61/19/19.
