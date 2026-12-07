"""OpenBMI motor imagery dataset (Lee et al. 2019, GigaScience; MOABB `Lee2019_MI`).

54 people, each recorded on 2 different days; each day 100 trials of imagined left or
right hand movement in the offline (training) phase. 62 EEG channels at 1000 Hz; the
motor-imagery period is 0-4 s after the cue. The online (feedback) phase of each day is
not used: MOABB notes that its trials have no class labels.

Channels, filtering, window and split: see datasets/motor_imagery.py.
Source: gigadb.org/dataset/100542 (open).
"""

from datasets.motor_imagery import MotorImagery

NAME = "openbmi"


class OpenBMI(MotorImagery):
    name = NAME
    default_counts = [2, 5, 10, 25, 54]
