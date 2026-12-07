"""WBCIC-SHU motor imagery dataset (Yang et al. 2025, Scientific Data; MOABB `Yang2025`).

51 people, each recorded on 3 different days; each day 5 blocks of 40 trials of imagined
left or right hand movement (200 trials per day, 600 per person). 59 EEG channels at
1000 Hz; the motor-imagery period is 1.5-5.5 s after the cue. The 11 people of the
3-class part (with feet) are not used.

Channels, filtering, window and split: see datasets/motor_imagery.py.
Source: doi.org/10.25452/figshare.plus.22671172 (open, CC-BY 4.0; one 65.6 GB zip).
"""

from datasets.motor_imagery import MotorImagery

NAME = "wbcic"


class WBCIC(MotorImagery):
    name = NAME
    default_counts = [2, 5, 10, 25, 51]
