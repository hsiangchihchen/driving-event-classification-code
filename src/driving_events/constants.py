"""Fixed settings of the study.

Durations are given in frames, and the simulator logs have 20 frames per second.
Settings that belong to a single step are at the top of its module.
"""

# Only the slope feature uses this value. The durations below do not change with it.
SAMPLING_RATE_HZ = 20

SCENARIOS = ("A", "B", "C", "D")
SPLITS = ("train", "validation", "test")

# A window has 160 frames (8 s): 100 before its anchor frame, then 60 from it on.
WINDOW_FRAMES = 160
FRAMES_BEFORE_ANCHOR = 100

# Triggers that are at most 40 frames (2 s) apart belong to one event. The label rules
# use the same limit twice: for the distance between an onset and the anchor frame, and
# between the labelled onset and the onsets of other classes.
MERGE_GAP_FRAMES = 40

# Time to collision (TTC) in seconds. The simulator logs 1000 if there is none; values
# of 0 or less also count as none. A TTC below 3 s is low and can define
# close-following. A window with a TTC of up to 5 s is never labelled as normal driving.
LOW_TTC_SECONDS = 3.0
UNEVENTFUL_TTC_SECONDS = 5.0

# Brake input on its scale from 0 to 1. Correa Jullian (2025) used the same threshold.
HARD_BRAKE = 0.8

# Class -> name in figures. This order is used by the models and all result tables.
CLASS_NAMES = {
    "close_following": "Close-following",
    "abrupt_braking": "Abrupt braking",
    "lane_departure": "Lane departure",
    "collision": "Collision",
    "normal_driving": "Normal driving",
}
CLASSES = tuple(CLASS_NAMES)

# The six input signals. The signals that define the labels are not among them.
CHANNELS = (
    "steering",
    "throttle",
    "speed",
    "relative_roll",
    "relative_pitch",
    "relative_yaw",
)

# The two descriptions of a window that are compared -> name in figures.
FEATURE_SETS = {"engineered": "Engineered features", "mantis": "Frozen MantisV2"}
