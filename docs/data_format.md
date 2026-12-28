# Data format

## Input

### Participant table

A CSV file with one row per participant.

| Column | Meaning |
| --- | --- |
| `participant` | ID made of `P` and a number, for example `P901` |
| `split` | `train`, `validation` or `test` |
| `log_file` | Name of the participant's log in the log folder |

### Logs

One CSV file per participant with 20 rows per second. Other columns are ignored.

| Column | Meaning |
| --- | --- |
| `Participant` | ID from the participant table |
| `Scenario_Name` | `A`, `B`, `C` or `D`. Each log needs all four; rows with other names are ignored. `SCENARIOS` in `constants.py` sets these names |
| `Timestep` | Frame number within the scenario: 1, 2, 3 and so on without gaps |
| `Sim_End` | True once the simulation has ended. If it never becomes true, the whole recording is used. After the end, there must be no warning and no TTC below 1000 |
| `Tailgate_Onset` | Frame in which the simulated failure starts the tailgating; the same value in the whole scenario. A low TTC opens a window only from this frame on. Enter 0 if there is no such failure |
| `TTC` | Time to collision in seconds; 1000 if there is none. Values of 0 or less also count as none |
| `Brake_Contr` | Brake pedal input of the driver, 0 to 1 |
| `Throttle_Contr` | Throttle input, 0 to 1 |
| `Steer_Contr` | Steering input, −1 to 1 |
| `Veh_Speed` | Speed in km/h (unit as in Correa Jullian, 2025), not negative |
| `Roll_Deg`, `Pitch_Deg`, `Yaw_Deg` | Orientation in degrees; yaw from −180 to 180 |
| `Warning` | True while a takeover request is given |
| `Driver_TO` | True while the driver controls the vehicle |
| `Collision` | True during a collision |
| `Lane_Inv` | Text of a lane event, for example `Crossed line`. Leave the cell empty if there is none. Do not write `0` or `False` instead: such a text opens a window, and a `0` next to empty cells is read as `0.0`, which counts as a lane event |

The number columns must not have empty cells or text. Only in `Tailgate_Onset` are empty
cells ignored. The true/false columns contain `True` and `False`, or `1` and `0`. An empty
cell is an error, except in `Sim_End`, where it counts as false.

### Reviewed windows (optional)

A CSV file for `prepare_windows.py --reviewed` with the columns `window_id` and
`included`. Take the IDs from the `windows.csv` of a first run and enter true or false in
every row. The table decides whether the listed windows are used. Labels do not change, so
a window with the label `uncertain` cannot be included.

### How much data is needed

- Each recording needs at least one trigger, that is, one possible event.
- Each participant needs at least one window that lies completely inside a recording. If you
  use a split for training or scoring, each of its participants needs an included window.
- Training uses five groups of participants, and each of the five classes must occur in every
  group. This needs at least five training participants with each class; more are better.
- Each split that you want to score needs at least two participants and included windows of
  all five classes.

After a change to the logs, start again with a new output folder, because the scripts do
not always notice old files.

## Output

### `windows.csv`

Written by `prepare_windows.py`, with one row per window. The rows are not in time order.
Do not sort them, because the array files have the same order.

| Column | Meaning |
| --- | --- |
| `window_id` | Participant, scenario and number, for example `P901_A_E001`. `E` stands for an event, `N` for sampled normal driving. A number is missing if the window reaches beyond the recording |
| `participant`, `split`, `scenario` | As in the input |
| `source` | `event` or `sampled` |
| `start_frame`, `end_frame` | First and last frame of the window |
| `anchor_frame` | First trigger of the event; the window starts 100 frames before it. For sampled windows, the middle |
| `triggers` | Kinds of triggers in the event, joined by `\|`: `collision`, `hard_brake`, `lane_event`, `low_ttc`, `takeover`, `warning`. An event can last longer than its window, so some may come after `end_frame`. Empty for sampled windows |
| `has_low_ttc`, `has_hard_brake` | Whether this occurs anywhere in the window |
| `has_lane_event`, `has_collision` | Whether a lane event or a collision starts in the window |
| `has_manual_control` | Whether the driver controls the vehicle in at least one frame |
| `label` | One of the five classes or `uncertain` |
| `onset_frame` | Frame in which the labelled event starts. Empty for normal driving and `uncertain` windows |
| `included` | Whether the window is used for training and evaluation |
| `withheld_because` | Why the [label rules](method_details.md#labels) withhold the window |

### Array files

Each file contains `values`, with one entry per window in the order of `windows.csv`, and
`window_id`.

| File | Shape of `values` | Order |
| --- | --- | --- |
| `signals.npz` | windows × 6 × 160 | Steering, throttle, speed, roll, pitch, yaw. The angles are relative to the first frame |
| `engineered.npz` | windows × 54 | The nine statistics of `describe_signal` in `features/engineered.py` for the first signal, then for the second, and so on |
| `mantis.npz` | windows × 3,072 | 512 values for each signal, in the same order |

### Models

`train.py` writes `models/engineered.json`, `models/mantis.json` and
`models/cross_validation.csv`. The table lists the eight settings for each feature set,
best first, with the mean and the standard deviation (`_sd`) of each metric over the
five folds.

### Result tables

`evaluate.py` writes these tables to `evaluation/validation` or `evaluation/test`. The
column `features` is `engineered` or `mantis`, and in `scores.csv` also `difference`. A
difference is always MantisV2 minus engineered.

| File | Content |
| --- | --- |
| `scores.csv` | Four metrics with 95% intervals |
| `class_scores.csv` | Windows, precision, recall and F1 of each class |
| `confusion_matrix.csv` | Number of windows; one row per label, one column per prediction |
| `class_contributions.csv` | Part of the difference that comes from each class |
| `merged_class_scores.csv` | Scores with close-following and abrupt braking as one class |
| `collision_errors.csv` | Collisions found, missed, falsely predicted and missed by both |
| `leave_one_participant_out.csv` | Difference in macro-F1, balanced accuracy and accuracy when one participant is left out |
| `predictions.csv` | Label and predictions for each window |

With only one feature set, four tables are not written: `class_contributions.csv`,
`merged_class_scores.csv`, `collision_errors.csv` and `leave_one_participant_out.csv`.
