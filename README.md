# Driving event classification

Code for the paper *Engineered Features versus a Frozen Time-Series Foundation Model
for Classifying Safety-Relevant Events in Driving Simulator Data* (not yet published).

In the simulator study behind the paper, an automated vehicle drove each participant
through four scenarios. In each scenario, a simulated failure made the vehicle follow the
car ahead too closely (tailgating). The participants could take over and drive
themselves. In two of the scenarios, a warning asked them to do so.

This code takes eight-second windows from the simulator logs, some around possible events
and some from normal driving. It labels each window as close-following, abrupt braking,
lane departure, collision or normal driving. It then compares two ways to recognise these
classes:

- **Engineered features:** nine simple statistics of each signal, 54 in total.
- **Frozen MantisV2:** 3,072 values from a pretrained time-series model
  ([Feofanov et al., 2026](https://arxiv.org/abs/2602.17868)) that was not trained
  further.

Each one has its own XGBoost classifier. Both classifiers see the same six signals:
steering, throttle, speed, roll, pitch and yaw. They do not see the signals that define
the labels, such as the brake input and the time to collision (TTC). The TTC is the time
until the vehicle would reach the car ahead if both kept their speed.

The recordings come from an earlier study at the University of California, Los Angeles
([Correa Jullian, 2025](https://escholarship.org/uc/item/6zt6r8r0)). The participants are
split into three groups: training, development validation and held-out test. The
development-validation participants were used to check the classifiers during development,
not to train them or to choose their settings.

**This repository contains only code.** The recordings are not public, because they are
restricted data from human participants. The results are in the paper, not here. To try the
code, you can [create artificial logs](#try-it-with-artificial-logs).

## Installation

You need Python 3.11, 3.12 or 3.13. The listed packages do not support other versions. The
paper used Python 3.11 and the package versions in `requirements.txt`. With another version,
change `python3.11` in the first command. The commands are written for macOS and Linux. Run
all of them in the top folder of this repository.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On a Mac, XGBoost also needs the OpenMP library. If it is missing, install it with
`brew install libomp`.

The original scripts ran on the CPU of a Mac with an Apple processor. Other systems may
give slightly different numbers.

## Try it with artificial logs

```bash
python scripts/make_example_logs.py --output example
python scripts/prepare_windows.py --participants example/participants.csv \
    --logs example/logs --output example/outputs
python scripts/extract_features.py --data example/outputs
python scripts/train.py --data example/outputs
python scripts/evaluate.py --data example/outputs --split test
python scripts/plot_confusion_matrices.py \
    --table example/outputs/evaluation/test/confusion_matrix.csv \
    --output example/outputs/confusion_matrices.png
```

All results are in `example/outputs`: the trained models in `models`, the scores in
`evaluation/test` and the figure in `confusion_matrices.png`. The artificial signals are
simple shapes with noise, so these scores say nothing about the study.

Training takes one to three minutes on a laptop and needs no GPU. The first run downloads
MantisV2 from Hugging Face. To leave it out, use a new output folder and add
`--features engineered` to `extract_features.py`. The later scripts use every feature file
that they find in the folder. The figure and the comparisons need both classifiers.

Run the tests with:

```bash
python -m unittest discover -s tests
```

## How the code works

Each log contains four recordings, one per scenario. The table lists the steps in the
order in which the data pass through them. All modules are in `src/driving_events`.

| Step | What happens | Module |
| --- | --- | --- |
| 1 | Read a log, cut each recording at the end of the simulation and check it | `logs.py` |
| 2 | Find the triggers: low TTC, hard braking, lane events, collisions, warnings and takeovers | `preprocessing/triggers.py` |
| 3 | Join triggers at most 2 s apart into one event and place a window from 5 s before to 3 s after its first trigger, the anchor | `preprocessing/event_windows.py` |
| 4 | Sample two windows of normal driving from each recording, or none if two do not fit | `preprocessing/normal_windows.py` |
| 5 | Label the windows with fixed rules and withhold unclear ones | `preprocessing/label_rules.py` |
| 6 | Take the six input signals of each window | `features/channels.py` |
| 7 | Compute both sets of features | `features/engineered.py`, `features/mantis.py` |
| 8 | Choose the XGBoost settings by cross-validation and train | `models/classifier.py` |
| 9 | Compute the scores and their intervals, and look at the errors | `evaluation/` |

`prepare_windows.py` runs steps 1 to 6 through `preprocessing/windows.py`.
`extract_features.py` runs step 7, `train.py` step 8 and `evaluate.py` step 9. Two modules
are not steps of their own: `dataset.py` saves and loads the files between the scripts and
leaves out the withheld windows, and `example_data.py` creates the artificial logs.

Each event class has its own signal. A low TTC (below 3 s) stands for close-following,
hard braking (a brake input above 0.8) for abrupt braking, a lane event reported by the
simulator for lane departure, and the collision flag for collision. Tailgating alone is
not close-following: after the failure, the automated vehicle tried to keep a TTC margin
of 3.5 s. A window is normal driving if none of these signals occurs, the driver does not
brake at all and every TTC is above 5 s. This can also be a window around a warning or a
takeover.

A window gets only one label, even if several of these signals occur in it. If a collision
starts in the window, the label is collision. In a window without a collision, the first
low TTC, hard braking or lane event that starts within 2 s of the anchor decides the
label. Unclear windows are withheld: they are not used for training or scoring. The
[details](docs/method_details.md#labels) describe when a window is unclear.

Shared settings are in `constants.py`. Settings of a single step, such as the limits for
sampling normal driving, are at the top of its module.

## Which script belongs to which result

The table names the script for each result in the paper and the file that the script writes.
The files with the results of the study are not in this repository.

| In the paper | Script | File |
| --- | --- | --- |
| Table 1, windows per class | `prepare_windows.py --reviewed` | none; the script prints the counts |
| Selected XGBoost settings | `train.py` | `cross_validation.csv` |
| Table 2, overall scores | `evaluate.py --split test` | `scores.csv` |
| Table 3, scores per class | `evaluate.py --split test` | `class_scores.csv` |
| Figure 1, confusion matrices | `evaluate.py --split test`, then `plot_confusion_matrices.py` | `confusion_matrix.csv` |
| Collision errors | `evaluate.py --split test` | `collision_errors.csv` |
| Contribution of each class | `evaluate.py --split test` | `class_contributions.csv` |
| Close-following and braking merged (post hoc) | `evaluate.py --split test` | `merged_class_scores.csv` |
| One participant left out at a time (post hoc) | `evaluate.py --split test` | `leave_one_participant_out.csv` |
| Development-validation scores | `evaluate.py --split validation` | the same files as for the test |

"Post hoc" marks the two checks that the paper calls post hoc. The contribution of each class
and the number of collisions that both classifiers missed were also calculated after the test
set had been scored. The option `--reviewed` needs a table of
[reviewed windows](docs/method_details.md#reviewed-windows).

## How this version relates to the paper

The numbers in the paper were computed with the original analysis scripts. This repository
is a cleaned-up version of them. On artificial logs, both versions gave the same windows,
labels, features, trained models, predictions and scores.
The cleaned-up version has not been run on the study data. The analysis cannot be repeated
with this repository alone, because the recordings are not public.

[docs/method_details.md](docs/method_details.md) lists details of the method that the
paper leaves out or mentions only briefly, and the parts of the paper that this code does
not cover.

## Use your own logs

The scripts expect one CSV file per participant and a table that assigns the
participants to training, validation and test. [docs/data_format.md](docs/data_format.md)
describes these files, how much data you need, and everything the scripts write. Then run
the commands [shown above](#try-it-with-artificial-logs) with your own paths, starting
with `prepare_windows.py`.

If you work with real participants, keep their logs and all outputs outside this folder.
Do not publish the logs, the participant table, a table of reviewed windows,
`windows.csv`, `predictions.csv`, `leave_one_participant_out.csv`, the `.npz` files or the
trained models. They describe single persons; even the trained models contain exact values
from single windows. The models of the study are not published for this reason.

## Limits

- The labels are provisional. Fixed rules assigned them, and no independent reference,
  such as video, has confirmed them. In particular, it is not verified that a logged lane
  event is a real crossing of the lane marking.
- Each window has only one label, even if several events occur in it.
- The numbers of windows do not show how often the events happen, because windows are
  sampled and withheld.
- The TTC threshold of 3 s was chosen for this study. It is not a validated safety limit.
- The 95% intervals do not include the variation from choosing the settings, training or
  labelling again.

## Author, licence and citation

Author: Hsiang Chih Chen, University of California, Los Angeles. Contact: kevinchen0203@g.ucla.edu

The code, tests and documentation are available under the [MIT License](LICENSE).
MantisV2 is separate work with its own licence; see its
[model page](https://huggingface.co/paris-noah/MantisV2).

The reference will be added when the paper is published.
