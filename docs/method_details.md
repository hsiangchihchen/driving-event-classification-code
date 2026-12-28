# Details of the method

The paper describes the method. This page lists details that the paper leaves out or
mentions only briefly, and the parts of the paper that this code does not cover. Other fixed
settings, such as the random seeds, are in the code.

## Sampling of normal driving

- One possible start per second is tried in each recording.
- The window near 25% of the recording is chosen first, then the one near 75%. If two
  windows are equally near, the one farther from an event is taken, then the one with less
  braking, then the earlier one.
- If no second window fits beside the first one, the first one is not used either.
- Gentle braking (below 0.3) does not prevent sampling. The label rules are stricter: they
  withhold a sampled window with any brake input.

## Labels

- A low TTC opens a window only after the tailgating has begun. Within a window it counts
  at any time.
- A window without a collision is withheld if an event of another class starts more than
  2 s before or after the labelled one. A second event of the same class does not matter.
- A window without a collision gets the label `uncertain` and is withheld if the event that
  would decide the label starts in the same frame as an event of another class.
- The same happens if no class fits: no low TTC, hard braking or lane event starts within
  2 s of the anchor, and the window does not meet the conditions for normal driving.
- A sampled window is withheld if its label is not normal driving. Its anchor is its middle.
- A window in which more than one collision starts is withheld. If an earlier collision is
  still going on in the first frame and no other one starts in the window, the window gets
  the label `uncertain` and is withheld.
- A window is also withheld if its first frame has a low TTC, or hard braking that began
  before it.
- The study labelled the windows from signals stored in single precision, but it looked for
  triggers in the logged values. This code does the same. It matters only for values next to
  a threshold: a brake input of exactly 0.8 becomes slightly larger in single precision, so
  it opens no window but counts as hard braking for the label.
- If low TTC or hard braking occurs in a window only in the logged values, or only in
  single precision, the window is withheld.
- Every new lane text opens a window. For the label and for the sampling of normal driving,
  upper and lower case make no difference, and the texts `nan`, `none`, `false`, `0` and
  `no` mean that there is no lane event.

## Reviewed windows

The paper describes AI-assisted checks of the labels. One of them, the label calibration,
decided for some training windows whether they are used. `prepare_windows.py --reviewed`
applies such decisions. They never change a label.

The table with the decisions of the study is not published, because it lists windows of
single participants.

## MantisV2

- The signals are stretched to 512 values with the PyTorch function `interpolate`, with
  `mode="linear"` and `align_corners=False`.
- The test windows are embedded in a run of their own, and PyTorch uses four threads. Both
  can change some embeddings slightly, so the code does the same as the study.

## Training

- The folds and every fit have fixed random seeds. The two final classifiers use different
  seeds.
- Training stops if a training participant has no included window, or if one of the five
  classes is missing in any part of a fold.
- XGBoost draws random rows for each tree, so the trained models also depend on the order
  of the windows. `study_order` in `preprocessing/windows.py` gives the order of the study.

## Evaluation

- An interval goes from the 2.5th to the 97.5th percentile of the bootstrap samples.
- Scoring stops if a class or a participant has no included window in the split.
- Macro-F1 is always the mean of all five classes. If a class does not occur in a bootstrap
  sample, its F1 counts as 0, and balanced accuracy leaves the class out.
- If a class no longer occurs when one participant is left out,
  `leave_one_participant_out.csv` gives only the difference in accuracy.

## Parts of the paper that are not covered

There is no code here for:

- the AI-assisted checks themselves,
- how often the low TTC or hard braking behind a label lasts only one frame,
- the check in which a low TTC or hard braking counts only if it lasts at least two frames,
- the order of takeover and braking within a window, and whether the TTC was logged without
  a gap around the start of the braking,
- the number of drives with a collision,
- the extra training in which some windows are left out,
- the contribution of each class after close-following and braking are merged.

Some other counts in the paper are not printed by a script, but you can count them in
`windows.csv` and `predictions.csv`. Examples are the windows with both a low TTC and hard
braking, the windows with manual driving, and the participants with a collision.
