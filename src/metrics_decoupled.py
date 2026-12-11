# -*- coding: utf-8 -*-
"""
Decoupled false-alarm and detection-delay metrics.

The original `find_alarm_window` (src/main.py) finds the FIRST alarm in the
whole series and then the caller infers "outcome" from whether that first
alarm happened before or after the fault onset. This conflates two
different questions:

  1. Did the model false-alarm on the pre-fault normal data?  (a FA-rate
     question, answered by scanning the normal/pre-fault segment alone)
  2. Once the fault is actually present, how fast does the model catch it?
     (a delay question, answered by scanning ONLY the post-onset segment)

If a model produces one spurious alarm somewhere in the normal segment,
the original logic reports the whole run as "FALSE ALARM" and discards the
detection delay entirely — even if the model reacts to the real fault
almost instantly once it starts. That throws away real information about
detection speed. This module computes the two independently.
"""

import numpy as np


def pre_onset_alarm_state(errors, end_idx, onset_row, threshold, persistence=3):
    """Whether the model is ALREADY in an active alarm run at the moment
    the fault starts (i.e. it has been continuously alarming for at least
    `persistence` consecutive pre-onset windows immediately before onset).

    This matters because if the model is already alarming right before
    onset, any "alarm" it reports after onset is not evidence it detected
    the fault — it is simply the same, already-triggered alarm continuing
    across the onset boundary. A detection delay is only meaningful when
    computed against a model that was silent beforehand.
    """
    mask = end_idx < onset_row
    if not mask.any():
        return False
    pre_errors = errors[mask]
    if len(pre_errors) < persistence:
        return False
    tail = pre_errors[-persistence:]
    return bool(np.all(tail > threshold))


def post_onset_alarm_delay(errors, end_idx, onset_row, threshold, persistence=3):
    """First alarm strictly within the post-onset (fault-active) region,
    but only counted as a valid detection if the model was NOT already in
    an active alarm run immediately before onset (see
    `pre_onset_alarm_state`). If the model was already alarming going into
    the fault, the "delay" is not measurable / not attributable to the
    fault, and this returns (alarm_row, None, True) — the third value
    flags the contamination so callers must not report a numeric delay.

    Returns (alarm_row, delay_s, contaminated):
      - alarm_row: end index of the first post-onset alarm window, or None
        if the fault segment is never flagged (a miss).
      - delay_s: seconds from onset to that alarm, or None if there is no
        alarm, or if the alarm is contaminated by a pre-existing alarm run.
      - contaminated: True if the model was already alarming right before
        onset, meaning the reported alarm_row (if any) proves nothing about
        fault detection.
    """
    contaminated = pre_onset_alarm_state(errors, end_idx, onset_row, threshold, persistence)

    mask = end_idx >= onset_row
    if not mask.any():
        return None, None, contaminated
    post_errors = errors[mask]
    post_end = end_idx[mask]

    run = 0
    for i in range(len(post_errors)):
        run = run + 1 if post_errors[i] > threshold else 0
        if run >= persistence:
            alarm_row = int(post_end[i - persistence + 1])
            delay = None if contaminated else float(alarm_row - onset_row)
            return alarm_row, delay, contaminated
    return None, None, contaminated


def pre_onset_false_alarm(errors, end_idx, onset_row, threshold):
    """False-alarm count/rate on windows strictly before the fault onset.

    This is the metric that should be reported as "FA rate" — computed
    only from windows whose end index is < onset_row, independent of
    whatever happens after the fault starts.
    """
    mask = end_idx < onset_row
    if not mask.any():
        return 0, 0, 0.0
    pre_errors = errors[mask]
    fa = int((pre_errors > threshold).sum())
    total = int(len(pre_errors))
    return fa, total, fa / max(1, total)
