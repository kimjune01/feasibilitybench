# SPDX-License-Identifier: GPL-3.0-only
"""Explicitly label exploratory candidate runs without promoting their scenes."""
from bench.monitor import PILOT_IDS, CANDIDATE_IDS


def trial_labels(task, *, model, exploratory=False):
    if task not in PILOT_IDS + CANDIDATE_IDS:
        raise ValueError('Unknown paired task: '+task)
    candidate = task in CANDIDATE_IDS
    if candidate and model and not exploratory:
        raise ValueError('Candidate model runs require --exploratory: '+task)
    return {'benchmark_eligible': not candidate,
            'qualification_status': 'unqualified_candidate' if candidate else 'pilot',
            'exploratory': bool(exploratory)}
