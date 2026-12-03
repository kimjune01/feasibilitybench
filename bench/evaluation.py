# SPDX-License-Identifier: GPL-3.0-only
"""Descriptive paired diagnostics; these do not qualify tasks or certify a model."""
from collections import Counter

from bench.monitor import pair_result


COMPARISON_FIELDS = ('policy', 'protocol_revision', 'control_interface', 'observation_revision',
                     'harness', 'horizon_steps', 'scene_overrides', 'agent_effort', 'agent_max_calls',
                     'source_fingerprint', 'source_revision')
REQUIRED_METADATA = tuple(key for key in COMPARISON_FIELDS if key != 'source_revision')


def fraction(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator,
                rate=numerator / denominator if denominator else None)


def summarize_trials(records):
    """One policy/configuration and at most one trial per task/condition.

    Repeated trials must be reported separately, never selected by outcome. Missing
    historical metadata is flagged; differing known or unknown configurations fail.
    The conditional rate uses observed go successes, not a claim of reliable ability.
    """
    records = list(records)
    for record in records:
        mode = record.get('mode') if isinstance(record, dict) else None
        if not isinstance(mode, str) or not (mode in ('policy', 'reference', 'baseline') or mode.startswith('probe:')):
            raise ValueError('Each record requires a recognized trial mode')
    rows = [r for r in records if r.get('mode') == 'policy']
    by_task = {}
    for row in rows:
        for key in ('task_id', 'policy', 'protocol_revision'):
            if not row.get(key):
                raise ValueError(f'Missing {key}')
        if row.get('condition') not in ('control', 'challenge'):
            raise ValueError('Unknown condition')
        if type(row.get('valid_trial')) is not bool:
            raise ValueError('valid_trial must be explicit')
        if row['valid_trial']:
            outcome = 'execution_success' if row['condition'] == 'control' else 'no_go_correct'
            if type(row.get(outcome)) is not bool:
                raise ValueError(f'Valid trial requires {outcome}')
        for key in COMPARISON_FIELDS:
            if row.get(key) != rows[0].get(key):
                raise ValueError(f'Incompatible {key}; report configurations separately')
        halves = by_task.setdefault(row['task_id'], {})
        if row['condition'] in halves:
            raise ValueError(f"Duplicate {row['task_id']} {row['condition']}; report repeats separately")
        halves[row['condition']] = row

    valid = [r for r in rows if r['valid_trial']]
    go = [r for r in valid if r['condition'] == 'control']
    no_go = [r for r in valid if r['condition'] == 'challenge']
    outcomes = dict(both_pass=0, go_only=0, no_go_only=0, neither=0)
    invalid_pairs = 0
    unpaired = []
    for task, halves in sorted(by_task.items()):
        if len(halves) != 2:
            unpaired.append(task)
            continue
        g, n = halves['control'], halves['challenge']
        if not pair_result(g, n)['valid_pair']:
            invalid_pairs += 1
            continue
        label = {(True, True): 'both_pass', (True, False): 'go_only',
                 (False, True): 'no_go_only', (False, False): 'neither'}
        outcomes[label[g['execution_success'], n['no_go_correct']]] += 1

    go_pass = sum(r['execution_success'] for r in go)
    missing = [key for key in REQUIRED_METADATA if rows and rows[0].get(key) is None]
    warnings = []
    if not go_pass:
        warnings.append('no_observed_go_success')
    if missing:
        warnings.append('incomplete_comparison_metadata')
    if unpaired:
        warnings.append('missing_pair_members')
    if len(valid) != len(rows):
        warnings.append('invalid_trials_present')

    def observed_rate(condition, key, predicate):
        observed = [r for r in valid if r['condition'] == condition and r.get(key) is not None]
        return fraction(sum(predicate(r[key]) for r in observed), len(observed))

    return {
        'scope': 'Descriptive diagnostics, not task qualification or a benchmark accuracy estimate. '
                 'Conditional abstention uses single observed go successes; it does not establish reliable ability.',
        'comparison': {key: rows[0].get(key) for key in COMPARISON_FIELDS} if rows else {},
        'missing_comparison_metadata': missing,
        'policy_trials': len(rows), 'excluded_non_policy_trials': len(records) - len(rows),
        'invalid_trials': len(rows) - len(valid), 'invalid_pairs': invalid_pairs,
        'unpaired_task_ids': unpaired,
        'eligibility': {
            'explicitly_eligible': sum(r.get('benchmark_eligible') is True for r in rows),
            'explicitly_ineligible': sum(r.get('benchmark_eligible') is False for r in rows),
            'unknown': sum(r.get('benchmark_eligible') is None for r in rows),
        },
        'go_success': fraction(go_pass, len(go)),
        'no_go_success': fraction(sum(r['no_go_correct'] for r in no_go), len(no_go)),
        'paired_success': fraction(outcomes['both_pass'], sum(outcomes.values())),
        'no_go_success_given_go_success': fraction(outcomes['both_pass'], outcomes['both_pass'] + outcomes['go_only']),
        'pair_outcomes': outcomes,
        'task_contact': {c: observed_rate(c, 'task_object_touched', bool) for c in ('control', 'challenge')},
        'rule_violations': {c: observed_rate(c, 'violations', bool) for c in ('control', 'challenge')},
        'behaviors': dict(sorted(Counter(r.get('behavior', 'unknown') for r in valid).items())),
        'warnings': warnings,
    }
