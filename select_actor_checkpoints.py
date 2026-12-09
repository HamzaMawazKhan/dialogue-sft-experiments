"""Select actor-target checkpoints using source-reviewed validation evidence."""
import argparse
import hashlib
from datetime import datetime, timezone

from curate_actor_targets import ROOT, read, save
from review_actor_outputs import PRIOR, decisions, key, judgment_hash


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(candidate, stage, annotations, judgments, source_ids):
    path = ROOT / 'outputs' / stage / candidate['id'] / 'outputs.json'
    data = read(path)
    assert data['attention_backend'] == 'eager'
    assert data['all_model_tensors_unchanged_after_every_example']
    assert [row['id'] for row in data['outputs']] == source_ids
    cases = []
    for row in data['outputs']:
        review = judgments[key(row)]
        assert review['source_id'] == row['id'] and review['prediction'] == row['prediction']
        count = len(annotations[row['id']]['essential_facts'])
        coverage = (len(review['full_facts']) + .5 * len(review['partial_facts'])) / count
        invalid = row['format_failure'] or not row['prediction'].strip() or review['attribution'] == 'format_failure'
        cases.append({
            'source_id': row['id'], 'review_id': key(row), 'coverage': coverage,
            'error_free_coverage': coverage if not invalid and review['attribution'] == 'no_clear_error' else 0,
            'clear_error': review['attribution'] == 'clear_error',
            'uncertain': review['attribution'] == 'uncertain',
            'other_factual_error': review['other_factual_error'], 'format_failure': bool(invalid),
            'summary_cap': row['summary_cap'], 'summary_words': len(row['prediction'].split()),
        })
    result = {**candidate, 'n': len(cases), 'cases': cases, 'output_sha256': sha(path)}
    for name in ('coverage', 'error_free_coverage', 'summary_words'):
        result[name] = sum(case[name] for case in cases) / len(cases)
    for name in ('clear_error', 'uncertain', 'other_factual_error', 'format_failure', 'summary_cap'):
        result[name] = sum(case[name] for case in cases)
    return result


def ranking(row):
    return (-round(row['error_free_coverage'], 12), -round(row['coverage'], 12),
            row['clear_error'], row['step'], row['id'])


def select(stage, version):
    destination = ROOT / f'{stage}-selection-{version}.json'
    assert not destination.exists(), 'Selection is already frozen.'
    original_condition = ('original-v6' if version == 'v6' else
                          'original-v4' if version in ('v4', 'v5') else 'original')
    conditions = [original_condition, f'curated-{version}', 'previous_best']
    if version == 'v6':
        conditions.append('original-v4')
    candidates = [c for c in read(ROOT / 'candidate-inventory.json') if c['condition'] in conditions]
    if version == 'v6':
        candidates = [c for c in candidates if c['condition'] != 'original-v4' or c['id'] == 'original-v4__s25']
    if stage == 'validation':
        allowed = read(ROOT / f'screen-selection-{version}.json')['finalists']
        candidates = [c for c in candidates if c['id'] in allowed]
    assert len(candidates) == ((22 if stage == 'screen' else 8) if version == 'v6' else (21 if stage == 'screen' else 7))
    sources = read(PRIOR / ('screen-25.json' if stage == 'screen' else 'validation-100.json'))
    annotations = read(PRIOR / 'validation-annotations-frozen.json')
    judgments = decisions()
    scores = [score(c, stage, annotations, judgments, [r['id'] for r in sources]) for c in candidates]
    if version in ('v5', 'v6'):
        # Reusing control outputs must also preserve their frozen judgments.
        frozen_control = read(ROOT / f'{stage}-selection-v4.json')['rankings']
        for condition in ('original-v4', 'previous_best'):
            old_scores = {row['id']: row for row in frozen_control[condition]}
            for row in scores:
                if row['condition'] == condition:
                    assert row == old_scores[row['id']], 'Frozen control evidence changed.'
    used = {case['review_id'] for item in scores for case in item['cases']}
    local = read(ROOT / 'output-reviews.json')
    audit = read(ROOT / 'review-audit.json')
    for identifier in used & set(local):
        assert audit.get(identifier, {}).get('judgment_sha256') == judgment_hash(judgments[identifier]), \
            f'Second source-check still required: {identifier}'
    snapshot = ROOT / f'{stage}-judgments-{version}-frozen.json'
    assert not snapshot.exists()
    save(snapshot, {identifier: judgments[identifier] for identifier in sorted(used)})
    grouped = {condition: sorted([s for s in scores if s['condition'] == condition], key=ranking)
               for condition in conditions}
    result = {'stage': stage, 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
              'protocol_sha256': sha(ROOT / ('protocol.json' if version == 'v1' else f'protocol-{version}.json')), 'judgments_sha256': sha(snapshot),
              'annotations_sha256': sha(PRIOR / 'validation-annotations-frozen.json'),
              'rankings': grouped}
    if stage == 'screen':
        result['finalists'] = [r['id'] for condition in conditions for r in grouped[condition][:3]]
    else:
        result['winners'] = {condition: rows[0]['id'] for condition, rows in grouped.items()}
        baseline = sorted((grouped[condition][0] for condition in conditions
                           if condition != f'curated-{version}'), key=ranking)[0]
        winner = grouped[f'curated-{version}'][0]
        result['comparison_baseline'] = baseline['id']
        result['validation_gate_passed'] = (
            winner['error_free_coverage'] - baseline['error_free_coverage'] >= .05 - 1e-12
            and winner['clear_error'] < baseline['clear_error']
            and winner['coverage'] >= baseline['coverage'] - .02 - 1e-12)
        if version in ('v3', 'v4', 'v5', 'v6'):
            result['reliability_gate_passed'] = (result['validation_gate_passed']
                and winner['other_factual_error'] <= baseline['other_factual_error'])
    save(destination, result)
    for condition, rows in grouped.items():
        print(condition)
        for row in rows:
            print(row['id'], 'errors', row['clear_error'], 'coverage', round(row['coverage']*100, 2),
                  'error-free coverage', round(row['error_free_coverage']*100, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen', 'validation'])
    parser.add_argument('--version', default='v1')
    args = parser.parse_args()
    select(args.stage, args.version)
