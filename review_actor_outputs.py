"""Source-grounded semantic review; never derive labels from lexical heuristics."""
import hashlib
import json
from curate_actor_targets import ROOT, SOURCE, read, save

PRIOR = SOURCE.parent / 'attribution-selection-v1'
LABELS = {'N': 'no_clear_error', 'E': 'clear_error', 'U': 'uncertain', 'F': 'format_failure'}


def key(row):
    return hashlib.sha256((row['id'] + '\0' + row['prediction']).encode()).hexdigest()[:16]


def decisions():
    # Identical source + exact summary uses the same frozen source-fact rubric.
    prior = {**read(PRIOR / 'screen-judgments-frozen.json'),
             **read(PRIOR / 'finalists-judgments-frozen.json')}
    path = ROOT / 'output-reviews.json'
    return {**prior, **(read(path) if path.exists() else {})}


def collect(stage):
    unique = {}
    for folder in sorted((ROOT / 'outputs' / stage).glob('*')):
        path = folder / 'outputs.json'
        if not path.exists():
            path = folder / 'progress.json'
        if path.exists():
            for row in read(path)['outputs']:
                unique[key(row)] = {'source_id': row['id'], 'prediction': row['prediction']}
    return unique


def packet(stage, start=1, end=100, audit=False):
    sources = read(PRIOR / ('screen-25.json' if stage == 'screen' else 'validation-100.json'))
    facts = read(PRIOR / 'validation-annotations-frozen.json')
    known = decisions()
    unique = collect(stage)
    for number, source in enumerate(sources, 1):
        if not start <= number <= end:
            continue
        local = read(ROOT / 'output-reviews.json') if (ROOT / 'output-reviews.json').exists() else {}
        checked = read(ROOT / 'review-audit.json') if (ROOT / 'review-audit.json').exists() else {}
        pending = {k: v for k, v in unique.items() if v['source_id'] == source['id'] and
                   (k in local and checked.get(k, {}).get('judgment_sha256') != judgment_hash(known[k])
                    if audit else k not in known)}
        if not pending:
            continue
        print('\nCASE', number, source['id'])
        print(source['dialogue'])
        print('FROZEN FACTS', facts[source['id']])
        for identifier, row in sorted(pending.items()):
            print(identifier, row['prediction'])
            if audit:
                print('CURRENT REVIEW', known[identifier])


def judgment_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def mark_audited(identifiers, note):
    """Call only after actually rereading each source and judgment in a packet."""
    assert note
    judgments = decisions()
    path = ROOT / 'review-audit.json'
    checked = read(path) if path.exists() else {}
    for identifier in identifiers:
        checked[identifier] = {'judgment_sha256': judgment_hash(judgments[identifier]),
                               'note': note, 'reviewer': 'Same assistant second pass; not independent review'}
    save(path, checked)


def correct(identifier, label, full, partial, other, rationale, reason):
    """Preserve a transparent amendment trail; never change prior artifacts."""
    path = ROOT / 'output-reviews.json'
    saved = read(path) if path.exists() else {}
    previous = decisions()[identifier]
    assert reason and rationale and label in LABELS
    allowed = {f['id'] for f in read(PRIOR / 'validation-annotations-frozen.json')[previous['source_id']]['essential_facts']}
    full, partial = [f'F{i}' for i in full], [f'F{i}' for i in partial]
    assert not set(full) & set(partial) and set(full + partial) <= allowed
    updated = {**previous, 'attribution': LABELS[label], 'full_facts': full,
               'partial_facts': partial, 'other_factual_error': other, 'rationale': rationale}
    history_path = ROOT / 'review-amendments.json'
    history = read(history_path) if history_path.exists() else []
    history.append({'id': identifier, 'previous': previous, 'updated': updated, 'reason': reason})
    save(history_path, history)
    saved[identifier] = updated
    save(path, saved)


def record(items):
    known = decisions()
    path = ROOT / 'output-reviews.json'
    saved = read(path) if path.exists() else {}
    unique = {**collect('screen'), **collect('validation')}
    annotations = read(PRIOR / 'validation-annotations-frozen.json')
    for identifier, (label, full, partial, other, reason) in items.items():
        assert identifier not in known, 'Use an explicit logged correction for an existing review.'
        row = unique[identifier]
        full = [f'F{i}' for i in full]
        partial = [f'F{i}' for i in partial]
        allowed = {f['id'] for f in annotations[row['source_id']]['essential_facts']}
        assert not set(full) & set(partial)
        assert len(full) == len(set(full)) and len(partial) == len(set(partial))
        assert set(full + partial) <= allowed and label in LABELS and reason
        saved[identifier] = {**row, 'attribution': LABELS[label], 'full_facts': full,
                             'partial_facts': partial, 'other_factual_error': other,
                             'rationale': reason, 'reviewer': 'Source-grounded assistant, candidate labels omitted from review packet'}
    save(path, saved)
    print('Recorded', len(items), 'new reviews; total new:', len(saved))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen', 'validation'])
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=100)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    packet(args.stage, args.start, args.end, args.audit)
