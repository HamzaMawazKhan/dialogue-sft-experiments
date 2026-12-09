"""Persist source-reviewed actor-explicit targets without changing source data."""
import hashlib
import json
from pathlib import Path

LAB = Path(__file__).resolve().parent
SOURCE = LAB / 'results/full/speaker-grounding/experiment-v1'
ROOT = LAB / 'results/full/speaker-grounding/actor-explicit-v1'


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def packet(start, end):
    rows = read(SOURCE / 'train-conversations.json')
    for number in range(start, end + 1):
        row = rows[number - 1]
        print('\nCASE', number, row['id'])
        print(row['dialogue'])
        print('ORIGINAL TARGET:', row['summary'])


def record(items):
    """Store only manually authored targets after reading the entire source."""
    rows = read(SOURCE / 'train-conversations.json')
    path = ROOT / 'target-reviews-v1.json'
    reviews = read(path) if path.exists() else {}
    for number, (summary, note) in items.items():
        row = rows[number - 1]
        assert row['id'] not in reviews, 'Existing reviews require a logged correction.'
        assert summary.strip() and note.strip()
        reviews[row['id']] = {
            'case': number, 'original_summary': row['summary'],
            'summary': summary, 'source_check': note,
            'dialogue_sha256': hashlib.sha256(row['dialogue'].encode()).hexdigest(),
            'reviewer': 'Source-checked assistant rewrite; not independent human annotation',
        }
    save(path, reviews)
    print('Reviewed targets:', len(reviews), '/ 200')


def export():
    rows = read(SOURCE / 'train-conversations.json')
    reviews = read(ROOT / 'target-reviews-v1.json')
    assert len(reviews) == len(rows) == 200
    for row in rows:
        review = reviews[row['id']]
        assert review['dialogue_sha256'] == hashlib.sha256(row['dialogue'].encode()).hexdigest()
    destination = ROOT / 'curated-v1-train.json'
    rewritten = [{**row, 'summary': reviews[row['id']]['summary']} for row in rows]
    if destination.exists():
        assert read(destination) == rewritten, 'Export already frozen.'
    else:
        save(destination, rewritten)
    print('Exported 200 matched source-checked targets.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=10)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    export() if args.export else packet(args.start, args.end)
