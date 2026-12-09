"""Source-checked short targets plus reversible speaker-label augmentation.

The augmentation changes only speaker identifiers, consistently in dialogue and
target. Names, facts, turn order, and the 200 underlying sources stay unchanged.
"""
import argparse
import hashlib
import re

from curate_actor_targets import ROOT, SOURCE, read, save, packet


def swap_speakers(text):
    return re.sub(r"#Person([12])#", lambda match: f"#Person{3-int(match[1])}#", text)


def record(items):
    rows = read(SOURCE / "train-conversations.json")
    path = ROOT / "target-reviews-v2.json"
    reviews = read(path) if path.exists() else {}
    for number, (summary, note) in items.items():
        row = rows[number - 1]
        assert row["id"] not in reviews
        assert summary.strip() and note.strip() and len(summary.split()) <= 45
        assert "(#Person" not in summary, "Use canonical speaker labels, not name-label pairs."
        assert set(re.findall(r"#Person\d+#", summary)) <= set(re.findall(r"#Person\d+#", row["dialogue"]))
        reviews[row["id"]] = {
            "case": number, "summary": summary, "source_check": note,
            "dialogue_sha256": hashlib.sha256(row["dialogue"].encode()).hexdigest(),
            "reviewer": "Source-checked assistant rewrite; not independent human annotation",
        }
    save(path, reviews)
    print("Reviewed concise targets:", len(reviews), "/ 200")


def export():
    sources = read(SOURCE / "train-conversations.json")
    reviews = read(ROOT / "target-reviews-v2.json")
    assert len(reviews) == len(sources) == 200
    rows = []
    for source in sources:
        review = reviews[source["id"]]
        assert hashlib.sha256(source["dialogue"].encode()).hexdigest() == review["dialogue_sha256"]
        original = {**source, "summary": review["summary"], "source_id": source["id"], "view": "original"}
        swapped = {**original, "id": source["id"] + "__swapped", "view": "swapped",
                   "dialogue": swap_speakers(source["dialogue"]), "summary": swap_speakers(review["summary"])}
        assert swap_speakers(swapped["dialogue"]) == source["dialogue"]
        assert swap_speakers(swapped["summary"]) == review["summary"]
        rows.extend([original, swapped])
    path = ROOT / "curated-v2-train.json"
    if path.exists():
        assert read(path) == rows, "Export is already frozen."
    else:
        save(path, rows)
    print("Exported 400 views of 200 source conversations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    export() if args.export else packet(args.start, args.end)
