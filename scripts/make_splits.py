"""Split a single-split dataset into train / validation / test without text leakage.

The same sentence is often read by several speakers (Common Voice). A sentence
in validation or test must not be heard in training, so a split is chosen per
TEXT, and every clip of that text goes to it. Each speaker contributes its own
share of held-out texts so every voice is evaluated.

    python scripts/make_splits.py --inputs data/train-*.parquet --output splits.json

Reads only the id, speaker and text columns (no audio). Deterministic: the
choice follows a hash of the normalized text.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


def text_key(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def rank(key, salt):
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def assign(rows, held_out=0.02, minimum=5):
    """rows: dicts with id, speaker, text -> {id: split}."""
    by_speaker = defaultdict(set)
    for row in rows:
        by_speaker[row["speaker"]].add(text_key(row["text"]))
    chosen = {}
    for split in ("validation", "test"):
        for speaker in sorted(by_speaker):
            texts = sorted((t for t in by_speaker[speaker] if t not in chosen), key=lambda t: rank(t, split))
            count = max(minimum, round(held_out * len(by_speaker[speaker])))
            for text in texts[:count]:
                chosen[text] = split
    return {row["id"]: chosen.get(text_key(row["text"]), "train") for row in rows}


def read_rows(paths, id_column, speaker_column, text_column):
    import pyarrow.parquet as pq
    rows = []
    for path in paths:
        table = pq.read_table(path, columns=[id_column, speaker_column, text_column]).to_pylist()
        rows += [{"id": str(r[id_column]), "speaker": r[speaker_column], "text": r[text_column] or ""} for r in table]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", type=float, default=0.02, help="Share of each speaker's texts for validation, and again for test")
    parser.add_argument("--minimum", type=int, default=5, help="At least this many texts per speaker in each held-out split")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--speaker-column", default="speaker_id")
    parser.add_argument("--text-column", default="text")
    args = parser.parse_args()
    rows = read_rows(args.inputs, args.id_column, args.speaker_column, args.text_column)
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("ids are not unique")
    splits = assign(rows, args.held_out, args.minimum)
    args.output.write_text(json.dumps(splits, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    counts = Counter(splits.values())
    per_speaker = defaultdict(Counter)
    for row in rows:
        per_speaker[row["speaker"]][splits[row["id"]]] += 1
    print(json.dumps({"clips": dict(counts), "per_speaker": {k: dict(v) for k, v in sorted(per_speaker.items())}}, indent=1))


if __name__ == "__main__":
    main()
