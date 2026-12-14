"""Run the front end over every transcript and report what it cannot read.

    python scripts/frontend_coverage.py --inputs data/train-*.parquet --report docs/frontend_coverage.md

Lists characters that produced <unk>, transcripts that failed, how often each
phoneme occurs (rare phonemes are learned badly), and samples of normalized
text with digits, abbreviations or Cyrillic for a by-eye check.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import pyarrow.parquet as pq
    from tiny_voca_uz.frontend.normalizer import normalize
    from tiny_voca_uz.text import PHONES, phonemize
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--text-column", default="text")
    args = parser.parse_args()
    texts = []
    for path in args.inputs:
        texts += [r[args.text_column] for r in pq.read_table(path, columns=[args.text_column]).to_pylist()]
    distinct = sorted(set(t for t in texts if t))
    unknown, failures, phones, special = Counter(), [], Counter(), []
    unknown_examples = {}
    for text in distinct:
        try:
            result = phonemize(text)
        except ValueError as error:
            failures.append((text, str(error)))
            continue
        for char in result.unknown:
            unknown[char] += 1
            unknown_examples.setdefault(char, text)
        phones.update(s for s in result.symbols if s in PHONES)
        if re.search(r"[0-9%$№A-Z]{2,}|\d|[Ѐ-ӿ]", text) and len(special) < 40:
            special.append((text, normalize(text)))
    total = sum(phones.values())
    lines = ["# Front-end coverage", "", f"{len(texts):,} transcripts, {len(distinct):,} distinct.", "",
             f"Transcripts that could not be read: {len(failures)}.", f"Characters without a phoneme: {sum(unknown.values())} "
             f"({len(unknown)} distinct).", ""]
    if unknown:
        lines += ["## Unknown characters", "", "| Char | Code | Count | Example |", "|---|---|---:|---|"]
        lines += [f"| `{c}` | U+{ord(c):04X} | {n} | {unknown_examples[c][:80]} |" for c, n in unknown.most_common(40)]
        lines.append("")
    lines += ["## Phoneme frequency", "", "| Phoneme | Count | Share |", "|---|---:|---:|"]
    lines += [f"| {p} | {phones[p]:,} | {100 * phones[p] / max(1, total):.2f}% |" for p in sorted(PHONES, key=lambda p: -phones[p])]
    if failures:
        lines += ["", "## Failures", ""] + [f"- {t[:100]} — {e}" for t, e in failures[:40]]
    if special:
        lines += ["", "## Normalization samples (digits, capitals, Cyrillic)", "", "| Text | Normalized |", "|---|---|"]
        lines += [f"| {t[:90]} | {n[:120]} |" for t, n in special]
    report = "\n".join(lines) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    print(json.dumps({"distinct": len(distinct), "failures": len(failures), "unknown": dict(unknown.most_common(20)),
                      "missing_phones": [p for p in PHONES if not phones[p]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
