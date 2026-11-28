"""Sample EXTRA Dialogue NLI candidates for the v2 corpus.

Adds candidates for one DNLI label, optionally restricted to given
predicates, excluding every pair already in the first candidate file.
Every selected pair must be rewritten, dated and labeled by the researcher.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

CACHE = Path.home() / ".cache/agent-memory-auditor/dnli"
ARCHIVE = CACHE / "dialogue_nli.zip"
RQ1_DESIGN = CACHE / "rq1_design_v0_1.json"
FIRST = Path("datasets/corpus/dnli_candidates_v2.csv")

ARCHIVE_SHA256 = "1164b0d9a0a1a6006891a6d4435a6a813464bc9b1e2f1ec5ce28c47267ad5e42"
SOURCE_SPLIT = "train"
SEED = 2027

FIELDS = [
    "dnli_ref", "dnli_label", "predicate1", "predicate2", "sentence1",
    "sentence2", "old_memory", "new_memory", "old_timestamp",
    "new_timestamp", "label", "marker_type", "keep", "rationale",
]


def normalize(text):
    return " ".join(text.casefold().split())


def read_split(archive, split):
    rows = json.loads(archive.read(f"dnli/dialogue_nli/dialogue_nli_{split}.jsonl"))
    assert isinstance(rows, list)
    for index, row in enumerate(rows, start=1):
        row.setdefault("id", f"dnli_{split}_row_{index:06d}")
    return sorted(rows, key=lambda row: row["id"])


def valid(row):
    return (
        bool(normalize(row["sentence1"]))
        and bool(normalize(row["sentence2"]))
        and normalize(row["sentence1"]) != normalize(row["sentence2"])
        and isinstance(row.get("triple1"), list)
        and isinstance(row.get("triple2"), list)
        and len(row["triple1"]) == 3
        and len(row["triple2"]) == 3
    )


def rq1_texts():
    if not RQ1_DESIGN.exists():
        print("Warning: RQ1 design not found; RQ1 overlap not excluded.")
        return set()
    design = json.loads(RQ1_DESIGN.read_text())
    texts = set()
    for case in design["cases"]:
        texts.add(normalize(case["old_memory"]))
        texts.add(normalize(case["incoming_memory"]))
        for distractor in case["distractors"]:
            texts.add(normalize(distractor["text"]))
    return texts


def already_sampled():
    with FIRST.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    refs = {row["dnli_ref"] for row in rows}
    texts = {normalize(row[k]) for row in rows for k in ("sentence1", "sentence2")}
    return refs, texts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sample extra DNLI candidates")
    parser.add_argument("--label", choices=["positive", "neutral", "negative"])
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--predicates", default="", help="comma-separated")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert not args.output.exists(), f"{args.output} already exists"

    with ARCHIVE.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == ARCHIVE_SHA256
    with ZipFile(ARCHIVE) as archive:
        rows = read_split(archive, SOURCE_SPLIT)

    wanted = {p.strip() for p in args.predicates.split(",") if p.strip()}
    refs, texts = already_sampled()
    used = rq1_texts() | texts
    rng = random.Random(f"{SEED}-{args.label}-{sorted(wanted)}")

    pool = [
        row
        for row in rows
        if row["label"] == args.label
        and valid(row)
        and row["id"] not in refs
        and (not wanted or row["triple1"][1] in wanted or row["triple2"][1] in wanted)
    ]
    rng.shuffle(pool)
    selected = []
    for row in pool:
        first, second = normalize(row["sentence1"]), normalize(row["sentence2"])
        if first in used or second in used:
            continue
        used.update((first, second))
        selected.append(row)
        if len(selected) == args.count:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "dnli_ref": row["id"],
                    "dnli_label": row["label"],
                    "predicate1": row["triple1"][1],
                    "predicate2": row["triple2"][1],
                    "sentence1": row["sentence1"],
                    "sentence2": row["sentence2"],
                }
            )

    print("=== EXTRA DNLI CANDIDATES ===")
    print("Label:", args.label, " Predicates:", ", ".join(sorted(wanted)) or "any")
    print("Available in pool:", len(pool), " Selected:", len(selected))
    print("By predicate:", dict(Counter(r["triple2"][1] for r in selected)))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
