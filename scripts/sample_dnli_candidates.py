"""Sample Dialogue NLI candidates for the hand-adapted half of the v2 corpus.

The script only proposes candidate pairs. Every selected pair must be
rewritten by the researcher as stored assistant memories, dated, and
labeled manually.
"""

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
OUTPUT = Path("datasets/corpus/dnli_candidates_v2.csv")

ARCHIVE_SHA256 = "1164b0d9a0a1a6006891a6d4435a6a813464bc9b1e2f1ec5ce28c47267ad5e42"
SOURCE_SPLIT = "train"
SEED = 2026

# About 2x what is needed, so the researcher can choose and discard.
CANDIDATES_PER_LABEL = {
    "positive": 80,   # -> consistent
    "neutral": 80,    # -> new
    "negative": 160,  # -> updated or contradictory (researcher decides)
}

FIELDS = [
    "dnli_ref",
    "dnli_label",
    "predicate1",
    "predicate2",
    "sentence1",
    "sentence2",
    "old_memory",
    "new_memory",
    "old_timestamp",
    "new_timestamp",
    "label",
    "marker_type",
    "keep",
    "rationale",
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


def main():
    assert not OUTPUT.exists(), f"{OUTPUT} already exists"

    with ARCHIVE.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == ARCHIVE_SHA256

    with ZipFile(ARCHIVE) as archive:
        rows = read_split(archive, SOURCE_SPLIT)

    excluded = rq1_texts()
    rng = random.Random(SEED)
    used = set(excluded)
    selected = []

    for label, wanted in CANDIDATES_PER_LABEL.items():
        pool = [row for row in rows if row["label"] == label and valid(row)]
        rng.shuffle(pool)
        count = 0
        for row in pool:
            first = normalize(row["sentence1"])
            second = normalize(row["sentence2"])
            if first in used or second in used:
                continue
            used.update((first, second))
            selected.append(row)
            count += 1
            if count == wanted:
                break
        assert count == wanted, f"Only {count} {label} candidates available"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8", newline="") as file:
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

    print("=== DNLI CANDIDATES FOR V2 CORPUS ===")
    print("Source split:", SOURCE_SPLIT)
    print("RQ1 texts excluded:", len(excluded))
    print("Candidates:", dict(Counter(row["label"] for row in selected)))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
