"""Validate and assemble the v2 evaluation corpus (Stage 2 plan).

Inputs
------
--hand   Hand-written pairs: a .txt or .docx in the section format below,
         or a .csv with old_memory/new_memory/label[/marker_type] columns.
--pilot  The 20 handwritten pilot pairs (CSV, optional).
--dnli   DNLI candidates CSV after manual adaptation. Only rows whose
         `keep` column is yes/y/x/1/true are used.

Text format for hand-written pairs::

    === CONSISTENT ===
    HC001
    Old memory: I live in Miami.
    New memory: I reside in Miami.
    Marker: none          (optional; required for updated pairs)
    Topic: residence      (optional)

Without --write the script only validates and prints a progress report,
so it can be run as often as needed while the corpus is being written.
With --write (complete corpus only) it creates the split files and a
manifest with SHA-256 hashes under datasets/v2/.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

LABELS = ("consistent", "new", "updated", "contradictory")
MARKERS = ("explicit", "implicit", "none")
SOURCES = ("hand_written", "dnli_adapted")

TARGET_PER_LABEL = 75
TARGET_PER_SOURCE = 150
DEV_PER_LABEL = 25
HELDOUT_PER_LABEL = 50
TARGET_UPDATED_EXPLICIT = 45
TARGET_UPDATED_IMPLICIT = 30
TARGET_CONTRADICTORY_TEMPORAL = 15

SEED = 4304
OUT = Path("datasets/v2")
KEEP_VALUES = {"yes", "y", "x", "1", "true"}
NEAR_DUPLICATE = 0.85

TEMPORAL = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december|now|no longer|these days|anymore|since|recently|"
    r"last (?:week|month|year)|this (?:week|month|year|semester|term|fall)|"
    r"as of|starting|started|began|moved|switched|changed|from now on)\b",
    re.IGNORECASE,
)

FIELDS = [
    "pair_id",
    "persona_id",
    "topic",
    "old_memory",
    "new_memory",
    "old_timestamp",
    "new_timestamp",
    "label",
    "marker_type",
    "source",
    "dnli_ref",
    "split",
]


def normalize(text):
    return " ".join(text.casefold().split())


# ---------------------------------------------------------------- loading


def read_text(path):
    if path.suffix.lower() == ".docx":
        try:
            from docx import Document
        except ImportError as error:  # pragma: no cover - depends on env
            raise SystemExit(
                "Install python-docx (pip install python-docx) "
                "or save the Word file as .txt"
            ) from error
        return "\n".join(p.text for p in Document(path).paragraphs)
    return path.read_text(encoding="utf-8-sig")


def parse_sections(text):
    """Parse the '=== LABEL ===' text format into pair dictionaries."""
    pairs, label, current = [], None, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        header = re.match(r"^=+\s*([A-Za-z]+)", line)
        if header and line.startswith("="):
            label = header.group(1).casefold()
            current = None
            continue
        field = re.match(
            r"^(old memory|new memory|marker|topic)\s*:\s*(.*)$", line, re.IGNORECASE
        )
        if field and current is not None:
            key = {
                "old memory": "old_memory",
                "new memory": "new_memory",
                "marker": "marker_type",
                "topic": "topic",
            }[field.group(1).casefold()]
            current[key] = field.group(2).strip()
            continue
        if label is None:
            continue  # title or notes before the first section header
        if field is None and re.fullmatch(r"[A-Za-z0-9_-]+", line):
            current = {"pair_id": line, "label": label or ""}
            pairs.append(current)
            continue
        raise ValueError(f"Unrecognized line: {raw!r}")
    return pairs


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_hand(path):
    rows = (
        load_csv(path)
        if path.suffix.lower() == ".csv"
        else parse_sections(read_text(path))
    )
    return [dict(row, source="hand_written", dnli_ref="") for row in rows]


def load_dnli(path):
    rows = [
        r for r in load_csv(path) if r.get("keep", "").strip().casefold() in KEEP_VALUES
    ]
    for row in rows:
        row.setdefault("pair_id", "")
        if not row["pair_id"]:
            row["pair_id"] = "D-" + row["dnli_ref"]
        row["source"] = "dnli_adapted"
    return rows


# ------------------------------------------------------------- validation


def clean(row):
    marker = (row.get("marker_type") or "").strip().casefold() or "none"
    return {
        "pair_id": (row.get("pair_id") or "").strip(),
        "topic": (row.get("topic") or "").strip(),
        "old_memory": (row.get("old_memory") or "").strip(),
        "new_memory": (row.get("new_memory") or "").strip(),
        "label": (row.get("label") or "").strip().casefold(),
        "marker_type": marker,
        "source": row["source"],
        "dnli_ref": (row.get("dnli_ref") or "").strip(),
    }


def validate(pairs):
    errors = []
    ids = Counter(p["pair_id"] for p in pairs)
    for pid, count in ids.items():
        if count > 1:
            errors.append(f"Duplicate pair_id {pid} ({count}x)")
    for p in pairs:
        pid = p["pair_id"] or "<no id>"
        if p["label"] not in LABELS:
            errors.append(f"{pid}: invalid label {p['label']!r}")
        if p["marker_type"] not in MARKERS:
            errors.append(f"{pid}: invalid marker {p['marker_type']!r}")
        if not p["old_memory"] or not p["new_memory"]:
            errors.append(f"{pid}: empty memory text")
        elif normalize(p["old_memory"]) == normalize(p["new_memory"]):
            errors.append(f"{pid}: old and new memory are identical")
        if p["label"] == "updated" and p["marker_type"] == "none":
            errors.append(f"{pid}: updated pair needs marker explicit or implicit")
        if p["source"] == "dnli_adapted" and not p["dnli_ref"]:
            errors.append(f"{pid}: DNLI pair without dnli_ref")
    texts = Counter(
        (normalize(p["old_memory"]), normalize(p["new_memory"])) for p in pairs
    )
    for (old, new), count in texts.items():
        if count > 1:
            errors.append(f"Repeated pair text ({count}x): {old!r} -> {new!r}")
    return errors


# --------------------------------------------------------------- diagnostics


def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()


def near_duplicates(pairs, reference_texts):
    found = []
    keyed = [
        (p["pair_id"], normalize(p["old_memory"] + " || " + p["new_memory"]))
        for p in pairs
    ]
    for i, (pid_a, a) in enumerate(keyed):
        for pid_b, b in keyed[i + 1 :]:
            if similar(a, b) >= NEAR_DUPLICATE:
                found.append(f"{pid_a} ~ {pid_b}")
    sentences = [
        (p["pair_id"], normalize(t))
        for p in pairs
        for t in (p["old_memory"], p["new_memory"])
    ]
    for pid, text in sentences:
        for ref in reference_texts:
            if text == ref or similar(text, ref) >= NEAR_DUPLICATE:
                found.append(f"{pid} ~ reference: {ref!r}")
                break
    return found


def cue_words(pairs, minimum=5, share=0.8):
    by_word = defaultdict(Counter)
    for p in pairs:
        for word in set(re.findall(r"[a-z']+", p["new_memory"].casefold())):
            by_word[word][p["label"]] += 1
    flagged = []
    for word, counts in by_word.items():
        total = sum(counts.values())
        label, top = counts.most_common(1)[0]
        if total >= minimum and top / total >= share:
            flagged.append((word, label, top, total))
    return sorted(flagged, key=lambda item: -item[3])


def report(pairs, reference_texts):
    print("=== V2 CORPUS PROGRESS ===")
    by_label = Counter(p["label"] for p in pairs)
    by_source = Counter(p["source"] for p in pairs)
    for label in LABELS:
        sources = Counter(p["source"] for p in pairs if p["label"] == label)
        print(
            f"{label:14} {by_label[label]:3}/{TARGET_PER_LABEL}"
            f"   hand {sources['hand_written']:3}   dnli {sources['dnli_adapted']:3}"
        )
    for source in SOURCES:
        print(f"{source:14} {by_source[source]:3}/{TARGET_PER_SOURCE}")

    upd = Counter(p["marker_type"] for p in pairs if p["label"] == "updated")
    contr_temporal = sum(
        1
        for p in pairs
        if p["label"] == "contradictory" and TEMPORAL.search(p["new_memory"])
    )
    print(
        f"updated explicit {upd['explicit']}/{TARGET_UPDATED_EXPLICIT}"
        f"   implicit {upd['implicit']}/{TARGET_UPDATED_IMPLICIT}"
    )
    print(
        f"contradictory with temporal word {contr_temporal}/{TARGET_CONTRADICTORY_TEMPORAL}"
    )

    print("\nMean new-memory length (words) and temporal-word rate by label:")
    for label in LABELS:
        rows = [p for p in pairs if p["label"] == label]
        if rows:
            length = sum(len(p["new_memory"].split()) for p in rows) / len(rows)
            temporal = sum(bool(TEMPORAL.search(p["new_memory"])) for p in rows) / len(
                rows
            )
            print(f"  {label:14} {length:5.1f} words   temporal {temporal:5.0%}")

    flagged = cue_words(pairs)
    print("\nPossible class cue words (>=80% of uses in one label):")
    for word, label, top, total in flagged[:20] or [("none", "-", 0, 0)]:
        print(f"  {word!r:16} {label:14} {top}/{total}")

    duplicates = near_duplicates(pairs, reference_texts)
    print(f"\nNear-duplicates (similarity >= {NEAR_DUPLICATE}): {len(duplicates)}")
    for item in duplicates[:30]:
        print("  " + item)


# ----------------------------------------------------------- split / write


def assign_timestamps(pairs, rng):
    start = datetime(2025, 1, 6, tzinfo=UTC)
    for p in pairs:
        old = start + timedelta(days=rng.randint(0, 420), hours=rng.randint(8, 20))
        new = old + timedelta(days=rng.randint(7, 300), hours=rng.randint(0, 6))
        p["old_timestamp"] = old.isoformat()
        p["new_timestamp"] = new.isoformat()


def split(pairs, rng):
    for label in LABELS:
        rows = [p for p in pairs if p["label"] == label]
        strata = defaultdict(list)
        for p in rows:
            strata[(p["marker_type"], p["source"])].append(p)
        quotas = {k: len(v) * DEV_PER_LABEL / len(rows) for k, v in strata.items()}
        dev = {k: int(q) for k, q in quotas.items()}
        remaining = DEV_PER_LABEL - sum(dev.values())
        for k in sorted(quotas, key=lambda k: quotas[k] - dev[k], reverse=True)[
            :remaining
        ]:
            dev[k] += 1
        for key in sorted(strata):
            members = sorted(strata[key], key=lambda p: p["pair_id"])
            rng.shuffle(members)
            for i, p in enumerate(members):
                p["split"] = "development" if i < dev[key] else "heldout"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({f: row.get(f, "") for f in fields})


def write(pairs, inputs, rng):
    OUT.mkdir(parents=True, exist_ok=False)
    for i, p in enumerate(sorted(pairs, key=lambda p: p["pair_id"]), start=1):
        p["persona_id"] = f"v2p{i:03d}"
    assign_timestamps(pairs, rng)
    split(pairs, rng)

    corpus = sorted(pairs, key=lambda p: (p["split"], p["label"], p["pair_id"]))
    write_csv(OUT / "corpus_v2.csv", corpus, FIELDS)
    write_csv(
        OUT / "development_v2.csv",
        [p for p in corpus if p["split"] == "development"],
        FIELDS,
    )

    heldout = [p for p in corpus if p["split"] == "heldout"]
    rng.shuffle(heldout)
    for i, p in enumerate(heldout, start=1):
        p["review_id"] = f"R{i:03d}"
        p["temporal_cue"] = "yes" if TEMPORAL.search(p["new_memory"]) else "no"
    write_csv(
        OUT / "heldout_inputs_v2.csv",
        heldout,
        ["review_id", "old_memory", "new_memory", "old_timestamp", "new_timestamp"],
    )
    write_csv(
        OUT / "heldout_gold_v2.csv",
        heldout,
        ["review_id", "label", "marker_type", "source", "temporal_cue"],
    )
    write_csv(OUT / "heldout_mapping_v2.csv", heldout, ["review_id", "pair_id"])

    counts = Counter((p["split"], p["label"]) for p in pairs)
    for label in LABELS:
        assert counts[("development", label)] == DEV_PER_LABEL
        assert counts[("heldout", label)] == HELDOUT_PER_LABEL

    manifest = {
        "name": "agent-memory-auditor corpus v2",
        "version": "0.2.0",
        "seed": SEED,
        "total_pairs": len(pairs),
        "source_distribution": dict(Counter(p["source"] for p in pairs)),
        "label_distribution": dict(Counter(p["label"] for p in pairs)),
        "split_distribution": {
            f"{s}/{lab}": n for (s, lab), n in sorted(counts.items())
        },
        "input_sha256": {str(p): sha256(p) for p in inputs},
        "file_sha256": {str(p): sha256(p) for p in sorted(OUT.glob("*.csv"))},
        "status": "built_before_heldout_evaluation",
    }
    with (OUT / "build_manifest_v2.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print(f"\nWrote {len(pairs)} pairs to {OUT}/")


# ------------------------------------------------------------------- main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hand", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--dnli", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        action="append",
        default=[],
        help="CSV/TXT whose sentences must not be reused (repeatable)",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    raw = load_hand(args.hand)
    if args.pilot:
        raw += load_hand(args.pilot)
    if args.dnli:
        raw += load_dnli(args.dnli)
    pairs = [clean(row) for row in raw]

    reference = set()
    for path in args.reference:
        rows = (
            load_csv(path)
            if path.suffix.lower() == ".csv"
            else parse_sections(read_text(path))
        )
        for row in rows:
            for key in ("old_memory", "new_memory"):
                if row.get(key):
                    reference.add(normalize(row[key]))

    errors = validate(pairs)
    report(pairs, reference)

    print(f"\nErrors: {len(errors)}")
    for error in errors:
        print("  " + error)

    if not args.write:
        return 0 if not errors else 1

    complete = all(
        sum(p["label"] == label for p in pairs) == TARGET_PER_LABEL for label in LABELS
    ) and all(
        sum(p["source"] == s for p in pairs) == TARGET_PER_SOURCE for s in SOURCES
    )
    if errors or not complete:
        raise SystemExit("Refusing to write: corpus is incomplete or has errors.")

    inputs = [p for p in (args.hand, args.pilot, args.dnli) if p]
    write(pairs, inputs, random.Random(SEED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
