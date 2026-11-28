"""Blind re-annotation of the v2 corpus (labels hidden during review).

Three steps, run from the repository root:

    prepare  Shuffle all 300 pairs and write a review sheet that contains
             only the memory texts, plus a separate answer key.
    review   Label each pair interactively. Only OLD and NEW are shown;
             progress is saved after every answer, so it can be resumed.
    score    Compare the blind labels with the original labels: percent
             agreement, Cohen's kappa, confusion matrix and the list of
             disagreements to adjudicate.

Example::

    python scripts/blind_review_v2.py prepare \
        --hand datasets/corpus/hand_pairs_v2.txt \
        --pilot datasets/pilot/annotation_pilot_v0_1.csv \
        --dnli datasets/corpus/dnli_adapted_v2.csv
    python scripts/blind_review_v2.py review
    python scripts/blind_review_v2.py score

Do not open the answer key until the review is finished.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

try:
    from scripts import build_corpus_v2 as build
except ImportError:  # executed as `python scripts/blind_review_v2.py`
    import build_corpus_v2 as build

SEED = 4305
OUT = Path("datasets/review")
SHEET = "blind_review_v2.csv"
KEY = "blind_review_key_v2.csv"
REPORT = "blind_review_report_v2.json"
DISAGREEMENTS = "blind_review_disagreements_v2.csv"

SHEET_FIELDS = [
    "review_id",
    "old_memory",
    "new_memory",
    "blind_label",
    "blind_marker",
    "note",
]
KEY_FIELDS = ["review_id", "pair_id", "source", "label", "marker_type"]

LABEL_KEYS = {"c": "consistent", "n": "new", "u": "updated", "x": "contradictory"}
MARKER_KEYS = {"e": "explicit", "i": "implicit"}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_rows(path, rows, fields):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


# ---------------------------------------------------------------- prepare


def prepare(hand, pilot, dnli, out=OUT):
    raw = build.load_hand(hand)
    if pilot:
        raw += build.load_hand(pilot)
    if dnli:
        raw += build.load_dnli(dnli)
    pairs = [build.clean(row) for row in raw]
    errors = build.validate(pairs)
    if errors:
        raise SystemExit("Fix the corpus first:\n  " + "\n  ".join(errors))

    random.Random(SEED).shuffle(pairs)
    out.mkdir(parents=True, exist_ok=True)
    sheet, key = [], []
    for i, p in enumerate(pairs, 1):
        rid = f"R{i:03d}"
        sheet.append(
            {
                "review_id": rid,
                "old_memory": p["old_memory"],
                "new_memory": p["new_memory"],
                "blind_label": "",
                "blind_marker": "",
                "note": "",
            }
        )
        key.append(
            {
                "review_id": rid,
                "pair_id": p["pair_id"],
                "source": p["source"],
                "label": p["label"],
                "marker_type": p["marker_type"],
            }
        )
    for name, rows, fields in ((SHEET, sheet, SHEET_FIELDS), (KEY, key, KEY_FIELDS)):
        with (out / name).open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(sheet)} pairs to {out / SHEET} and the key to {out / KEY}.")
    return len(sheet)


# ----------------------------------------------------------------- review


def review(out=OUT, ask=input):
    path = out / SHEET
    rows = read_rows(path)
    pending = [r for r in rows if not r["blind_label"]]
    print(
        f"{len(rows) - len(pending)}/{len(rows)} done. Keys: c=consistent "
        "n=new u=updated x=contradictory | f=flag s=skip q=quit"
    )
    for row in pending:
        print("\n" + "=" * 60)
        print(row["review_id"])
        print("OLD:", row["old_memory"])
        print("NEW:", row["new_memory"])
        try:
            choice = ask("label> ").strip().lower()
        except EOFError:
            break
        if choice == "q":
            break
        if choice == "s":
            continue
        if choice == "f":
            row["note"] = ask("why is it ambiguous? ").strip()
            choice = ask("best label anyway (c/n/u/x)> ").strip().lower()
        if choice not in LABEL_KEYS:
            print("Unknown key; skipped.")
            continue
        row["blind_label"] = LABEL_KEYS[choice]
        marker = "none"
        if row["blind_label"] == "updated":
            while marker not in MARKER_KEYS.values():
                marker = MARKER_KEYS.get(
                    ask("marker e=explicit i=implicit> ").strip().lower(), ""
                )
        row["blind_marker"] = marker
        save_rows(path, rows, SHEET_FIELDS)
        done = sum(1 for r in rows if r["blind_label"])
        print(f"saved ({done}/{len(rows)})")
    done = sum(1 for r in rows if r["blind_label"])
    print(f"\nProgress: {done}/{len(rows)} labelled. Saved in {path}")
    return done


# ------------------------------------------------------------------ score


def cohen_kappa(a, b, labels=build.LABELS):
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in labels) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score(out=OUT):
    sheet = {r["review_id"]: r for r in read_rows(out / SHEET)}
    key = {r["review_id"]: r for r in read_rows(out / KEY)}
    missing = [rid for rid, r in sheet.items() if not r["blind_label"]]
    if missing:
        raise SystemExit(
            f"{len(missing)} pairs are still unlabelled; finish the review first."
        )

    ids = sorted(key)
    gold = [key[i]["label"] for i in ids]
    blind = [sheet[i]["blind_label"] for i in ids]
    agree = sum(g == b for g, b in zip(gold, blind, strict=True))
    kappa = cohen_kappa(gold, blind)
    confusion = {g: {b: 0 for b in build.LABELS} for g in build.LABELS}
    for g, b in zip(gold, blind, strict=True):
        confusion[g][b] += 1
    both_updated = [
        i for i in ids if key[i]["label"] == sheet[i]["blind_label"] == "updated"
    ]
    marker_agree = sum(
        key[i]["marker_type"] == sheet[i]["blind_marker"] for i in both_updated
    )

    disagreements = [
        {
            "review_id": i,
            "pair_id": key[i]["pair_id"],
            "source": key[i]["source"],
            "old_memory": sheet[i]["old_memory"],
            "new_memory": sheet[i]["new_memory"],
            "original_label": key[i]["label"],
            "blind_label": sheet[i]["blind_label"],
            "original_marker": key[i]["marker_type"],
            "blind_marker": sheet[i]["blind_marker"],
            "note": sheet[i]["note"],
            "final_label": "",
            "final_marker": "",
            "decision_reason": "",
        }
        for i in ids
        if key[i]["label"] != sheet[i]["blind_label"]
        or key[i]["marker_type"] != sheet[i]["blind_marker"]
    ]
    report = {
        "description": "Intra-annotator blind re-annotation: the same researcher "
        "re-labelled every pair with the original labels hidden.",
        "pairs": len(ids),
        "label_agreement": agree,
        "label_agreement_rate": round(agree / len(ids), 4),
        "cohen_kappa": round(kappa, 4),
        "confusion_original_rows_blind_columns": confusion,
        "updated_pairs_both": len(both_updated),
        "marker_agreement": marker_agree,
        "flagged": sum(1 for r in sheet.values() if r["note"]),
        "disagreements": len(disagreements),
    }
    (out / REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = list(disagreements[0]) if disagreements else ["review_id"]
    save_rows(out / DISAGREEMENTS, disagreements, fields)

    print(f"Label agreement: {agree}/{len(ids)} ({agree / len(ids):.1%})")
    print(f"Cohen's kappa:   {kappa:.3f}")
    print(f"Marker agreement on updated pairs: {marker_agree}/{len(both_updated)}")
    print("Confusion (rows = original, columns = blind):")
    print(" " * 15 + "".join(f"{b[:6]:>8}" for b in build.LABELS))
    for g in build.LABELS:
        print(f"{g:15}" + "".join(f"{confusion[g][b]:8}" for b in build.LABELS))
    print(
        f"\nDisagreements to adjudicate: {len(disagreements)} -> {out / DISAGREEMENTS}"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--hand", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--dnli", type=Path)
    sub.add_parser("review")
    sub.add_parser("score")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.hand, args.pilot, args.dnli)
    elif args.command == "review":
        review()
    else:
        score()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
