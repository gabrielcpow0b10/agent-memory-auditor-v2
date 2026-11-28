"""Reproduce metrics from frozen held-out predictions."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

BASE = Path("datasets/v2")
RESULTS = Path("results/v2")

GOLD = BASE / "heldout_gold_v2.csv"
FREEZE = BASE / "build_manifest_v2.json"

PREDICTIONS = RESULTS / "heldout_predictions_v2.csv"
OUTPUT = RESULTS / "metrics_v2.json"

LABELS = [
    "consistent",
    "new",
    "updated",
    "contradictory",
]

PREDICTION_HASH = "c0db1103d0302283b1d3a060cf1247458418a47770520e64446ca94118e80983"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def evaluate(gold, predictions, ids):
    expected = [gold[i]["label"] for i in ids]

    predicted = [predictions[i]["predicted"] for i in ids]

    correct = sum(a == b for a, b in zip(expected, predicted, strict=True))

    return {
        "total": len(ids),
        "correct": correct,
        "accuracy": float(accuracy_score(expected, predicted)),
        "classification_report": classification_report(
            expected,
            predicted,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            expected,
            predicted,
            labels=LABELS,
        ).tolist(),
    }


def main():
    manifest = json.loads(FREEZE.read_text())

    for filename, expected in manifest["file_sha256"].items():
        assert sha256(Path(filename)) == expected, filename

    assert sha256(PREDICTIONS) == PREDICTION_HASH

    gold_rows = load_csv(GOLD)
    prediction_rows = load_csv(PREDICTIONS)

    gold = {row["review_id"]: row for row in gold_rows}

    predictions = {row["review_id"]: row for row in prediction_rows}

    assert len(gold_rows) == len(gold) == 200
    assert len(prediction_rows) == len(predictions) == 200
    assert set(gold) == set(predictions)

    assert all(row["policy"] == "D_combined" for row in prediction_rows)

    assert all(row["predicted"] in LABELS for row in prediction_rows)

    assert all(row["label"] in LABELS for row in gold_rows)

    ids = sorted(gold)

    primary = evaluate(gold, predictions, ids)

    groups = {
        "explicit_updates": [
            i
            for i in ids
            if gold[i]["label"] == "updated" and gold[i]["marker_type"] == "explicit"
        ],
        "implicit_updates": [
            i
            for i in ids
            if gold[i]["label"] == "updated" and gold[i]["marker_type"] == "implicit"
        ],
        "temporal_distractors": [
            i
            for i in ids
            if gold[i]["label"] == "contradictory" and gold[i]["temporal_cue"] == "yes"
        ],
    }

    assert len(groups["explicit_updates"]) == 30
    assert len(groups["implicit_updates"]) == 20
    assert len(groups["temporal_distractors"]) == 9

    subgroups = {}

    for name, group in groups.items():
        correct = sum(gold[i]["label"] == predictions[i]["predicted"] for i in group)

        subgroups[name] = {
            "total": len(group),
            "correct": correct,
            "accuracy": correct / len(group),
        }

    latencies = [float(row["latency_ms"]) for row in prediction_rows]

    assert all(value >= 0 for value in latencies)

    metrics = {
        "policy": "D_combined",
        "label_order": LABELS,
        "primary_evaluation": primary,
        "temporal_subgroups": subgroups,
        "latency": {
            "mean_ms": mean(latencies),
            "median_ms": median(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
        },
        "prediction_sha256": sha256(PREDICTIONS),
        "gold_sha256": sha256(GOLD),
        "dataset_manifest_sha256": sha256(FREEZE),
    }

    if OUTPUT.exists():
        original_hash = sha256(OUTPUT)

        archived = json.loads(OUTPUT.read_text())

        assert metrics == archived, "Metrics mismatch"

        assert sha256(OUTPUT) == original_hash

        print("Archived metrics comparison: EXACT MATCH")
        print("Original file preserved: PASS")

    else:
        with OUTPUT.open("x", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
            file.write("\n")

    print("=== HELD-OUT REPRODUCIBILITY ===")
    print("Pairs:", primary["total"])
    print("Correct:", primary["correct"])
    print("Accuracy:", primary["accuracy"])

    print(
        "Macro F1:",
        primary["classification_report"]["macro avg"]["f1-score"],
    )

    print("Metrics SHA-256:", sha256(OUTPUT))
    print("HELD-OUT REPRODUCIBILITY: PASS")


if __name__ == "__main__":
    main()
