"""Tests for the blind re-annotation script."""

import csv
import json

import pytest

from scripts import blind_review_v2 as blind

HAND = """=== CONSISTENT ===
HC001
Old memory: I live in Miami.
New memory: My home is in Miami.
=== NEW ===
HN001
Old memory: I have a cat.
New memory: I play the guitar.
=== UPDATED ===
HU001
Old memory: I drive a Honda.
New memory: I sold the Honda and bought a bike.
Marker: implicit
=== CONTRADICTORY ===
HX001
Old memory: I have never been to Spain.
New memory: I grew up in Madrid.
"""

ANSWERS = {
    "My home is in Miami.": ["c"],
    "I play the guitar.": ["n"],
    "I sold the Honda and bought a bike.": ["u", "e"],
    "I grew up in Madrid.": ["n"],
}


def prepared(tmp_path):
    hand = tmp_path / "hand.txt"
    hand.write_text(HAND, encoding="utf-8")
    out = tmp_path / "review"
    blind.prepare(hand, None, None, out=out)
    return out


def test_sheet_hides_labels(tmp_path):
    out = prepared(tmp_path)
    with (out / blind.SHEET).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4
    assert all(not r["blind_label"] for r in rows)
    assert "label" not in rows[0] and "pair_id" not in rows[0]
    with pytest.raises(FileExistsError):
        blind.prepare(tmp_path / "hand.txt", None, None, out=out)


def test_review_and_score(tmp_path):
    out = prepared(tmp_path)
    with (out / blind.SHEET).open(encoding="utf-8") as file:
        order = [r["new_memory"] for r in csv.DictReader(file)]
    answers = iter(a for text in order for a in ANSWERS[text])
    assert blind.review(out=out, ask=lambda _prompt: next(answers)) == 4

    report = blind.score(out=out)
    assert report["label_agreement"] == 3
    assert report["marker_agreement"] == 0
    assert report["disagreements"] == 2
    saved = json.loads((out / blind.REPORT).read_text(encoding="utf-8"))
    assert saved["pairs"] == 4


def test_kappa():
    assert blind.cohen_kappa(["new", "new"], ["new", "new"]) == 1.0
    gold = ["consistent", "new", "updated", "contradictory"]
    assert blind.cohen_kappa(gold, gold) == pytest.approx(1.0)
    assert blind.cohen_kappa(gold, ["new"] * 4) == pytest.approx(0.0)
