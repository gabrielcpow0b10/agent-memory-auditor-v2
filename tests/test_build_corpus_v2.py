"""Tests for the v2 corpus builder."""

import csv
import json

import pytest

from scripts import build_corpus_v2 as build

LABELS = build.LABELS
CODE = {"consistent": "C", "new": "N", "updated": "U", "contradictory": "X"}


def hand_text(n_per_label, prefix="H"):
    lines = ["MY PAIRS", ""]
    for label in LABELS:
        lines.append(f"=== {label.upper()} ({n_per_label}) ===")
        for i in range(n_per_label):
            marker = (
                ("explicit" if i % 5 < 3 else "implicit")
                if label == "updated"
                else "none"
            )
            lines += [
                f"{prefix}{CODE[label]}{i:03d}",
                f"Old memory: {prefix} {label} old fact number {i} about topic {i * 7}.",
                f"New memory: {prefix} {label} new statement {i} regarding item {i * 11}.",
                f"Marker: {marker}",
                "",
            ]
    return "\n".join(lines)


def dnli_rows(n_per_label):
    rows = []
    for label in LABELS:
        for i in range(n_per_label):
            marker = (
                ("explicit" if i % 5 < 3 else "implicit")
                if label == "updated"
                else "none"
            )
            rows.append(
                {
                    "dnli_ref": f"dnli_train_{label}_{i}",
                    "old_memory": f"D {label} adapted old {i} sentence {i * 3}.",
                    "new_memory": f"D {label} adapted new {i} sentence {i * 5}.",
                    "label": label,
                    "marker_type": marker,
                    "keep": "yes",
                }
            )
    rows.append(
        {
            "dnli_ref": "skip",
            "old_memory": "a",
            "new_memory": "b",
            "label": "new",
            "marker_type": "none",
            "keep": "",
        }
    )
    return rows


def write_dnli(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_parse_sections_reads_labels_markers_and_skips_title():
    pairs = build.parse_sections(hand_text(2))
    assert len(pairs) == 8
    assert pairs[0]["label"] == "consistent"
    assert pairs[-1]["label"] == "contradictory"
    assert {p["marker_type"] for p in pairs if p["label"] == "updated"} <= {
        "explicit",
        "implicit",
    }


def test_parse_sections_rejects_garbage():
    with pytest.raises(ValueError):
        build.parse_sections("=== NEW ===\nthis line has spaces and no colon\n")


def test_validate_flags_updated_without_marker_and_duplicates():
    rows = [
        {
            "pair_id": "A",
            "old_memory": "x",
            "new_memory": "y",
            "label": "updated",
            "source": "hand_written",
        },
        {
            "pair_id": "A",
            "old_memory": "x",
            "new_memory": "y",
            "label": "new",
            "source": "hand_written",
        },
    ]
    errors = build.validate([build.clean(r) for r in rows])
    assert any("needs marker" in e for e in errors)
    assert any("Duplicate pair_id" in e for e in errors)
    assert any("Repeated pair text" in e for e in errors)


def test_reference_overlap_is_reported():
    pairs = [
        build.clean(
            {
                "pair_id": "A",
                "old_memory": "I live in Miami.",
                "new_memory": "I reside in Miami.",
                "label": "consistent",
                "source": "hand_written",
            }
        )
    ]
    found = build.near_duplicates(pairs, {build.normalize("I live in Miami.")})
    assert found


def test_validation_only_does_not_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hand.txt").write_text(hand_text(3))
    assert build.main(["--hand", "hand.txt"]) == 0
    assert not (tmp_path / "datasets").exists()


def test_write_refuses_incomplete_corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hand.txt").write_text(hand_text(3))
    with pytest.raises(SystemExit):
        build.main(["--hand", "hand.txt", "--write"])


def test_full_build_produces_balanced_blind_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hand.txt").write_text(
        hand_text(37) + "\n" + "=== NEW ===\n"
        "HX1\nOld memory: extra one.\nNew memory: extra two.\n"
        "=== CONSISTENT ===\n"
        "HX2\nOld memory: extra three.\nNew memory: extra four.\n"
    )
    rows = dnli_rows(37)
    rows += [
        {
            "dnli_ref": "u_extra",
            "old_memory": "D extra old u.",
            "new_memory": "D extra new u.",
            "label": "updated",
            "marker_type": "explicit",
            "keep": "yes",
        },
        {
            "dnli_ref": "x_extra",
            "old_memory": "D extra old x.",
            "new_memory": "D extra new x.",
            "label": "contradictory",
            "marker_type": "none",
            "keep": "yes",
        },
    ]
    write_dnli(tmp_path / "dnli.csv", rows)

    assert build.main(["--hand", "hand.txt", "--dnli", "dnli.csv", "--write"]) == 0

    out = tmp_path / "datasets/v2"
    corpus = list(csv.DictReader((out / "corpus_v2.csv").open()))
    assert len(corpus) == 300
    for label in LABELS:
        assert (
            sum(r["label"] == label and r["split"] == "development" for r in corpus)
            == 25
        )
        assert (
            sum(r["label"] == label and r["split"] == "heldout" for r in corpus) == 50
        )

    inputs = list(csv.DictReader((out / "heldout_inputs_v2.csv").open()))
    assert len(inputs) == 200
    assert {r["review_id"] for r in inputs} == {f"R{i:03d}" for i in range(1, 201)}
    gold = list(csv.DictReader((out / "heldout_gold_v2.csv").open()))
    assert {r["temporal_cue"] for r in gold} <= {"yes", "no"}
    assert "label" not in inputs[0] and "pair_id" not in inputs[0]
    assert all(r["new_timestamp"] > r["old_timestamp"] for r in corpus)
    assert (
        len({(r["old_timestamp"][:10], r["new_timestamp"][:10]) for r in corpus}) > 100
    )

    manifest = json.loads((out / "build_manifest_v2.json").read_text())
    assert manifest["source_distribution"] == {"hand_written": 150, "dnli_adapted": 150}
    for name, digest in manifest["file_sha256"].items():
        assert build.sha256(tmp_path / name) == digest

    with pytest.raises(FileExistsError):
        build.main(["--hand", "hand.txt", "--dnli", "dnli.csv", "--write"])
