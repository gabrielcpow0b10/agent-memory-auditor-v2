# Agent Memory Auditor

### Local-first NLP for conversational memory consistency

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-114_passed-brightgreen)
![Research](https://img.shields.io/badge/research-3_RQs_completed-blue)
![Reproducibility](https://img.shields.io/badge/reproducibility-6%2F6-brightgreen)
![Agreement](https://img.shields.io/badge/Cohen's_%CE%BA-0.951-brightgreen)
![Version](https://img.shields.io/badge/version-0.2.0-informational)

## Author

**Gabriel Cruz Castro**

Florida International University

CAI 4304 — Natural Language Processing

Project author, principal researcher, dataset curator,
and annotation reviewer.

---

## Overview

Agent Memory Auditor is a local-first research prototype
designed to evaluate the consistency of conversational
agent memory.

Persistent memory introduces a fundamental challenge:
new information may confirm, extend, replace, or
contradict previously stored facts.

This project investigates how semantic retrieval,
natural language inference, and temporal reasoning
can identify these relationships without automatically
modifying stored memories.

Version 0.2.0 rebuilds the evaluation corpus following
the Stage 2 project plan: 150 pairs adapted from
Dialogue NLI and 150 hand-written pairs, with a blind
re-annotation of all 300 pairs. Code and methodology
are reused from version 0.1.

## System Architecture

![System Architecture](docs/figures/01_system_architecture.png)

The implemented NLP architecture combines:

- Sentence-BERT semantic embeddings.
- Cosine similarity and top-k retrieval.
- DeBERTa-v3 bidirectional natural language inference.
- Temporal change detection.
- Deterministic memory classification rules.
- Traceable prediction and evaluation records.

### Memory Classification

| Label | Interpretation |
|---|---|
| `consistent` | Equivalent or supported information. |
| `new` | Compatible additional information. |
| `updated` | Legitimate replacement of an earlier fact. |
| `contradictory` | Incompatible information without sufficient evidence of change. |

### Mapping Three NLI Outputs to Four Labels

| Condition / NLI output | Change signal | Label |
|---|---|---|
| Similarity ≤ τ | – | `new` |
| Entailment | – | `consistent` |
| Neutral | – | `new` |
| Contradiction | yes | `updated` |
| Contradiction | no | `contradictory` |

A change signal is an explicit marker (for example
"no longer", "moved to", "switched to") or a later
timestamp combined with a change verb such as "started".

### Example

Existing memory:

> I live in Miami.

Incoming memory:

> I no longer live in Miami. I moved to Boston.

Expected memory relationship: `updated`.

The objective is to distinguish a legitimate change
from an unresolved contradiction.

## Research Questions

| ID | Research Question |
|---|---|
| RQ1 | Semantic retrieval effectiveness and computational cost. |
| RQ2 | Temporal updates versus contradictions. |
| RQ3 | Classification and latency comparison against a local LLM judge. |

## Experimental Design

### Four-label Memory Corpus

| Source | Pairs |
|---|---:|
| Adapted from Dialogue NLI | 150 |
| Hand-written (20 pilot + 130 new) | 150 |
| Total | 300 |

| Split | consistent | new | updated | contradictory | Total |
|---|---:|---:|---:|---:|---:|
| Development | 25 | 25 | 25 | 25 | 100 |
| Held-out | 50 | 50 | 50 | 50 | 200 |
| Total | 75 | 75 | 75 | 75 | 300 |

- Updated pairs: 45 with an explicit change marker and
  30 with an implicit change.
- 15 contradictory pairs contain a temporal word without
  a real change, so that a temporal word alone is not
  treated as proof of an update.
- Dialogue NLI pairs were rewritten in the way an
  assistant stores a memory; each keeps its `dnli_ref`.
  The original Dialogue NLI sentences are not
  redistributed in this repository.
- Timestamps are assigned independently of the label.
- The held-out inputs contain no labels; gold labels
  are stored separately.

Corpus files and the build manifest with SHA-256 hashes
are in [`datasets/v2`](datasets/v2).

### Blind Re-annotation

All 300 pairs were re-labelled by the researcher with
the original labels hidden.

| Measure | Result |
|---|---:|
| Label agreement | 289 / 300 (96.3%) |
| Cohen's κ | 0.951 |
| Marker agreement on updated pairs | 61 / 71 |
| Disagreements adjudicated | 22 |
| Ambiguous pairs replaced | 1 |

Most disagreements were on the boundary between `new`
and the other labels. The sheet, answer key, report and
adjudication decisions are in
[`datasets/review`](datasets/review). The answer key was
committed before the review started.

### Resolving Ambiguous Examples

**Criterion.** Each of the 22 disagreements was decided
with the label definitions and the fixed decision order
of the [annotation guide](docs/annotation_guide.md).
Every decision has a written reason in
[`blind_review_adjudication_v2.csv`](datasets/review/blind_review_adjudication_v2.csv),
for example *"Paraphrase of the same fact (guide:
consistent)"*.

**Outcome.** 21 pairs kept their original label because
the guide resolved them. One pair (`R055`, "I consider
myself very smart." → "I get straight A's.") still
allowed two readings, so it was replaced by a new
Dialogue NLI pair, as the Stage 2 plan specified.

**No test-set bias.** All labels were final before any
model produced a prediction on the v2 corpus:

| Step | Commit |
|---|---|
| Blind re-annotation completed | `3f0e68d` |
| 22 disagreements adjudicated, 1 pair replaced | `3be67ed` |
| Development / held-out split built | `c74d658` |
| NLP policy frozen on development | `0b63d6b` |
| LLM judge frozen on development | `e0b4096` |
| First held-out inference | `2fc7554` |

No held-out label was changed after any model output
was seen.

**Independence.** The re-annotation and the
adjudication were both done by the researcher, so κ
measures consistency, not independent agreement. An
independent second annotator remains future work.

### Frozen Before Evaluation

| Decision | Basis | File |
|---|---|---|
| NLP policy: `D_combined` (τ = 0.25, bidirectional consensus) | Most correct development pairs (73 / 100), rule declared before selection | [policy freeze](docs/policy_freeze_v2.json) |
| Local LLM: Qwen3 8B Q4_K_M, prompt unchanged from v0.1 | Development: 88 / 100 | [RQ3 freeze](docs/rq3_freeze_v2.json) |

Both freezes were committed before any held-out
inference. The held-out set was used once.

### Model Versions

| Component | Model | Exact version |
|---|---|---|
| Retrieval | `sentence-transformers/all-MiniLM-L6-v2` | revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| NLI | `cross-encoder/nli-deberta-v3-base` | revision `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` |
| Local LLM judge | `qwen3:8b-q4_K_M` (Ollama 0.40.16) | digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` |

Library versions: Python 3.12.16, sentence-transformers
5.7.0, transformers 5.24.1, torch 2.15.0. The
records are in [model revisions](docs/model_revisions_v2.json)
and the [RQ3 freeze](docs/rq3_freeze_v2.json).

### Dialogue NLI Retrieval Benchmark

RQ1 uses a separate experimental design constructed
from Dialogue NLI and does not depend on the corpus.

- 60 source cases.
- 540 controlled memory histories.
- 2,160 method evaluations.
- History sizes: 20, 50, and 100 memories.
- Target positions: old, middle, and recent.
- Semantic retrieval: top-k = 5.

## Research Results

### RQ1 — Semantic Retrieval

| Method | Macro F1 | Conflict retrieval recall | Mean latency |
|---|---:|---:|---:|
| Recency | 0.3021 | 33.33% | 171.84 ms |
| Exhaustive | 0.1767 | 100.00% | 1,931.90 ms |
| Semantic | 0.3876 | 60.00% | 197.00 ms |
| Oracle | 0.6827 | 100.00% | 34.91 ms |

![Retrieval Performance](docs/figures/02_rq1_retrieval_performance.png)

Semantic retrieval reduced NLI pair comparisons
by 91.18% relative to exhaustive retrieval.

Mean processing latency was approximately
9.81 times lower.

However, semantic retrieval did not achieve
oracle-level recall.

![Retrieval Scalability](docs/figures/03_rq1_scalability.png)

Retrieval effectiveness decreased as memory
history size increased.

### RQ2 — Temporal Reasoning

| Policy | Accuracy | Macro F1 | McNemar p vs pipeline |
|---|---:|---:|---:|
| NLP Pipeline | 75.00% | 0.7157 | – |
| Most Recent Wins | 63.00% | 0.5560 | 0.0049 |
| Never Update | 69.50% | 0.6052 | 0.0034 |

![Temporal Policies](docs/figures/04_rq2_temporal_policies.png)

The temporal policy outperformed both simple rules,
and both paired McNemar comparisons were significant
at the 0.05 level.

Temporal rule coverage remains the main weakness:
the rules detected a change signal in only 14 of the
50 held-out updates.

### RQ3 — Local LLM Comparison

The NLP pipeline was compared with Qwen3 8B using
the same 200 held-out memory pairs.

| Metric | NLP Pipeline | Qwen3 8B |
|---|---:|---:|
| Accuracy | 75.00% | 83.50% |
| Macro F1 | 0.7157 | 0.8405 |
| Macro F1 95% CI | [0.660, 0.768] | [0.791, 0.887] |
| Updated recall | 24.00% | 92.00% |
| Contradictory recall | 92.00% | 68.00% |
| Mean latency | 43.51 ms | 1,000.12 ms |

![Per-class Recall](docs/figures/05_rq3_class_recall.png)

Qwen3 achieved an 8.5 percentage-point accuracy
improvement.

The NLP pipeline processed memory pairs approximately
23 times faster under the recorded configuration.

### Classification Error Analysis

![Confusion Matrices](docs/figures/06_rq3_confusion_matrices.png)

The two systems fail in opposite directions.

The NLP pipeline correctly identified 46 of 50
contradictions but only 12 of 50 legitimate updates.
Of its 50 errors, 38 were missed updates.

Qwen3 correctly identified 46 of 50 updates but
classified 16 genuine contradictions as updates.

| Subgroup (held-out) | Pairs | NLP Pipeline | Qwen3 8B |
|---|---:|---:|---:|
| Explicit updates | 30 | 10 | 29 |
| Implicit updates | 20 | 2 | 17 |
| Contradictions with a temporal word | 9 | 8 | 6 |
| Hand-written pairs | 100 | 75 | 97 |
| Dialogue NLI pairs | 100 | 75 | 70 |

### Accuracy and Latency

![Accuracy Latency Tradeoff](docs/figures/07_accuracy_latency_tradeoff.png)

Both systems were evaluated on an Apple M4 system.

The NLP pipeline used CPU inference, while Qwen3
was observed using GPU acceleration through Ollama.

Latency comparisons therefore describe the measured
system configurations, not identical accelerator
conditions.

### Statistical Evaluation

![Statistical Confidence Intervals](docs/figures/08_statistical_confidence_intervals.png)

For RQ3:

- Macro-F1 improvement: 0.1248.
- Paired 95% confidence interval: [0.0563, 0.1923].
- McNemar p-value: 0.0498.

The macro-F1 interval excludes zero, but the McNemar
result is close to the 0.05 threshold, so the advantage
of the local LLM on this corpus should be read as
moderate.

## Key Findings

- An interpretable NLP pipeline audits memory pairs at
  0.716 macro-F1 in 43.5 ms per pair.
- It beats both simple temporal rules (RQ2), but its
  change rules detect only 14 of 50 updates.
- Semantic retrieval needs 91% fewer NLI comparisons
  than exhaustive retrieval, at 60% conflict recall
  (RQ1).
- Qwen3 8B reaches 0.841 macro-F1 but is about 23 times
  slower and labels 16 contradictions as updates; its
  advantage comes from the hand-written pairs (RQ3).

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Semantic retrieval | Sentence-BERT / MiniLM |
| NLI | DeBERTa-v3 |
| Numerical computation | NumPy |
| Evaluation | scikit-learn |
| Statistical analysis | SciPy and NumPy |
| Local LLM | Qwen3 8B Q4_K_M |
| LLM runtime | Ollama |
| Visualization | Matplotlib |
| Testing | Pytest |
| Code quality | Ruff |

## Repository Structure

```text
agent-memory-auditor-v2/
├── configs/       # Frozen LLM prompt
├── datasets/      # Corpus sources, blind review and v2 splits
├── docs/          # Annotation guide, freezes and figures
├── examples/      # Demonstration scripts
├── results/       # Archived experimental results
├── scripts/       # Corpus, evaluation and reproducibility tools
├── src/           # Core NLP implementation
├── tests/         # Automated tests
├── pyproject.toml
└── README.md
```

## Installation

The recorded research environment used Python 3.12.16.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,retrieval]"
python -m pytest -q
```

Run the semantic retrieval demonstration:

```bash
python examples/semantic_retrieval_demo.py
```

The quickstart may download model weights on first use.

The exact research model revisions and recorded
package versions are available in
[model revisions](docs/model_revisions_v2.json).

## Reproducibility

The repository preserves:

- Corpus build manifest with SHA-256 hashes.
- Blind review sheet, answer key and adjudication.
- Model revision identifiers.
- Frozen classification policy.
- Frozen local LLM configuration.
- Archived prediction records.
- Statistical evaluation scripts.
- SHA-256 integrity checks.

### Corpus

The development and held-out splits can be rebuilt
from the committed sources; the output is identical
to the archived files:

```bash
python scripts/build_corpus_v2.py \
  --hand datasets/corpus/hand_pairs_v2.txt \
  --pilot datasets/pilot/annotation_pilot_v0_1.csv \
  --dnli datasets/corpus/dnli_adapted_v2.csv
```

Add `--write` in an empty checkout to regenerate
`datasets/v2`.

### Dialogue NLI Preparation

RQ1 reproducibility requires the original Dialogue NLI
archive in the local cache.

Download the verified archive:

```bash
mkdir -p ~/.cache/agent-memory-auditor/dnli

curl -fL \
  'https://huggingface.co/datasets/xksteven/dialogue_nli/resolve/34a0a573de2e33685141b3506438b1670b5659f4/dnli.zip' \
  -o ~/.cache/agent-memory-auditor/dnli/dialogue_nli.zip
```

The preparation script verifies the archive SHA-256
before constructing the controlled experimental design.

```bash
python -m scripts.prepare_rq1
```

Skip preparation if the verified design already exists.

### Statistical Reproduction

With the recorded dependencies and verified RQ1
design available, execute:

```bash
python -m scripts.verify_reproducibility
```

Expected results in the recorded research environment:

```text
Reproduced analyses: 6
Original results preserved: PASS
New model inference: NONE
FULL REPRODUCIBILITY AUDIT: PASS
```

All six statistical outputs were reproduced
byte-for-byte in an isolated temporary workspace.

This verifies statistical reproducibility from archived
predictions, rather than cross-platform inference
reproducibility.

### Scientific Figures

```bash
python -m pip install -r docs/requirements-viz.txt
python -m scripts.generate_figures
```

All figures are generated directly from archived
experimental metrics and exported as PNG and SVG.

## Quality Assurance

```bash
python -m ruff check src tests examples scripts
python -m pytest -q
```

Research milestone:

| Quality Control | Result |
|---|---|
| Automated tests | 114 passed |
| Statistical analyses reproduced | 6/6 |
| Byte-identical statistical outputs | 6/6 |
| Corpus split rebuilt byte-identical | Yes |
| Scientific figures | 8 |
| Archived result integrity | Verified |

## Research Documentation

- [Annotation guide](docs/annotation_guide.md)
- [Corpus build manifest](datasets/v2/build_manifest_v2.json)
- [Blind review report](datasets/review/blind_review_report_v2.json)
- [Adjudication decisions](datasets/review/blind_review_adjudication_v2.csv)
- [Frozen NLP policy](docs/policy_freeze_v2.json)
- [Model revisions](docs/model_revisions_v2.json)
- [Frozen LLM configuration](docs/rq3_freeze_v2.json)
- [Scientific figure manifest](docs/figures/manifest_v2.json)

## Deviations from the Stage 2 Plan

- **Agreement.** Agreement was measured by blind
  re-annotation of all 300 pairs on the same day
  (κ = 0.951) instead of 60 pairs after one week.
  The short gap may inflate κ.
- **Split.** The split is stratified by label, marker
  type and source, not by persona and topic. Four short
  sentences (for example "I live in Miami.") appear in
  both splits.
- **Final policy.** The Stage 2 mapping treats a pair as
  a contradiction if either NLI direction exceeds the
  threshold. The policy selected on development
  (`D_combined`) requires both directions and uses
  τ = 0.25.
- **Temporal classifier.** The plan foresaw a small
  trained classifier if the temporal rules were not
  sufficient. The rules were not sufficient (14 of 50
  updates detected), but the classifier was not trained.
  It remains future work.
- **RQ1 expectation.** Semantic retrieval did not reach
  a recall close to the oracle.

## Known Limitations

- Small corpus with synthetic and adapted memories.
- One annotator; re-annotation and adjudication were
  both done by the researcher, so agreement is
  intra-annotator.
- Lexical cue words remain unevenly distributed across
  labels (reported by the corpus validator).
- Qwen3 performs much better on hand-written pairs
  (97 / 100) than on Dialogue NLI pairs (70 / 100).
- Limited temporal rule coverage.
- Retrieval recall degradation for larger histories.
- Different inference acceleration configurations.
- English only; limited evidence of real-world
  generalization.

## Privacy and Safety

The prototype performs read-only memory auditing.

It does not automatically overwrite, delete, or
replace existing memories.

The corpus contains only invented personal data.
The recorded experiments were conducted locally.

## Future Work

The results motivate further investigation of:

- A trained temporal change classifier.
- Hybrid NLP and local LLM architectures.
- Selective LLM escalation for pairs the pipeline
  marks as conflicts.
- Larger and independently annotated datasets.
- Persona- and topic-disjoint evaluation splits.
- Real-world conversational memory evaluation.

These extensions have not yet been experimentally
validated.

## Project Status

Version 0.2.0 — Research prototype.

All three research questions have been evaluated on
the rebuilt corpus. Experimental results, statistical
analyses, and reproducibility tools are available.

Developed for CAI 4304 — Natural Language Processing,
Florida International University, Fall 2026.

## License

The original project code is licensed under the
[MIT License](LICENSE).

Dataset and third-party resource conditions are
described in [NOTICE.md](NOTICE.md).
