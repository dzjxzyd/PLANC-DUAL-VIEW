# Plan C: one peptide encoder, two ways of writing a residue (letter / SMILES fragment)

Specification: `spec/peptide-lm-plan-c-dual-view.md` (version 2) and, for everything about evaluation, `spec/peptide-lm-v3-eval.md`.
Runs on a rented L40 (`scripts/r.sh '<command>'`); there everything is in `/workspace/planc`. This folder is the durable copy.

| folder | content |
|---|---|
| `code/` | the attachments of the plan (first commit = as received) plus `prep_natural.py`, `compile_corpus.py`, `fastdata.py`, `fastmodel.py`, `train_c.py`, `test_fast.py`, `diag_eval.py`, `check_official.py`, `check_alignment.py`, `overlap.py`, `summary.py` |
| `configs/` | one file per pretraining run of P1, written by `scripts/make_configs.py all\|nomethyl` |
| `scripts/` | `setup_hf.sh`, `get_wheels.sh`, `env.sh` (environment), `sync.sh` (code to the box), `checks.sh` (alignment checks), `p1.py` (scheduler), `pull.sh` (results back to Sonic) |
| `results/` | **`P1_report.md` (start here: outcome of P1 and the open decision)**, `summary.md` (criteria G1-G6 and all tables), `diag_extra/` (exploratory checks made after P1: `e3_explain.py`, `e4_neighbour.py`, `noise.py`; `overlap_modified.py`), `pepbench_long.csv`, `pepbench_tables.md`, `align/`, `diag/`, `data_reports/`, `deviations.md` |

Order: `setup_hf.sh`, `get_wheels.sh`, data (`prep_natural.py`, `extra_sources.py`, `make_corpus.py`, `compile_corpus.py`), `code/test_dual_view.py`, `code/test_fast.py`, `checks.sh`,
`p1.py`. An interrupted `p1.py` continues when it is started again. It stops after the small-scale comparison; the full-scale training (P2) needs the user's approval.

State 2026-12-29: P1 finished (G1, G2, G3 passed; G4, G5, G6 failed), P2 not started. Checkpoints in `/scratch/duz/PLANC-DUAL/runs`, the exact training data in `/scratch/duz/PLANC-DUAL/data`.
