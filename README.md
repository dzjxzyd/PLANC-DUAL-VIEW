# Plan C: one peptide encoder, two ways of writing a residue (letter / SMILES fragment)

Specification: `spec/peptide-lm-plan-c-dual-view.md` (version 2) and, for everything about evaluation, `spec/peptide-lm-v3-eval.md`.
Runs on a rented L40 (`scripts/r.sh '<command>'`); there everything is in `/workspace/planc`. This folder is the durable copy.

| folder | content |
|---|---|
| `code/` | the attachments of the plan (first commit = as received) plus the data pipeline and training (`prep_natural.py`, `prep_full.py`, `compile_corpus.py`, `fastdata.py`, `fastmodel.py`, `chem_input.py`, `train_c.py`), tests (`test_*.py`), evaluation (`pepbench_eval.py`, `diag_eval.py`), checks (`check_official.py`, `check_alignment.py`, `overlap*.py`), reports (`summary.py` P1, `summary_b.py` P1b, `summary_p2.py` P2) and exploratory scripts (`e3_*.py`, `e4_neighbour.py`, `noise.py`, `forest_ref.py`) |
| `configs/` | one file per pretraining run: `scripts/make_configs.py all\|nomethyl` (P1), `make_configs_b.py` (P1b), `make_configs_p2.py` (P2, `*_full_s0.json`) |
| `scripts/` | `setup_hf.sh`, `get_wheels.sh`, `env.sh` (environment), `sync.sh` / `sync_p2.sh` (code to the box), `checks.sh` (alignment checks), schedulers `p1.py`, `p1b.py`, `p2.py` with `start_*.sh`, `watch*.sh`, `pull.sh` (results back to Sonic) |
| `results/` | reports, plans and tables, see below |

| round | plan and criteria, written before the runs | report | tables |
|---|---|---|---|
| P1, small-scale comparison of A0-A5 | the specification, sections 8 and 9 | `results/P1_report.md` | `results/summary.md` |
| P1b, chemistry numbers as input (A6, A7), more seeds for A1, A2, A4 | `results/P1b_plan.md` | `results/P1b_report.md` | `results/P1b_summary.md`, `results/P1b_choice.json` |
| P2, full scale: A4 and the control A0 | `results/P2_plan.md` | after the run | `results/P2_summary.md` after the run |

Every single evaluation result: `results/pepbench_long.csv` (`pepbench_tables.md` per data set). Checks after the fact, not part of any criterion: `results/diag_extra/`. Differences from the
specification: `results/deviations.md`. Alignment of the evaluation with plans A and B: `results/align/`.

Order: `setup_hf.sh`, `get_wheels.sh`, data (`prep_natural.py`, `extra_sources.py`, `make_corpus.py`, `compile_corpus.py`), `code/test_dual_view.py`, `code/test_fast.py`, `checks.sh`, `p1.py`; then
`prep_full.py`, `start_p1b.sh`, `start_p2.sh`. Every scheduler continues where it stopped when it is started again.

State 2026-12-29: P1 finished (G1, G2, G3 passed; G4, G5, G6 failed). P1b finished (A6: C3, C4 passed; C1, C2 failed), the rule chose A4. P2 (A4 + A0, approved by the user) running since 16:20 UTC.
Checkpoints in `/scratch/duz/PLANC-DUAL/runs`, the exact training data in `/scratch/duz/PLANC-DUAL/data`.
