# Plan C: one peptide encoder, two ways of writing a residue (letter / SMILES fragment)

A 5.6M-parameter encoder reads a residue either as one letter token or as a SMILES fragment; a contrastive loss aligns the two. Pretrained on 18.8M natural peptides plus 0.43M modified
ones, evaluated on the 31 data sets of PepBenchmark and on ten splits with monomers never seen in training. The reports are in Chinese: start with **`results/P2_report.md`**.

| method | 22 natural classification, AUC ↑ | 4 natural regression, MAE ↓ | 4 modified classification, AUC ↑ | `nc-cpp_pampa`, MAE ↓ | unseen monomers, R² ↑ |
|---|---|---|---|---|---|
| random forest (PepBenchmark paper) | 79.2 | 0.555 | 95.9 | 0.649 | – |
| ESM2-150M-F (PepBenchmark paper) | 81.5 | 0.486 | – | – | – |
| computed chemistry numbers + extra trees, no model | 76.6 | 0.528 | 97.4 | **0.626** | **0.484** |
| PepBERT-large | 80.8 | 0.512 | – | – | – |
| A0, letters only, full scale | 80.2 | 0.522 | 95.6 | 0.686 | 0.229 |
| A4, letters + SMILES, full scale | 81.1 | 0.501 | 97.4 | 0.710 | 0.348 |

The SMILES view helps on natural peptides (A4 against A0) and brings the model level with PepBERT-large. It does not reach the goal on modified peptides: for permeability and for unseen
monomers, chemistry numbers with extra trees are better. One pretraining seed at full scale.

Specification: `spec/peptide-lm-plan-c-dual-view.md` and, for the evaluation, `spec/peptide-lm-v3-eval.md`.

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
| P2, full scale: A4 and the control A0 | `results/P2_plan.md` | `results/P2_report.md` | `results/P2_summary.md` |

Every single evaluation result: `results/pepbench_long.csv` (`pepbench_tables.md` per data set). Checks after the fact, not part of any criterion: `results/diag_extra/`. Differences from the
specification: `results/deviations.md`. Alignment of the evaluation with plans A and B: `results/align/`.

## Running it

Written for one rented L40 with everything in `/workspace/planc`. Copy `scripts/box.example.sh` to `scripts/box.sh` and fill in the address; `scripts/r.sh '<command>'` runs a command there.

1. `setup_hf.sh`, `get_wheels.sh`: models, benchmark data, packages.
2. `python code/prep_pepbench_library.py third_party/PepBenchmark`: writes the PepBenchmark monomer library, which is not in this repository.
3. Data: `prep_natural.py`, `extra_sources.py`, `make_corpus.py`, `compile_corpus.py`, `prep_full.py`.
4. Tests: `code/test_dual_view.py`, `code/test_fast.py`, `code/test_chem_input.py`, `scripts/checks.sh`.
5. `start_p1.sh`, `start_p1b.sh`, `start_p2.sh`. A scheduler continues where it stopped when it is started again.

## Not in this repository

- **Weights and training data.**
- **PepBenchmark data and monomer library:** that repository has no licence file. Get them from ZGCI-AI4S-Pep/PepBenchmark (commit `2fdb732`) and jiahuizhang/PepBenchData.
- **PeptideAtlas data:** CC BY-NC 4.0, non-commercial use only; this also matters for weights trained on it.

`code/pampa_heldout_monomer_splits.csv` is derived from the CycPeptMPDB files in clinfo/HELM-BERT (MIT).
