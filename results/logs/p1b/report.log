# Plan C, second small round (P1b)

Criteria and rules: `P1b_plan.md`, fixed before the runs.

## Criteria

| | criterion | A6 (A4 + chemistry as input, compared with A4) | A7 (A0 + chemistry as input, compared with A0) |
|---|---|---|---|
| C1 | E3: mean R² above 0.450, better than A0 on at least 8 of 10 splits | R² 0.361; minus A0 +0.133, 10/10 splits: **NO** | R² 0.338; minus A0 +0.109, 10/10 splits: **NO** |
| C2 | nc-cpp_pampa better | MAE -0.033 (needed: below −0.039): **NO** | MAE -0.025 (needed: below −0.043): **NO** |
| C3 | natural sets not worse | -0.21 AUC (no difference), MAE +0.003 (no difference): yes | +0.27 AUC (no difference), MAE -0.003 (no difference): yes |
| C4 | test set written as SMILES after fine-tuning on letters: at most 1 AUC point lost | loss 0.56 (antiparasitic 0.74, antiviral 0.76, hemolytic 0.66, nonfouling 0.03, toxicity 0.62): yes | not applicable (never sees SMILES) |

## Versions: mean ± standard deviation between pretraining seeds (number of seeds)

| version | natural classification, AUC ↑ | natural regression, MAE ↓ | modified classification, AUC ↑ | nc-cpp_pampa, MAE ↓ | E3, R² ↑ |
|---|---|---|---|---|---|
| A0 letters only | 80.72 ± 0.59 (2) | 0.499 ± 0.008 (2) | 96.95 ± 0.31 (2) | 0.707 ± 0.025 (2) | 0.229 ± 0.011 (2) |
| A1 unknown monomers as SMILES | 81.40 ± 0.07 (3) | 0.482 ± 0.004 (3) | 97.44 ± 0.29 (3) | 0.655 ± 0.019 (3) | 0.341 ± 0.016 (3) |
| A2 everything as SMILES | 82.93 ± 0.11 (3) | 0.478 ± 0.006 (3) | 97.68 ± 0.35 (3) | 0.666 ± 0.006 (3) | 0.385 ± 0.017 (3) |
| A3 two views | 81.90 (1) | 0.471 (1) | 97.38 (1) | 0.678 (1) | 0.340 (1) |
| A4 two views + contrast | 82.81 ± 0.17 (3) | 0.478 ± 0.007 (3) | 97.57 ± 0.09 (3) | 0.689 ± 0.022 (3) | 0.365 ± 0.014 (3) |
| A5 A4 + predict chemistry | 82.80 ± 0.18 (2) | 0.475 ± 0.003 (2) | 97.53 ± 0.13 (2) | 0.682 ± 0.009 (2) | 0.355 ± 0.000 (2) |
| A5nat A5, natural peptides only | 82.19 ± 0.06 (2) | 0.494 ± 0.001 (2) | 97.01 ± 0.09 (2) | 0.669 ± 0.021 (2) | 0.343 ± 0.000 (2) |
| A5nograft A5 without grafts | 83.05 (1) | 0.486 (1) | 97.69 (1) | 0.689 (1) | 0.365 (1) |
| A6 A4 + chemistry as input | 82.61 ± 0.38 (2) | 0.481 ± 0.010 (2) | 97.49 ± 0.15 (2) | 0.656 ± 0.000 (2) | 0.361 ± 0.016 (2) |
| A7 A0 + chemistry as input | 80.98 ± 0.01 (2) | 0.496 ± 0.005 (2) | 96.95 ± 0.41 (2) | 0.682 ± 0.037 (2) | 0.338 ± 0.001 (2) |
| spread between seeds, pooled (degrees of freedom) | 0.24 (11) | 0.006 (11) | 0.26 (11) | 0.020 (11) | 0.013 (11) |

E3 references: morgan 0.450, monomer_counts 0.377, the same chemistry numbers without a model, averaged over the residues 0.487. Random forest of the paper on nc-cpp_pampa: 0.649.

## Comparisons (positive = first one better)

| pair | group | difference | needed because of the seeds | sets in that direction | verdict |
|---|---|---|---|---|---|
| A6 − A4 | natural classification | -0.21 AUC | 0.48 | 4/5 | no difference |
| A6 − A4 | natural regression | -0.003 MAE | 0.012 | 1/2 | no difference |
| A6 − A4 | modified classification | -0.09 AUC | 0.52 | 1/2 | no difference |
| A6 − A4 | nc-cpp_pampa | +0.033 MAE | 0.039 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A6 − A4 | E3 | -0.004 R² | 0.026 | 1/1 | no difference |
| A7 − A0 | natural classification | +0.27 AUC | 0.52 | 4/5 | no difference |
| A7 − A0 | natural regression | +0.003 MAE | 0.013 | 1/2 | no difference |
| A7 − A0 | modified classification | -0.01 AUC | 0.57 | 1/2 | no difference |
| A7 − A0 | nc-cpp_pampa | +0.025 MAE | 0.043 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A7 − A0 | E3 | +0.109 R² | 0.029 | 1/1 | better |
| A6 − A7 | natural classification | +1.62 AUC | 0.52 | 5/5 | better |
| A6 − A7 | natural regression | +0.015 MAE | 0.013 | 2/2 | better |
| A6 − A7 | modified classification | +0.54 AUC | 0.57 | 2/2 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A6 − A7 | nc-cpp_pampa | +0.026 MAE | 0.043 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A6 − A7 | E3 | +0.024 R² | 0.029 | 1/1 | no difference |
| A6 − A5 | natural classification | -0.20 AUC | 0.52 | 4/5 | no difference |
| A6 − A5 | natural regression | -0.006 MAE | 0.013 | 2/2 | no difference |
| A6 − A5 | modified classification | -0.05 AUC | 0.57 | 1/2 | no difference |
| A6 − A5 | nc-cpp_pampa | +0.026 MAE | 0.043 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A6 − A5 | E3 | +0.006 R² | 0.029 | 1/1 | no difference |
| A4 − A1 | natural classification | +1.41 AUC | 0.43 | 5/5 | better |
| A4 − A1 | natural regression | +0.005 MAE | 0.011 | 2/2 | no difference |
| A4 − A1 | modified classification | +0.13 AUC | 0.47 | 1/2 | no difference |
| A4 − A1 | nc-cpp_pampa | -0.033 MAE | 0.035 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A4 − A1 | E3 | +0.025 R² | 0.023 | 1/1 | better |
| A4 − A2 | natural classification | -0.12 AUC | 0.43 | 4/5 | no difference |
| A4 − A2 | natural regression | +0.000 MAE | 0.011 | 1/2 | no difference |
| A4 − A2 | modified classification | -0.11 AUC | 0.47 | 1/2 | no difference |
| A4 − A2 | nc-cpp_pampa | -0.023 MAE | 0.035 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A4 − A2 | E3 | -0.020 R² | 0.023 | 1/1 | no difference |
| A2 − A1 | natural classification | +1.53 AUC | 0.43 | 5/5 | better |
| A2 − A1 | natural regression | +0.004 MAE | 0.011 | 1/2 | no difference |
| A2 − A1 | modified classification | +0.24 AUC | 0.47 | 2/2 | no difference |
| A2 − A1 | nc-cpp_pampa | -0.010 MAE | 0.035 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A2 − A1 | E3 | +0.044 R² | 0.023 | 1/1 | better |
| A4 − A0 | natural classification | +2.10 AUC | 0.48 | 5/5 | better |
| A4 − A0 | natural regression | +0.021 MAE | 0.012 | 2/2 | better |
| A4 − A0 | modified classification | +0.62 AUC | 0.52 | 2/2 | better |
| A4 − A0 | nc-cpp_pampa | +0.018 MAE | 0.039 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| A4 − A0 | E3 | +0.137 R² | 0.026 | 1/1 | better |
| A1 − A0 | natural classification | +0.68 AUC | 0.48 | 2/5 | no difference |
| A1 − A0 | natural regression | +0.017 MAE | 0.012 | 2/2 | better |
| A1 − A0 | modified classification | +0.49 AUC | 0.52 | 2/2 | no difference |
| A1 − A0 | nc-cpp_pampa | +0.052 MAE | 0.039 | 1/1 | better |
| A1 − A0 | E3 | +0.112 R² | 0.026 | 1/1 | better |
| A2 − A0 | natural classification | +2.21 AUC | 0.48 | 5/5 | better |
| A2 − A0 | natural regression | +0.021 MAE | 0.012 | 2/2 | better |
| A2 − A0 | modified classification | +0.73 AUC | 0.52 | 2/2 | better |
| A2 − A0 | nc-cpp_pampa | +0.041 MAE | 0.039 | 1/1 | better |
| A2 − A0 | E3 | +0.156 R² | 0.026 | 1/1 | better |

## Version for the full-scale training, by the rule of the plan

Candidates: A7, A1, A4, A6, A2

1. Worse than another candidate on natural peptides: A7 (than A1 on natural regression, A4 on natural classification, A4 on natural regression, A6 on natural classification, A6 on natural regression, A2 on natural classification, A2 on natural regression); A1 (than A4 on natural classification, A6 on natural classification, A2 on natural classification). Left: A4, A6, A2
2. Of these, worse on modified peptides: none. Left: A4, A6, A2
3. Cheapest of the rest: **A4** (two views + contrast)

## Every pretraining seed

| run | natural classification | natural regression | modified classification | nc-cpp_pampa | E3 |
|---|---|---|---|---|---|
| A0_s0 | 80.30 | 0.505 | 97.17 | 0.725 | 0.236 |
| A0_s1 | 81.14 | 0.494 | 96.74 | 0.690 | 0.221 |
| A1_s0 | 81.46 | 0.482 | 97.30 | 0.637 | 0.322 |
| A1_s1 | 81.33 | 0.487 | 97.25 | 0.656 | 0.353 |
| A1_s2 | 81.41 | 0.479 | 97.77 | 0.674 | 0.347 |
| A2_s0 | 83.05 | 0.478 | 97.32 | 0.666 | 0.384 |
| A2_s1 | 82.83 | 0.472 | 97.71 | 0.671 | 0.368 |
| A2_s2 | 82.90 | 0.484 | 98.02 | 0.660 | 0.403 |
| A4_s0 | 83.00 | 0.472 | 97.56 | 0.664 | 0.366 |
| A4_s1 | 82.78 | 0.475 | 97.66 | 0.706 | 0.379 |
| A4_s2 | 82.66 | 0.485 | 97.49 | 0.697 | 0.351 |
| A5_s0 | 82.93 | 0.477 | 97.44 | 0.676 | 0.355 |
| A5_s1 | 82.68 | 0.473 | 97.63 | 0.688 | 0.355 |
| A5nat_s0 | 82.15 | 0.495 | 97.08 | 0.654 | 0.344 |
| A5nat_s1 | 82.23 | 0.494 | 96.95 | 0.684 | 0.343 |
| A6_s0 | 82.88 | 0.474 | 97.59 | 0.656 | 0.350 |
| A6_s1 | 82.34 | 0.488 | 97.38 | 0.656 | 0.373 |
| A7_s0 | 80.99 | 0.500 | 97.24 | 0.708 | 0.337 |
| A7_s1 | 80.98 | 0.492 | 96.65 | 0.656 | 0.338 |

## Q10: letters, 7 natural sets (mean ± sd over the five splits)

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 |
|---|---|---|---|---|---|---|---|
| A0_s0 | 78.1±1.0 | 84.8±1.1 | 89.8±1.1 | 82.3±1.6 | 66.6±0.6 | 0.547±0.021 | 0.462±0.032 |
| A0_s1 | 77.9±1.4 | 85.5±1.0 | 89.9±0.8 | 83.1±2.2 | 69.3±1.3 | 0.543±0.021 | 0.444±0.018 |
| A1_s0 | 77.5±0.8 | 85.1±1.5 | 88.8±1.1 | 84.3±2.3 | 71.6±2.7 | 0.525±0.012 | 0.438±0.024 |
| A1_s1 | 77.7±1.0 | 85.2±0.9 | 89.5±1.3 | 84.0±1.8 | 70.2±1.9 | 0.527±0.010 | 0.446±0.022 |
| A1_s2 | 77.4±1.0 | 84.5±1.1 | 89.3±1.1 | 84.1±1.6 | 71.8±2.1 | 0.523±0.009 | 0.434±0.017 |
| A4_s0 | 78.0±1.1 | 86.7±0.9 | 90.4±0.9 | 84.8±1.7 | 75.2±1.4 | 0.522±0.007 | 0.422±0.024 |
| A4_s1 | 78.2±0.8 | 86.2±2.3 | 89.9±1.3 | 84.2±2.2 | 75.3±1.3 | 0.518±0.006 | 0.433±0.030 |
| A4_s2 | 78.3±1.1 | 85.9±1.8 | 90.5±0.8 | 84.1±2.3 | 74.6±0.7 | 0.522±0.004 | 0.449±0.011 |
| A6_s0 | 78.0±1.1 | 86.4±1.4 | 90.9±0.9 | 84.3±1.8 | 74.9±2.1 | 0.518±0.011 | 0.431±0.025 |
| A6_s1 | 78.0±0.9 | 85.9±1.6 | 90.0±0.5 | 83.8±2.0 | 74.0±1.4 | 0.523±0.012 | 0.453±0.013 |
| A7_s0 | 77.5±1.0 | 85.6±0.8 | 89.9±1.1 | 83.4±1.8 | 68.5±1.7 | 0.556±0.021 | 0.444±0.033 |
| A7_s1 | 77.4±0.9 | 85.0±1.2 | 89.8±0.6 | 83.4±1.1 | 69.2±1.3 | 0.544±0.023 | 0.440±0.026 |

## Q10: same models, test set written as SMILES (mean ± sd over the five splits)

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 |
|---|---|---|---|---|---|---|---|
| A4_s0 | 77.8±1.1 | 85.4±1.4 | 89.1±1.2 | 84.0±1.3 | 74.0±1.3 | 0.593±0.029 | 0.513±0.017 |
| A4_s1 | 78.0±0.8 | 85.3±2.2 | 88.6±1.3 | 83.1±2.0 | 73.1±1.8 | 0.580±0.025 | 0.492±0.021 |
| A4_s2 | 77.8±0.7 | 84.4±1.7 | 88.4±1.3 | 83.0±1.8 | 73.6±0.8 | 0.599±0.023 | 0.538±0.011 |
| A6_s0 | 77.9±1.2 | 85.8±1.5 | 90.2±1.0 | 84.0±1.6 | 74.1±1.9 | 0.619±0.022 | 0.574±0.039 |
| A6_s1 | 78.0±0.9 | 85.0±1.5 | 89.1±0.7 | 82.8±2.0 | 73.6±1.6 | 0.570±0.007 | 0.553±0.021 |

## Q10: mixed writing, 3 modified sets (mean ± sd over the five splits)

| model | nc-antibacterial | nc-hemolytic | nc-cpp_pampa |
|---|---|---|---|
| A0_s0 | 96.7±0.9 | 97.6±0.8 | 0.725±0.021 |
| A0_s1 | 96.3±1.8 | 97.2±0.6 | 0.690±0.025 |
| A1_s0 | 97.2±0.8 | 97.4±0.7 | 0.637±0.019 |
| A1_s1 | 97.0±0.7 | 97.5±0.9 | 0.656±0.018 |
| A1_s2 | 97.9±0.6 | 97.6±0.5 | 0.674±0.040 |
| A4_s0 | 97.3±0.9 | 97.9±0.9 | 0.664±0.018 |
| A4_s1 | 97.5±0.6 | 97.9±0.7 | 0.706±0.045 |
| A4_s2 | 97.3±0.6 | 97.7±0.9 | 0.697±0.054 |
| A6_s0 | 97.0±1.0 | 98.2±0.8 | 0.656±0.017 |
| A6_s1 | 97.2±0.7 | 97.6±0.9 | 0.656±0.017 |
| A7_s0 | 97.1±1.4 | 97.4±1.0 | 0.708±0.034 |
| A7_s1 | 95.7±1.8 | 97.6±0.7 | 0.656±0.020 |

## Q10: everything as SMILES (mean ± sd over the five splits)

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 | nc-antibacterial | nc-hemolytic | nc-cpp_pampa |
|---|---|---|---|---|---|---|---|---|---|---|
| A2_s0 | 78.3±1.2 | 86.8±1.9 | 90.9±1.2 | 85.3±1.8 | 74.0±0.7 | 0.532±0.017 | 0.424±0.024 | 97.1±0.6 | 97.5±0.8 | 0.666±0.026 |
| A2_s1 | 78.1±1.0 | 86.7±1.6 | 90.8±1.5 | 84.6±2.5 | 74.1±1.4 | 0.522±0.011 | 0.422±0.017 | 97.7±0.8 | 97.7±0.7 | 0.671±0.017 |
| A2_s2 | 78.2±1.0 | 85.7±0.9 | 90.9±1.3 | 84.5±2.5 | 75.2±0.8 | 0.532±0.025 | 0.436±0.024 | 98.0±0.5 | 98.0±0.6 | 0.660±0.020 |

## E3 per split

| model | mean ± sd | per split |
|---|---|---|
| A0_s0__mixed | 0.236±0.114 | 0.22, 0.18, 0.35, 0.26, -0.06, 0.29, 0.34, 0.20, 0.27, 0.32 |
| A0_s1__mixed | 0.221±0.102 | 0.17, 0.14, 0.33, 0.26, -0.03, 0.30, 0.29, 0.21, 0.26, 0.30 |
| A1_s0__mixed | 0.322±0.092 | 0.31, 0.29, 0.43, 0.33, 0.07, 0.39, 0.32, 0.35, 0.37, 0.36 |
| A1_s1__mixed | 0.353±0.091 | 0.31, 0.31, 0.47, 0.37, 0.12, 0.44, 0.34, 0.39, 0.39, 0.39 |
| A1_s2__mixed | 0.347±0.091 | 0.31, 0.33, 0.48, 0.34, 0.11, 0.38, 0.35, 0.39, 0.40, 0.38 |
| A2_s0__smiles_full | 0.384±0.106 | 0.38, 0.33, 0.51, 0.41, 0.10, 0.45, 0.47, 0.39, 0.42, 0.39 |
| A2_s1__smiles_full | 0.368±0.108 | 0.32, 0.33, 0.51, 0.40, 0.08, 0.45, 0.40, 0.39, 0.41, 0.39 |
| A2_s2__smiles_full | 0.403±0.106 | 0.37, 0.38, 0.55, 0.45, 0.12, 0.47, 0.45, 0.41, 0.41, 0.42 |
| A4_s0__mixed | 0.366±0.101 | 0.35, 0.35, 0.52, 0.37, 0.10, 0.42, 0.39, 0.41, 0.36, 0.39 |
| A4_s1__mixed | 0.379±0.113 | 0.36, 0.33, 0.52, 0.41, 0.07, 0.44, 0.40, 0.43, 0.39, 0.43 |
| A4_s2__mixed | 0.351±0.099 | 0.33, 0.34, 0.49, 0.38, 0.09, 0.46, 0.36, 0.35, 0.34, 0.36 |
| A6_s0__mixed | 0.350±0.102 | 0.38, 0.33, 0.46, 0.36, 0.06, 0.42, 0.40, 0.35, 0.36, 0.37 |
| A6_s0__smiles_full | 0.369±0.108 | 0.39, 0.36, 0.50, 0.38, 0.09, 0.47, 0.44, 0.32, 0.34, 0.40 |
| A6_s1__mixed | 0.373±0.112 | 0.39, 0.35, 0.49, 0.40, 0.06, 0.45, 0.44, 0.35, 0.39, 0.41 |
| A6_s1__smiles_full | 0.391±0.113 | 0.38, 0.37, 0.51, 0.40, 0.07, 0.48, 0.45, 0.40, 0.43, 0.41 |
| A7_s0__mixed | 0.337±0.085 | 0.37, 0.28, 0.41, 0.34, 0.12, 0.43, 0.41, 0.30, 0.35, 0.37 |
| A7_s1__mixed | 0.338±0.087 | 0.30, 0.28, 0.46, 0.35, 0.12, 0.42, 0.37, 0.34, 0.36, 0.37 |
| monomer_counts | 0.377±0.124 | 0.26, 0.28, 0.51, 0.38, 0.12, 0.57, 0.39, 0.40, 0.43, 0.44 |
| morgan | 0.450±0.146 | 0.47, 0.35, 0.61, 0.53, 0.08, 0.60, 0.52, 0.41, 0.41, 0.52 |

## Pretraining

| run | natural: masked residue, letters view | mixed view | modified: total | hours | events |
|---|---|---|---|---|---|
| A0_s0 | 2.705 | nan | 2.53 | 0.51 | – |
| A0_s1 | 2.706 | nan | 2.53 | 0.38 | – |
| A1_s0 | 2.741 | nan | 2.75 | 0.52 | – |
| A1_s1 | 2.744 | nan | 2.75 | 0.88 | – |
| A1_s2 | 2.743 | nan | 2.76 | 0.88 | – |
| A2_s0 | nan | 2.720 | 2.66 | 1.15 | – |
| A2_s1 | nan | 2.719 | 2.65 | 1.36 | – |
| A2_s2 | nan | 2.719 | 2.64 | 1.36 | – |
| A4_s0 | 2.721 | 2.726 | 5.40 | 1.48 | – |
| A4_s1 | 2.723 | 2.728 | 5.39 | 1.29 | – |
| A4_s2 | 2.723 | 2.728 | 5.41 | 1.29 | – |
| A6_s0 | 2.711 | 2.711 | 4.96 | 1.07 | – |
| A6_s1 | 2.713 | 2.714 | 4.98 | 1.07 | – |
| A7_s0 | 2.706 | nan | 2.50 | 0.43 | – |
| A7_s1 | 2.707 | nan | 2.51 | 0.42 | – |
