# Plan C, P1 (small-scale comparison)

## Criteria

| | criterion | result | passed |
|---|---|---|---|
| G1 | A0: masked-residue validation loss on natural peptides in 2.65–2.85 | A0_s0 2.705, A0_s1 2.706 | yes |
| G2 | A5 letters not worse than A0 on the 7 natural sets | 5 classification +2.09 AUC (better, 5/5 sets); 2 regression +0.024 MAE (better, 2/2 sets) | yes |
| G3 | A5: right structure among the first 10 of 3,099 for at least 50 % of the 79 unseen monomers | A5_s0 77 %, median rank 3, A5_s1 80 %, median rank 3 | yes |
| G4 | E3: A5 − A0 above 0 on average, at least 8 of 10 splits, A5 mean R² above 0.450 | +0.126, 10/10 splits, R² 0.355 | **NO** |
| G5 | A5 fine-tuned on letters loses at most 1 point when the test set is written as SMILES (5 classification sets) | loss 1.22 AUC (antiparasitic 1.16, antiviral 1.54, hemolytic 1.32, nonfouling 0.32, toxicity 1.75) | **NO** |
| G6 | nc-cpp_pampa, mixed: MAE of A5 at least 0.01 below A5-natural, at least 4 of 5 seeds | -0.0127 lower, 2/5 seeds | **NO** |

## Paired comparisons (positive = first one better)

| pair | group | mean difference | sd over seeds | sets in that direction | seeds in that direction | verdict |
|---|---|---|---|---|---|---|
| A1 − A0 | natural classification | +1.162 AUC | 0.939 | 3/5 | 4/5 | better |
| A1 − A0 | natural regression | +0.023 MAE | 0.014 | 2/2 | 5/5 | better |
| A1 − A0 | modified classification | +0.132 AUC | 0.395 | 1/2 | 3/5 | no resolvable difference |
| A1 − A0 | nc-cpp_pampa | +0.088 MAE | 0.031 | 1/1 | 5/5 | better |
| A3 − A1 | natural classification | +0.439 AUC | 0.829 | 3/5 | 4/5 | no resolvable difference |
| A3 − A1 | natural regression | +0.011 MAE | 0.007 | 2/2 | 5/5 | better |
| A3 − A1 | modified classification | +0.072 AUC | 0.227 | 2/2 | 3/5 | no resolvable difference |
| A3 − A1 | nc-cpp_pampa | -0.041 MAE | 0.008 | 1/1 | 5/5 | worse |
| A4 − A3 | natural classification | +1.098 AUC | 0.718 | 4/5 | 5/5 | better |
| A4 − A3 | natural regression | -0.001 MAE | 0.014 | 1/2 | 3/5 | no resolvable difference |
| A4 − A3 | modified classification | +0.183 AUC | 0.382 | 2/2 | 4/5 | no resolvable difference |
| A4 − A3 | nc-cpp_pampa | +0.014 MAE | 0.019 | 1/1 | 4/5 | better |
| A5 − A4 | natural classification | -0.067 AUC | 0.551 | 2/5 | 2/5 | no resolvable difference |
| A5 − A4 | natural regression | -0.005 MAE | 0.010 | 2/2 | 3/5 | no resolvable difference |
| A5 − A4 | modified classification | -0.115 AUC | 0.222 | 2/2 | 3/5 | no resolvable difference |
| A5 − A4 | nc-cpp_pampa | -0.012 MAE | 0.026 | 1/1 | 3/5 | worse |
| A5 − A0 | natural classification | +2.087 AUC | 0.758 | 5/5 | 10/10 | better |
| A5 − A0 | natural regression | +0.024 MAE | 0.024 | 2/2 | 8/10 | better |
| A5 − A0 | modified classification | +0.580 AUC | 0.574 | 2/2 | 8/10 | better |
| A5 − A0 | nc-cpp_pampa | +0.025 MAE | 0.037 | 1/1 | 6/10 | better |
| A5 − A5nat | natural classification | +0.618 AUC | 0.562 | 4/5 | 9/10 | better |
| A5 − A5nat | natural regression | +0.020 MAE | 0.016 | 2/2 | 9/10 | better |
| A5 − A5nat | modified classification | +0.519 AUC | 0.458 | 2/2 | 8/10 | better |
| A5 − A5nat | nc-cpp_pampa | -0.013 MAE | 0.028 | 1/1 | 6/10 | worse |
| A5 − A5nograft | natural classification | -0.118 AUC | 0.576 | 2/5 | 3/5 | no resolvable difference |
| A5 − A5nograft | natural regression | +0.009 MAE | 0.031 | 1/2 | 1/5 | no resolvable difference |
| A5 − A5nograft | modified classification | -0.242 AUC | 0.411 | 2/2 | 4/5 | no resolvable difference |
| A5 − A5nograft | nc-cpp_pampa | +0.013 MAE | 0.020 | 1/1 | 4/5 | better |
| A5 − A5lro | natural classification | +0.231 AUC | 0.388 | 4/5 | 3/5 | no resolvable difference |
| A5 − A5lro | natural regression | +0.010 MAE | 0.029 | 1/2 | 2/5 | no resolvable difference |
| A5 − A5lro | modified classification | -0.097 AUC | 0.332 | 1/2 | 3/5 | no resolvable difference |
| A5 − A5lro | nc-cpp_pampa | -0.003 MAE | 0.036 | 1/1 | 3/5 | no resolvable difference |

## Q10: one token per residue (letters), 7 natural sets

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 | runs |
|---|---|---|---|---|---|---|---|---|
| PepBERT-large-UniParc | 77.7±1.2 | 85.6±1.3 | 90.6±1.5 | 84.4±1.3 | 72.9±2.2 | 0.539±0.012 | 0.424±0.016 | 5/5/5/5/5/5/5 |
| A0_s0 | 78.1±1.0 | 84.8±1.1 | 89.8±1.1 | 82.3±1.6 | 66.6±0.6 | 0.547±0.021 | 0.462±0.032 | 5/5/5/5/5/5/5 |
| A0_s1 | 77.9±1.4 | 85.5±1.0 | 89.9±0.8 | 83.1±2.2 | 69.3±1.3 | 0.543±0.021 | 0.444±0.018 | 5/5/5/5/5/5/5 |
| A1_s0 | 77.5±0.8 | 85.1±1.5 | 88.8±1.1 | 84.3±2.3 | 71.6±2.7 | 0.525±0.012 | 0.438±0.024 | 5/5/5/5/5/5/5 |
| A3_s0 | 77.8±0.9 | 87.1±0.9 | 90.3±1.1 | 83.6±1.9 | 70.8±1.8 | 0.514±0.009 | 0.428±0.009 | 5/5/5/5/5/5/5 |
| A4_s0 | 78.0±1.1 | 86.7±0.9 | 90.4±0.9 | 84.8±1.7 | 75.2±1.4 | 0.522±0.007 | 0.422±0.024 | 5/5/5/5/5/5/5 |
| A5_s0 | 78.0±1.5 | 86.8±1.4 | 90.2±1.4 | 84.1±2.5 | 75.4±1.0 | 0.524±0.013 | 0.430±0.036 | 5/5/5/5/5/5/5 |
| A5_s1 | 78.1±1.1 | 86.6±2.0 | 90.1±1.3 | 84.0±2.7 | 74.5±1.9 | 0.515±0.012 | 0.430±0.034 | 5/5/5/5/5/5/5 |
| A5nat_s0 | 77.6±0.8 | 85.3±1.7 | 89.6±1.2 | 84.7±2.8 | 73.5±2.7 | 0.536±0.018 | 0.454±0.023 | 5/5/5/5/5/5/5 |
| A5nat_s1 | 77.8±0.9 | 85.3±1.8 | 89.3±1.1 | 85.1±2.2 | 73.6±1.7 | 0.536±0.020 | 0.452±0.017 | 5/5/5/5/5/5/5 |
| A5nograft_s0 | 78.1±1.1 | 86.5±1.9 | 90.1±1.3 | 85.2±2.3 | 75.4±1.3 | 0.519±0.005 | 0.452±0.031 | 5/5/5/5/5/5/5 |
| A5lro_s0 | 77.8±1.0 | 86.4±2.3 | 90.0±1.5 | 84.8±2.1 | 74.5±1.1 | 0.521±0.018 | 0.454±0.035 | 5/5/5/5/5/5/5 |

## Q10: same models, test set written as SMILES

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 | runs |
|---|---|---|---|---|---|---|---|---|
| A3_s0 | 74.8±2.1 | 79.1±2.9 | 85.5±1.2 | 79.0±0.7 | 68.5±1.3 | 0.958±0.086 | 1.116±0.112 | 5/5/5/5/5/5/5 |
| A4_s0 | 77.8±1.1 | 85.4±1.4 | 89.1±1.2 | 84.0±1.3 | 74.0±1.3 | 0.593±0.029 | 0.513±0.017 | 5/5/5/5/5/5/5 |
| A5_s0 | 77.7±1.1 | 85.5±1.5 | 89.4±1.2 | 83.1±2.2 | 73.7±1.4 | 0.613±0.031 | 0.527±0.019 | 5/5/5/5/5/5/5 |
| A5_s1 | 77.8±1.1 | 84.8±1.9 | 88.6±1.3 | 82.4±2.4 | 72.8±1.8 | 0.570±0.023 | 0.505±0.028 | 5/5/5/5/5/5/5 |
| A5nat_s0 | 77.5±0.8 | 84.0±1.8 | 88.4±1.2 | 83.5±2.5 | 71.5±2.5 | 0.743±0.060 | 0.687±0.071 | 5/5/5/5/5/5/5 |
| A5nat_s1 | 77.6±0.8 | 83.5±1.4 | 87.3±1.3 | 82.9±2.7 | 72.3±1.9 | 0.774±0.059 | 0.666±0.076 | 5/5/5/5/5/5/5 |
| A5nograft_s0 | 77.9±1.0 | 85.6±1.9 | 89.2±1.0 | 83.9±2.1 | 73.4±1.8 | 0.602±0.025 | 0.532±0.030 | 5/5/5/5/5/5/5 |
| A5lro_s0 | 76.1±1.9 | 84.1±1.9 | 87.4±1.2 | 82.8±1.4 | 69.7±2.5 | 0.588±0.022 | 0.613±0.025 | 5/5/5/5/5/5/5 |

## Q10: mixed writing, 3 modified sets

| model | nc-antibacterial | nc-hemolytic | nc-cpp_pampa | runs |
|---|---|---|---|---|
| A0_s0 | 96.7±0.9 | 97.6±0.8 | 0.725±0.021 | 5/5/5 |
| A0_s1 | 96.3±1.8 | 97.2±0.6 | 0.690±0.025 | 5/5/5 |
| A1_s0 | 97.2±0.8 | 97.4±0.7 | 0.637±0.019 | 5/5/5 |
| A3_s0 | 97.3±0.5 | 97.5±1.1 | 0.678±0.013 | 5/5/5 |
| A4_s0 | 97.3±0.9 | 97.9±0.9 | 0.664±0.018 | 5/5/5 |
| A5_s0 | 97.0±0.8 | 97.9±0.9 | 0.676±0.036 | 5/5/5 |
| A5_s1 | 97.3±0.8 | 97.9±0.9 | 0.688±0.021 | 5/5/5 |
| A5nat_s0 | 96.7±1.4 | 97.5±0.8 | 0.654±0.019 | 5/5/5 |
| A5nat_s1 | 96.4±1.3 | 97.5±0.7 | 0.684±0.016 | 5/5/5 |
| A5nograft_s0 | 97.5±0.9 | 97.9±0.6 | 0.689±0.020 | 5/5/5 |
| A5lro_s0 | 97.3±0.9 | 97.8±0.9 | 0.672±0.018 | 5/5/5 |

## Q10: everything as SMILES

| model | nonfouling | antiviral | antiparasitic | hemolytic | toxicity | antimicrobial_E_coli_mic | hemolytic_hc50 | nc-antibacterial | nc-hemolytic | nc-cpp_pampa | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A2_s0 | 78.3±1.2 | 86.8±1.9 | 90.9±1.2 | 85.3±1.8 | 74.0±0.7 | 0.532±0.017 | 0.424±0.024 | 97.1±0.6 | 97.5±0.8 | 0.666±0.026 | 5/5/5/5/5/5/5/5/5/5 |
| A5_s0 | 77.7±1.3 | 86.5±1.3 | 89.7±1.4 | 83.9±2.2 | 74.4±2.3 | 0.524±0.007 | 0.441±0.031 | 96.9±0.9 | 97.7±0.9 | 0.678±0.041 | 5/5/5/5/5/5/5/5/5/5 |
| A5_s1 | 78.1±1.0 | 86.4±2.0 | 90.0±1.8 | 84.2±2.6 | 74.2±2.0 | 0.523±0.012 | 0.443±0.030 | 96.9±1.0 | 98.0±0.8 | 0.665±0.020 | 5/5/5/5/5/5/5/5/5/5 |

## E3: PAMPA with held-out monomers, frozen encoder + extra trees, R² over 10 splits

| model | mean ± sd | per split |
|---|---|---|
| A0_s0__mixed | 0.236±0.114 | 0.22, 0.18, 0.35, 0.26, -0.06, 0.29, 0.34, 0.20, 0.27, 0.32 |
| A0_s1__mixed | 0.221±0.102 | 0.17, 0.14, 0.33, 0.26, -0.03, 0.30, 0.29, 0.21, 0.26, 0.30 |
| A1_s0__mixed | 0.322±0.092 | 0.31, 0.29, 0.43, 0.33, 0.07, 0.39, 0.32, 0.35, 0.37, 0.36 |
| A2_s0__smiles_full | 0.384±0.106 | 0.38, 0.33, 0.51, 0.41, 0.10, 0.45, 0.47, 0.39, 0.42, 0.39 |
| A3_s0__mixed | 0.340±0.087 | 0.32, 0.31, 0.47, 0.37, 0.11, 0.40, 0.36, 0.36, 0.34, 0.35 |
| A4_s0__mixed | 0.366±0.101 | 0.35, 0.35, 0.52, 0.37, 0.10, 0.42, 0.39, 0.41, 0.36, 0.39 |
| A5_s0__mixed | 0.355±0.100 | 0.36, 0.33, 0.48, 0.39, 0.08, 0.39, 0.39, 0.38, 0.37, 0.39 |
| A5_s0__smiles_full | 0.363±0.104 | 0.37, 0.33, 0.50, 0.41, 0.08, 0.41, 0.42, 0.36, 0.36, 0.40 |
| A5_s1__mixed | 0.355±0.102 | 0.33, 0.32, 0.48, 0.37, 0.08, 0.40, 0.40, 0.39, 0.40, 0.39 |
| A5_s1__smiles_full | 0.369±0.109 | 0.35, 0.34, 0.50, 0.41, 0.07, 0.43, 0.41, 0.39, 0.40, 0.40 |
| A5lro_s0__mixed | 0.382±0.107 | 0.35, 0.34, 0.52, 0.39, 0.10, 0.46, 0.41, 0.42, 0.42, 0.41 |
| A5nat_s0__mixed | 0.344±0.087 | 0.30, 0.32, 0.44, 0.39, 0.11, 0.39, 0.35, 0.37, 0.38, 0.41 |
| A5nat_s1__mixed | 0.343±0.101 | 0.27, 0.32, 0.43, 0.40, 0.07, 0.42, 0.36, 0.37, 0.41, 0.39 |
| A5nograft_s0__mixed | 0.365±0.110 | 0.36, 0.34, 0.49, 0.41, 0.07, 0.48, 0.42, 0.35, 0.34, 0.39 |
| monomer_counts | 0.377±0.124 | 0.26, 0.28, 0.51, 0.38, 0.12, 0.57, 0.39, 0.40, 0.43, 0.44 |
| morgan | 0.450±0.146 | 0.47, 0.35, 0.61, 0.53, 0.08, 0.60, 0.52, 0.41, 0.41, 0.52 |

## E4: 79 unseen monomers written as SMILES, rank of the right structure among 3,099 (chance: median about 1,550)

| model | first | first 10 | median rank | mean cosine |
|---|---|---|---|---|
| A5_s0 | 27 % | 77 % | 3 | 0.87 |
| A5_s1 | 27 % | 80 % | 3 | 0.87 |
| A5lro_s0 | 28 % | 78 % | 3 | 0.87 |
| A5nat_s0 | 23 % | 70 % | 4 | 0.86 |
| A5nat_s1 | 28 % | 65 % | 3 | 0.86 |
| A5nograft_s0 | 27 % | 75 % | 3 | 0.87 |

Residues never written as SMILES in training (A5lro_s0): share recognised as the right letter: state_F 0.093; state_K 0.097; state_T 0.107; state_seen_residues {'A': 1.0, 'I': 1.0, 'L': 1.0, 'R': 1.0, 'W': 1.0}; chem_F 1.0; chem_K 1.0; chem_T 0.727; chem_seen_residues {'A': 1.0, 'I': 1.0, 'L': 1.0, 'R': 1.0, 'W': 1.0}

## Pretraining

| run | natural: masked residue, letters view | natural: masked residue, mixed view | modified: total | hours | events |
|---|---|---|---|---|---|
| A0_s0 | 2.705 | nan | 2.53 | 0.51 | – |
| A0_s1 | 2.706 | nan | 2.53 | 0.38 | – |
| A1_s0 | 2.741 | nan | 2.75 | 0.52 | – |
| A2_s0 | nan | 2.720 | 2.66 | 1.15 | – |
| A3_s0 | 2.722 | 2.730 | 5.31 | 1.07 | – |
| A4_s0 | 2.721 | 2.726 | 5.40 | 1.48 | – |
| A5_s0 | 2.719 | 2.725 | 5.40 | 1.37 | – |
| A5_s1 | 2.722 | 2.728 | 5.44 | 1.24 | – |
| A5lro_s0 | 2.719 | 2.726 | 5.44 | 1.42 | – |
| A5nat_s0 | 2.724 | 2.729 | 10.61 | 1.59 | – |
| A5nat_s1 | 2.725 | 2.730 | 10.85 | 1.44 | – |
| A5nograft_s0 | 2.717 | 2.722 | 5.43 | 1.58 | – |
