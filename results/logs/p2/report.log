# Plan C, full-scale training (P2): A4 (two views + contrast) and the control A0

Questions and rules: `P2_plan.md`, fixed before the runs.

## Questions (positive = the full-scale version is better)

| | compared with | group | difference | needed because of the seeds | sets in that direction | verdict |
|---|---|---|---|---|---|---|
| F1 | published PepBERT-large | natural classification (22) | +0.35 AUC | 0.74 | 14/22 | no difference |
| F1 | published PepBERT-large | natural regression (4) | +0.011 MAE | 0.019 | 3/4 | no difference (above the line of the rules, but within the scatter of the seeds) |
| F2 | full-scale A0 | natural classification (22) | +0.90 AUC | 0.74 | 17/22 | better |
| F2 | full-scale A0 | natural regression (4) | +0.021 MAE | 0.019 | 4/4 | better |
| F2 | full-scale A0 | modified classification (4) | +1.84 AUC | 0.81 | 1/4 | no difference |
| F2 | full-scale A0 | nc-cpp_pampa (1) | -0.024 MAE | 0.061 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| F3 | random forest of the paper | natural classification (22) | +1.98 AUC | 0.74 | 15/22 | better |
| F3 | random forest of the paper | natural regression (4) | +0.054 MAE | 0.019 | 4/4 | better |
| F3 | random forest of the paper | modified classification (4) | +1.53 AUC | 0.81 | 4/4 | better |
| F3 | random forest of the paper | nc-cpp_pampa (1) | -0.061 MAE | 0.061 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |
| F3 | chemistry numbers + extra trees | natural classification (22) | +4.53 AUC | 0.74 | 19/22 | better |
| F3 | chemistry numbers + extra trees | natural regression (4) | +0.026 MAE | 0.019 | 4/4 | better |
| F3 | chemistry numbers + extra trees | modified classification (4) | -0.00 AUC | 0.81 | 1/4 | no difference |
| F3 | chemistry numbers + extra trees | nc-cpp_pampa (1) | -0.084 MAE | 0.061 | 1/1 | worse |
| F4 | small-scale A4, 3 seeds, Q10 sets | natural classification (5) | +0.40 AUC | 0.61 | 5/5 | no difference |
| F4 | small-scale A4, 3 seeds, Q10 sets | natural regression (2) | -0.001 MAE | 0.015 | 1/2 | no difference |
| F4 | small-scale A4, 3 seeds, Q10 sets | modified classification (2) | -0.17 AUC | 0.66 | 1/2 | no difference |
| F4 | small-scale A4, 3 seeds, Q10 sets | nc-cpp_pampa (1) | -0.021 MAE | 0.050 | 1/1 | no difference (above the line of the rules, but within the scatter of the seeds) |

F5, E3 (unseen monomers, frozen encoder): R² 0.348 against 0.450 for Morgan fingerprints: not above; minus full-scale A0 +0.119, 10/10 splits; small-scale A4: 0.365.

## Means of the groups

| model | 22 natural classification, AUC ↑ | 4 natural regression, MAE ↓ | 4 modified classification, AUC ↑ | nc-cpp_pampa, MAE ↓ |
|---|---|---|---|---|
| paper: random forest | 79.2 | 0.555 | 95.9 | 0.649 |
| paper: ChemBERTa | 73.2 | 0.562 | 89.1 | 0.712 |
| paper: PeptideCLM | 62.9 | 0.587 | 70.3 | 0.822 |
| paper: ESM2-8M | 80.3 | 0.503 | – | – |
| paper: ESM2-150M-F | 81.5 | 0.486 | – | – |
| chemistry numbers + extra trees | 76.6 | 0.528 | 97.4 | 0.626 |
| any modification = positive | – | – | 71.2 | – |
| PepBERT-large, letters | 80.8 | 0.512 | – | – |
| A0 full | 80.2 | 0.522 | 95.6 | 0.686 |
| A4 full | 81.1 | 0.501 | 97.4 | 0.710 |
| A4 full, everything as SMILES | 81.0 | 0.499 | 97.1 | 0.682 |
| A4 full, tuned on letters, tested as SMILES | 80.5 | 0.544 | – | – |

## Every data set (mean ± sd over the five splits)

| data set | test peptides also in the pretraining corpus | paper: random forest | paper: ChemBERTa | paper: PeptideCLM | paper: ESM2-8M | paper: ESM2-150M-F | chemistry numbers + extra trees | any modification = positive | PepBERT-large, letters | A0 full | A4 full | A4 full, everything as SMILES | A4 full, tuned on letters, tested as SMILES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ace_inhibitory | 28 % | 82.2 | 77.3 | 73.4 | 79.2 | 80.2 | 80.2±1.1 | – | 80.7±1.3 | 79.5±1.3 | 80.1±1.2 | 80.3±1.4 | 80.1±1.3 |
| allergen | 42 % | 84.0 | 81.5 | 54.3 | 88.3 | 86.8 | 80.9±2.3 | – | 89.0±2.1 | 89.9±1.7 | 91.2±1.9 | 91.2±1.9 | 91.0±1.6 |
| antiaging | 65 % | 66.5 | 50.6 | 57.2 | 61.4 | 61.9 | 57.4±5.2 | – | 60.9±9.9 | 61.1±11.1 | 59.6±11.2 | 59.1±12.0 | 57.8±11.0 |
| antibacterial | 80 % | 88.4 | 88.9 | 77.0 | 92.0 | 93.2 | 87.8±0.4 | – | 92.6±0.6 | 91.9±0.6 | 92.1±0.3 | 92.0±0.3 | 91.6±0.4 |
| anticancer | 80 % | 87.7 | 87.5 | 66.7 | 92.3 | 92.2 | 88.1±0.5 | – | 91.7±0.4 | 91.3±0.6 | 91.4±0.5 | 91.1±1.0 | 91.1±0.5 |
| antidiabetic | 59 % | 73.8 | 66.3 | 64.0 | 72.9 | 72.7 | 67.5±3.0 | – | 72.5±3.0 | 71.4±2.4 | 73.5±3.9 | 73.2±4.4 | 72.0±3.8 |
| antifungal | 81 % | 87.3 | 87.0 | 59.0 | 90.6 | 91.1 | 87.0±0.8 | – | 90.7±1.1 | 90.0±1.0 | 90.2±1.3 | 90.3±1.4 | 89.9±1.4 |
| antiinflamatory | 61 % | 74.3 | 73.5 | 63.5 | 77.3 | 79.9 | 72.8±1.6 | – | 78.0±1.9 | 78.5±1.5 | 78.3±1.3 | 78.1±1.3 | 78.3±1.1 |
| antimicrobial | 78 % | 87.6 | 89.9 | 83.3 | 92.3 | 93.2 | 87.2±0.2 | – | 92.2±0.5 | 91.8±0.3 | 92.0±0.4 | 92.4±0.2 | 91.6±0.4 |
| antioxidant | 40 % | 68.1 | 58.9 | 55.6 | 67.4 | 68.0 | 60.5±3.1 | – | 66.7±1.2 | 64.2±4.0 | 67.0±3.3 | 67.1±2.8 | 67.0±3.1 |
| antiparasitic | 81 % | 86.8 | 85.0 | 63.6 | 90.7 | 91.6 | 84.8±1.2 | – | 90.6±1.5 | 90.7±0.8 | 90.9±1.0 | 90.9±1.0 | 90.5±1.0 |
| antiviral | 63 % | 84.2 | 81.2 | 57.2 | 86.0 | 87.1 | 81.5±1.1 | – | 85.6±1.3 | 85.3±0.9 | 86.6±1.6 | 86.4±1.6 | 86.1±1.5 |
| bbp | 63 % | 69.3 | 61.2 | 61.9 | 66.8 | 64.6 | 69.5±5.9 | – | 64.4±6.7 | 71.5±7.0 | 69.5±8.9 | 68.1±9.0 | 69.0±8.7 |
| cpp | 72 % | 82.1 | 72.2 | 58.5 | 80.5 | 81.9 | 83.4±2.5 | – | 83.4±2.7 | 82.5±1.9 | 79.9±3.8 | 80.9±3.0 | 78.7±4.2 |
| dppiv_inhibitors | 61 % | 82.4 | 76.0 | 71.0 | 81.5 | 81.8 | 75.5±3.5 | – | 78.4±2.1 | 77.1±3.9 | 81.5±2.4 | 82.0±1.6 | 80.6±2.7 |
| hemolytic | 63 % | 82.7 | 80.2 | 64.3 | 84.5 | 84.3 | 80.5±2.1 | – | 84.4±1.3 | 82.8±2.4 | 84.5±1.5 | 84.4±1.2 | 84.0±1.3 |
| neuropeptide | 61 % | 84.1 | 78.8 | 65.5 | 85.2 | 85.6 | 79.8±1.2 | – | 85.0±2.0 | 84.3±1.9 | 86.2±1.4 | 86.2±1.6 | 85.4±1.4 |
| neurotoxin | 89 % | 63.7 | 56.1 | 49.3 | 66.5 | 73.0 | 64.4±2.6 | – | 69.3±3.5 | 66.2±3.9 | 69.9±3.3 | 69.7±3.4 | 69.1±3.0 |
| nonfouling | 9 % | 76.4 | 76.2 | 75.6 | 77.3 | 78.2 | 73.4±1.9 | – | 77.7±1.2 | 77.7±1.5 | 78.2±0.8 | 78.2±0.8 | 78.2±0.8 |
| quorum_sensing | 50 % | 85.2 | 55.3 | 58.4 | 85.2 | 86.6 | 85.6±4.6 | – | 91.2±1.3 | 86.1±5.2 | 84.6±3.4 | 83.1±3.9 | 81.9±2.7 |
| toxicity | 91 % | 64.3 | 59.5 | 49.6 | 69.6 | 78.0 | 63.4±2.6 | – | 72.9±2.2 | 72.0±1.9 | 75.9±1.2 | 75.5±1.5 | 75.1±1.6 |
| ttca | 71 % | 80.6 | 67.0 | 55.7 | 79.7 | 81.7 | 74.4±5.2 | – | 79.6±3.9 | 79.6±4.2 | 82.0±4.6 | 82.5±4.6 | 81.2±4.8 |
| antimicrobial_E_coli_mic | 51 % | 0.593 | 0.603 | 0.621 | 0.539 | 0.517 | 0.548±0.017 | – | 0.539±0.012 | 0.551±0.016 | 0.530±0.017 | 0.525±0.012 | 0.560±0.023 |
| antimicrobial_P_aeruginosa_mic | 56 % | 0.540 | 0.520 | 0.529 | 0.506 | 0.483 | 0.521±0.033 | – | 0.510±0.033 | 0.513±0.029 | 0.479±0.037 | 0.484±0.038 | 0.527±0.030 |
| antimicrobial_S_aureus_mic | 48 % | 0.569 | 0.627 | 0.659 | 0.545 | 0.533 | 0.576±0.015 | – | 0.574±0.013 | 0.583±0.024 | 0.568±0.022 | 0.563±0.018 | 0.600±0.027 |
| hemolytic_hc50 | 40 % | 0.517 | 0.498 | 0.539 | 0.422 | 0.412 | 0.464±0.026 | – | 0.424±0.016 | 0.441±0.016 | 0.427±0.035 | 0.424±0.030 | 0.490±0.029 |
| nc-antibacterial | – | 94.4 | 91.9 | 71.4 | – | – | 96.2±1.5 | 68.9±0.7 | – | 97.7±0.6 | 96.8±1.1 | 96.5±1.0 | – |
| nc-antifungal | – | 95.4 | 78.0 | 65.4 | – | – | 98.4±2.0 | 71.2±5.2 | – | 88.5±14.6 | 96.9±2.8 | 96.4±2.9 | – |
| nc-antimicrobial | – | 97.6 | 95.2 | 68.3 | – | – | 97.8±1.0 | 72.5±2.2 | – | 98.0±0.9 | 97.9±1.3 | 97.7±1.4 | – |
| nc-hemolytic | – | 96.1 | 91.4 | 76.1 | – | – | 97.3±0.5 | 72.3±0.9 | – | 98.0±0.5 | 98.0±0.6 | 97.9±0.8 | – |
| nc-cpp_pampa | – | 0.649 | 0.712 | 0.822 | – | – | 0.626±0.007 | – | – | 0.686±0.031 | 0.710±0.046 | 0.682±0.040 | – |

## E3 per split

| model | mean ± sd | per split |
|---|---|---|
| A0_full_s0__mixed | 0.229±0.115 | 0.17, 0.14, 0.34, 0.25, -0.06, 0.32, 0.31, 0.23, 0.30, 0.29 |
| A4_full_s0__mixed | 0.348±0.096 | 0.32, 0.30, 0.48, 0.38, 0.11, 0.44, 0.36, 0.36, 0.35, 0.38 |
| A4_full_s0__smiles_full | 0.364±0.099 | 0.32, 0.33, 0.50, 0.41, 0.11, 0.43, 0.40, 0.37, 0.35, 0.42 |
| monomer_counts | 0.377±0.124 | 0.26, 0.28, 0.51, 0.38, 0.12, 0.57, 0.39, 0.40, 0.43, 0.44 |
| morgan | 0.450±0.146 | 0.47, 0.35, 0.61, 0.53, 0.08, 0.60, 0.52, 0.41, 0.41, 0.52 |

## Pretraining

| run | natural: masked residue, letters view | mixed view | modified: total | hours | events |
|---|---|---|---|---|---|
| A0_s0 | 2.705 | nan | 2.53 | 0.51 | – |
| A0_full_s0 | 2.536 | nan | 2.48 | 5.33 | – |
| A4_s0 | 2.721 | 2.726 | 5.40 | 1.48 | – |
| A4_full_s0 | 2.597 | 2.600 | 5.43 | 11.79 | – |
