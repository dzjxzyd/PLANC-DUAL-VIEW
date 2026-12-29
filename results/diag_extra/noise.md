# Differences between versions next to the spread between pretraining seeds

Spread = standard deviation between two pretraining seeds of one version, pooled over A0, A5 and A5nat (three pairs, so itself only a rough number).

| group | seed 1 − seed 0: A0, A5, A5nat | spread | line of the rules | uncertainty of a difference, one seed each | two seeds each |
|---|---|---|---|---|---|
| natural classification | +0.84, -0.25, +0.08 | 0.36 AUC | 0.5 | ±0.51 | ±0.36 |
| natural regression | -0.011, -0.004, -0.001 | 0.005 MAE | 0.01 | ±0.007 | ±0.005 |
| modified classification | -0.43, +0.18, -0.13 | 0.20 AUC | 0.5 | ±0.28 | ±0.20 |
| nc-cpp_pampa | -0.035, +0.013, +0.030 | 0.020 MAE | 0.01 | ±0.028 | ±0.020 |
| E3 (R²) | -0.015, -0.001, -0.001 | 0.006 | – | ±0.009 | ±0.006 |

Positive = first version better. z = difference / uncertainty; below about 2 the seeds of P1 cannot tell the two versions apart.

| pair | group | difference | verdict by the rules | z |
|---|---|---|---|---|
| A1 − A0 | natural classification | +1.16 AUC | better (3/5 sets) | +2.3 |
| A1 − A0 | natural regression | +0.023 MAE | better (2/2 sets) | +3.3 |
| A1 − A0 | modified classification | +0.13 AUC | no resolvable difference (1/2 sets) | +0.5 |
| A1 − A0 | nc-cpp_pampa | +0.088 MAE | better (1/1 sets) | +3.2 |
| A1 − A0 | E3 (R²) | +0.086 | – | +10.0 |
| A3 − A1 | natural classification | +0.44 AUC | no resolvable difference (3/5 sets) | +0.9 |
| A3 − A1 | natural regression | +0.011 MAE | better (2/2 sets) | +1.6 |
| A3 − A1 | modified classification | +0.07 AUC | no resolvable difference (2/2 sets) | +0.3 |
| A3 − A1 | nc-cpp_pampa | -0.041 MAE | worse (1/1 sets) | -1.5 |
| A3 − A1 | E3 (R²) | +0.017 | – | +2.0 |
| A4 − A3 | natural classification | +1.10 AUC | better (4/5 sets) | +2.2 |
| A4 − A3 | natural regression | -0.001 MAE | no resolvable difference (1/2 sets) | -0.1 |
| A4 − A3 | modified classification | +0.18 AUC | no resolvable difference (2/2 sets) | +0.6 |
| A4 − A3 | nc-cpp_pampa | +0.014 MAE | better (1/1 sets) | +0.5 |
| A4 − A3 | E3 (R²) | +0.027 | – | +3.1 |
| A5 − A4 | natural classification | -0.07 AUC | no resolvable difference (2/5 sets) | -0.1 |
| A5 − A4 | natural regression | -0.005 MAE | no resolvable difference (2/2 sets) | -0.7 |
| A5 − A4 | modified classification | -0.11 AUC | no resolvable difference (2/2 sets) | -0.4 |
| A5 − A4 | nc-cpp_pampa | -0.012 MAE | worse (1/1 sets) | -0.4 |
| A5 − A4 | E3 (R²) | -0.011 | – | -1.3 |
| A5 − A0 | natural classification | +2.09 AUC | better (5/5 sets) | +5.8 |
| A5 − A0 | natural regression | +0.024 MAE | better (2/2 sets) | +5.0 |
| A5 − A0 | modified classification | +0.58 AUC | better (2/2 sets) | +2.9 |
| A5 − A0 | nc-cpp_pampa | +0.025 MAE | better (1/1 sets) | +1.3 |
| A5 − A0 | E3 (R²) | +0.126 | – | +20.8 |
| A5 − A5nat | natural classification | +0.62 AUC | better (4/5 sets) | +1.7 |
| A5 − A5nat | natural regression | +0.020 MAE | better (2/2 sets) | +4.0 |
| A5 − A5nat | modified classification | +0.52 AUC | better (2/2 sets) | +2.6 |
| A5 − A5nat | nc-cpp_pampa | -0.013 MAE | worse (1/1 sets) | -0.6 |
| A5 − A5nat | E3 (R²) | +0.012 | – | +1.9 |
| A5 − A5nograft | natural classification | -0.12 AUC | no resolvable difference (2/5 sets) | -0.2 |
| A5 − A5nograft | natural regression | +0.009 MAE | no resolvable difference (1/2 sets) | +1.3 |
| A5 − A5nograft | modified classification | -0.24 AUC | no resolvable difference (2/2 sets) | -0.9 |
| A5 − A5nograft | nc-cpp_pampa | +0.013 MAE | better (1/1 sets) | +0.5 |
| A5 − A5nograft | E3 (R²) | -0.009 | – | -1.1 |
| A2 − A5 | natural classification | +0.12 AUC | no resolvable difference (3/5 sets) | +0.2 |
| A2 − A5 | natural regression | -0.001 MAE | no resolvable difference (1/2 sets) | -0.1 |
| A2 − A5 | modified classification | -0.13 AUC | no resolvable difference (1/2 sets) | -0.4 |
| A2 − A5 | nc-cpp_pampa | +0.009 MAE | no resolvable difference (1/1 sets) | +0.3 |
| A2 − A5 | E3 (R²) | +0.029 | – | +3.3 |
| A2 − A4 | natural classification | +0.05 AUC | no resolvable difference (4/5 sets) | +0.1 |
| A2 − A4 | natural regression | -0.006 MAE | no resolvable difference (2/2 sets) | -0.8 |
| A2 − A4 | modified classification | -0.24 AUC | no resolvable difference (2/2 sets) | -0.9 |
| A2 − A4 | nc-cpp_pampa | -0.002 MAE | no resolvable difference (1/1 sets) | -0.1 |
| A2 − A4 | E3 (R²) | +0.018 | – | +2.1 |

| mean over the Q10 natural sets | 5 classification (AUC) | 2 regression (MAE) |
|---|---|---|
| published PepBERT-large | 82.25 | 0.4815 |
| A0_s0 | 80.30 | 0.5046 |
| A0_s1 | 81.14 | 0.4936 |
| A1_s0 | 81.46 | 0.4818 |
| A2_s0 (all SMILES) | 83.05 | 0.4777 |
| A3_s0 | 81.90 | 0.4712 |
| A4_s0 | 83.00 | 0.4720 |
| A5_s0 | 82.93 | 0.4769 |
| A5_s1 | 82.68 | 0.4726 |
| A5nat_s0 | 82.15 | 0.4950 |
| A5nat_s1 | 82.23 | 0.4936 |
| A5nograft_s0 | 83.05 | 0.4859 |
