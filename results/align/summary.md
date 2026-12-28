# Alignment checks (evaluation rules, section 4)

## 1 and 3: PepBenchmark's own runners against the paper

| data set | paper | here, mean ± sd | five splits | within one sd of the paper |
|---|---|---|---|---|
| nonfouling | 77.3±1.3 | 77.282±1.166 | 79.269, 75.947, 77.617, 76.306, 77.269 | yes |
| antiviral | 86.0±1.1 | 86.035±1.020 | 85.754, 86.212, 87.175, 84.242, 86.794 | yes |
| antimicrobial_E_coli_mic | 0.539±0.023 | 0.536±0.023 | 0.559, 0.518, 0.565, 0.536, 0.503 | yes |
| nc-cpp_pampa | 0.649±0.006 | 0.646±0.006 | 0.646, 0.653, 0.646, 0.648, 0.635 | yes |

## 2: our evaluation code against the official runner, ESM2-8M, seed by seed

| data set | GPU kernels | difference per seed | largest | limit | passed |
|---|---|---|---|---|---|
| nonfouling | default | -0.0000, +0.0000, -0.0000, -0.0000, -0.0000 | 0.0000 | 0.5 | yes |
| nonfouling | deterministic | -0.0000, +0.0000, -0.0000, -0.0000, -0.0000 | 0.0000 | 0.5 | yes |
| antiviral | default | -0.0000, -0.0152, -0.0007, +0.0000, -0.0007 | 0.0152 | 0.5 | yes |
| antiviral | deterministic | -0.0000, +0.0000, +0.0000, +0.0000, -0.0000 | 0.0000 | 0.5 | yes |
| antimicrobial_E_coli_mic | default | -0.0000, +0.0000, -0.0000, +0.0000, +0.0100 | 0.0100 | 0.01 | yes |
| antimicrobial_E_coli_mic | deterministic | -0.0000, -0.0000, +0.0000, -0.0000, -0.0000 | 0.0000 | 0.01 | yes |

**ALL PASSED** (default kernels decide)
