#!/bin/bash
# the three alignment checks of the evaluation rules (section 4). Default GPU kernels as in the rules, and once more with deterministic kernels,
# because plans A and B found that one and the same run can differ by several AUC points between repeats on a GPU.
source /workspace/planc/scripts/env.sh; export HF_HUB_OFFLINE=1 PEPBENCHMARK_LOGLEVEL=ERROR
[ "$MPS" = 1 ] && export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
D="--data data/PepBenchData/PepBenchData-50 --helmbert third_party/HELM-BERT --pepbench third_party/PepBenchmark"; mkdir -p results/align
S="nonfouling antiviral antimicrobial_E_coli_mic"
( for f in 0 1 2 3 4; do for d in $S; do echo "python code/check_official.py esm $d $f"; echo "CUBLAS_WORKSPACE_CONFIG=:4096:8 python code/check_official.py esm $d $f --deterministic"; done; done
  for d in $S; do echo "python code/pepbench_eval.py run $D --esm third_party/esm2_t6_8M_UR50D --tag ESM2-8M --mode letters --sets $d --out results/align/own.csv --tmp /dev/shm/planc_own"
  echo "CUBLAS_WORKSPACE_CONFIG=:4096:8 python code/pepbench_eval.py run $D --esm third_party/esm2_t6_8M_UR50D --tag ESM2-8M --mode letters --sets $d --out results/align/own_det.csv --deterministic --tmp /dev/shm/planc_own_det"; done
  for f in 0 1 2 3 4; do echo "python code/check_official.py rf $f"; done ) > tmp/check_jobs.txt
xargs -P ${1:-9} -I{} sh -c '{} || echo "FAILED: {}"' < tmp/check_jobs.txt
echo CHECKS_DONE
