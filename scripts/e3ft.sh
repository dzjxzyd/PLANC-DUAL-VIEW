#!/bin/bash
# exploratory fine-tuning on the E3 splits for the finished small-scale versions, two at a time next to the running round: e3ft.sh NAME...
source /workspace/planc/scripts/env.sh; export HF_HUB_OFFLINE=1; mkdir -p logs/e3ft
one() { u=""; case $1 in A0*|A7*) u=--unk-nonmacro;; esac; m=mixed; case $1 in A2*) m=smiles_full;; esac
  python p2code/code/e3_finetune.py --ckpt runs/$1.pt --tag $1 --mode $m $u > logs/e3ft/$1.log 2>&1; echo "$(date -u +%T) $1 exit $?" >> logs/e3ft/done.log; }
export -f one; printf "%s\n" "$@" | xargs -P 2 -I{} bash -c 'one {}'
