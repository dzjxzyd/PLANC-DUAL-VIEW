#!/bin/bash
# Run on Sonic: copy results back from the rented GPU box (small files into the repository, final checkpoints to scratch). Deletes nothing.
S="ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -p 22"; H=root@203.0.113.1:/workspace/planc; D=/home/people/duz/project/peptide-llm/PLANC-DUAL; q() { grep -v -E "^Welcome to vast|^Have fun"; }
mkdir -p $D/results/runs $D/results/data_reports $D/results/logs /scratch/duz/PLANC-DUAL/runs
rsync -az -e "$S" --exclude '*.tmp' --exclude deviations.md $H/results/ $D/results/ 2>&1 | q
rsync -az -e "$S" --include '*/' --include 'log.jsonl' --include 'valid.jsonl' --include 'config.json' --include 'finished.json' --exclude '*' --prune-empty-dirs $H/runs/ $D/results/runs/ 2>&1 | q
rsync -az -e "$S" --include 'scheduler.log' --include 'report.log' --exclude '*' $H/logs/p1/ $D/results/logs/ 2>&1 | q
rsync -az -e "$S" --include 't_accept.log' --include 'p_nat.log' --include 'p_corpus*.log' --include 'compile_*.log' --include 'extra_*.log' --include 'checks.log' --exclude '*' $H/logs/ $D/results/logs/ 2>&1 | q
mkdir -p $D/results/logs/p1b; rsync -az -e "$S" --include 'scheduler.log' --include 'report.log' --include 'test_*.log' --exclude '*' $H/logs/p1b/ $D/results/logs/p1b/ 2>&1 | q
mkdir -p $D/results/logs/p2; rsync -az -e "$S" --include 'scheduler.log' --include 'report.log' --include 'summary_b.log' --exclude '*' $H/logs/p2/ $D/results/logs/p2/ 2>&1 | q
rsync -az -e "$S" --include '*_full_s?/' --include 'step_*.pt' --exclude '*' $H/runs/ /scratch/duz/PLANC-DUAL/runs/ 2>&1 | q
for c in noextra all nomethyl; do rsync -az -e "$S" $H/data/corpus_$c/dropped.csv $D/results/data_reports/dropped_$c.csv 2>/dev/null | q; done
rsync -az -e "$S" --include '*.json' --exclude '*' $H/data/natural/ $D/results/data_reports/natural/ 2>&1 | q
rsync -az -e "$S" --include '*_s?.pt' --exclude '*' $H/runs/ /scratch/duz/PLANC-DUAL/runs/ 2>&1 | q
du -sh $D/results | cut -f1; ls /scratch/duz/PLANC-DUAL/runs | wc -l
