#!/bin/bash
# start or continue the full-scale run on the GPU box (run there); it waits by itself for the end of the small round. start_p2.sh [--version A4]
cd /workspace/planc
tmux kill-session -t =p2 2>/dev/null; sleep 1; mkdir -p logs/p2
for p in $(pgrep -f "p2code/code/(train_c|pepbench_eval|diag_eval).py"); do kill $p 2>/dev/null; done; sleep 2
bash scripts/mps.sh | tail -1
tmux new-session -d -s p2 "source scripts/env.sh; export HF_HUB_OFFLINE=1; python p2code/scripts/p2.py $* > logs/p2_main.log 2>&1"
sleep 8; tail -n 4 logs/p2/scheduler.log; cat logs/p2_main.log; tmux ls
