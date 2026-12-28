#!/bin/bash
# start or continue P1 on the GPU box (run there)
cd /workspace/planc
tmux kill-session -t =prow 2>/dev/null; tmux kill-session -t =p1 2>/dev/null; sleep 1
for p in $(pgrep -f "code/pepbench_eval.py run|code/train_c.py|code/diag_eval.py"); do kill $p 2>/dev/null; done; sleep 3; rm -rf /dev/shm/planc_eval
bash scripts/mps.sh | tail -1
tmux new-session -d -s p1 "source scripts/env.sh; export HF_HUB_OFFLINE=1; python scripts/p1.py --capacity ${1:-10} --train-weight 4 --train-max 2 > logs/p1_main.log 2>&1"
sleep 15; tail -n 4 logs/p1/scheduler.log; cat logs/p1_main.log
