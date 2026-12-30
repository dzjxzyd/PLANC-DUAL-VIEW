#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/box.sh"
# Run on Sonic: wait until the scheduler log on the GPU box shows one of the given patterns, a failure, a stop or the end; print what happened. watch.sh 'PATTERN' [skip N failures]
K="ssh -i $BOX_KEY -o BatchMode=yes -o ConnectTimeout=20 -p $BOX_PORT $BOX_HOST"; n=0; lost=0
while true; do
  s=$($K "cd /workspace/planc; grep -cE '$1' logs/p1/scheduler.log; grep -c FAILED logs/p1/scheduler.log; ls results/STOP results/P1_DONE 2>/dev/null | wc -l; tmux has-session -t =p1 2>/dev/null && echo up || echo down" 2>/dev/null | tr '\n' ' ')
  read a f e u <<< "$s"
  if [ -z "$u" ]; then lost=$((lost + 1)); [ $lost -ge 20 ] && { echo "GPU box not reachable for 20 minutes"; exit; }; else lost=0
    [ "$a" -gt 0 ] || [ "$f" -gt "${2:-0}" ] || [ "$e" -gt 0 ] || [ "$u" = down ] && { echo "matched=$a failures=$f stop_or_done=$e scheduler=$u"; $K "cd /workspace/planc; tail -n 12 logs/p1/scheduler.log; cat results/STOP results/P1_DONE 2>/dev/null; true" 2>/dev/null; exit 0; }
  fi
  n=$((n + 1)); [ $((n % 30)) = 0 ] && "$(dirname "${BASH_SOURCE[0]}")/pull.sh" > /dev/null 2>&1
  sleep 60
done
