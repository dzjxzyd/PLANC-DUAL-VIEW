#!/bin/bash
# Run on Sonic: waits for a line in the log of the full-scale run. watch_p2.sh 'PATTERN' [skip N failures]
# Also returns when a job failed, a training diverged or has written nothing for 20 minutes, the scheduler stopped to ask, finished or is gone. Pulls the results every 30 minutes.
K="ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -p 22 root@203.0.113.1"; n=0; lost=0
while true; do
  s=$($K "cd /workspace/planc; grep -cE '$1' logs/p2/scheduler.log; grep -c FAILED logs/p2/scheduler.log; ls results/STOP_P2 results/P2_DONE 2>/dev/null | wc -l; cat runs/*_full_s0/log.jsonl | grep -c diverged; for d in runs/*_full_s0/; do [ -e \${d%/}.pt ] || find \$d/log.jsonl -mmin +20; done | wc -l; tmux has-session -t =p2 2>/dev/null && echo up || echo down" 2>/dev/null | tr '\n' ' ')
  read a f e d z u <<< "$s"
  if [ -z "$u" ]; then lost=$((lost + 1)); [ $lost -ge 20 ] && { echo "GPU box not reachable for 20 minutes"; exit; }; else lost=0
    [ "$a" -gt 0 ] || [ "$f" -gt "${2:-0}" ] || [ "$e" -gt 0 ] || [ "$d" -gt 0 ] || [ "$z" -gt 0 ] || [ "$u" = down ] && { echo "matched=$a failures=$f stop_or_done=$e diverged=$d silent=$z scheduler=$u"; $K "cd /workspace/planc; date -u; tail -n 12 logs/p2/scheduler.log; for d in runs/*_full_s0/; do tail -n 1 \$d/log.jsonl; done; cat results/STOP_P2 results/P2_DONE 2>/dev/null; true" 2>/dev/null; exit 0; }
  fi
  n=$((n + 1)); [ $((n % 30)) = 0 ] && /home/people/duz/project/peptide-llm/PLANC-DUAL/scripts/pull.sh > /dev/null 2>&1
  sleep 60
done
