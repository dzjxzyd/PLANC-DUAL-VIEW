#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/box.sh"
# push code and scripts to the GPU box (never touches run outputs there; results come back with pull.sh)
S="ssh -i $BOX_KEY -o BatchMode=yes -p $BOX_PORT"; D=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); H=$BOX_HOST
$S $H "tmux has-session -t =p1b" 2>/dev/null && { echo "P1b is running: its code must not change under it. Use sync_p2.sh"; exit 1; }
(cd $D; echo "g$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- code || echo +)" > code/COMMIT)
rsync -az --delete --exclude __pycache__ -e "$S" $D/code $D/scripts $D/spec $D/configs $H:/workspace/planc/ 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
exit 0
