#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/box.sh"
# push code, scripts and configs for the full-scale run into their own folder on the GPU box; the small round goes on with its own copy
S="ssh -i $BOX_KEY -o BatchMode=yes -p $BOX_PORT"; D=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); H=$BOX_HOST
(cd $D; echo "g$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- code || echo +)" > code/COMMIT)
rsync -az --delete --exclude __pycache__ -e "$S" $D/code $D/scripts $D/configs $H:/workspace/planc/p2code/ 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
exit 0
