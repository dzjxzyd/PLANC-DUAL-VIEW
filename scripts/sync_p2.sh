#!/bin/bash
# push code, scripts and configs for the full-scale run into their own folder on the GPU box; the small round goes on with its own copy
S="ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -p 22"; D=/home/people/duz/project/peptide-llm/PLANC-DUAL; H=root@203.0.113.1
(cd $D; echo "g$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- code || echo +)" > code/COMMIT)
rsync -az --delete --exclude __pycache__ -e "$S" $D/code $D/scripts $D/configs $H:/workspace/planc/p2code/ 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
exit 0
