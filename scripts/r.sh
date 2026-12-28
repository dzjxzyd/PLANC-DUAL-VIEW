#!/bin/bash
# run one command on the GPU box in the clean environment (scripts/env.sh)
exec ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 22 root@203.0.113.1 "source /workspace/planc/scripts/env.sh; $*" 2> >(grep -v -E "^Welcome to vast|^Have fun" >&2)
