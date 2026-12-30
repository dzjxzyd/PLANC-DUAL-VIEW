#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/box.sh"
# run one command on the GPU box in the clean environment (scripts/env.sh)
exec ssh -i $BOX_KEY -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $BOX_PORT $BOX_HOST "source /workspace/planc/scripts/env.sh; $*" 2> >(grep -v -E "^Welcome to vast|^Have fun" >&2)
