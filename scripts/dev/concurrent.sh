#!/bin/bash
# total speed of several runs at once: concurrent.sh TAG STEPS CONFIG...
source /workspace/planc/scripts/env.sh; T=$1; S=$2; shift 2; rm -rf runs/*_$T; P=""
for c in "$@"; do i=$((i+1)); cp configs/$c.json tmp/$T$i.json; sed -i "s/\"name\": \"[^\"]*\"/\"name\": \"$c-$i\"/; s/\"log_every\": 200/\"log_every\": 100/" tmp/$T$i.json; python code/train_c.py --config tmp/$T$i.json --max-steps $S --tag $T --workers 3 > /dev/null 2>&1 & done; wait
python - "$T" <<'PY'
import glob, json, sys
t = 0
for f in sorted(glob.glob(f"runs/*_{sys.argv[1]}/log.jsonl")):
    r = [json.loads(x) for x in open(f)][1:-1]
    s, k = sum(x["steps_per_s"] for x in r) / len(r), sum(x["tokens_per_s"] for x in r) / len(r); t += k
    print(f.split("/")[1], round(s, 1), "steps/s", round(k / 1e3), "k tokens/s")
print("total", round(t / 1e3), "k tokens/s")
PY
rm -rf runs/*_$T
