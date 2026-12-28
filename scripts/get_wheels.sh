#!/bin/bash
# download the wheels listed in scripts/wheels.txt (sha256 url filename) from PyPI, check them, install them into venv/ without an index
cd /workspace/planc; mkdir -p wheels
one() { for i in 1 2 3 4 5 6; do echo "$1  wheels/$3" | sha256sum -c --status 2>/dev/null && { echo "ok $3"; return; }; curl -s -L -C - --speed-limit 50000 --speed-time 15 -o "wheels/$3" "$2"; done; echo "$1  wheels/$3" | sha256sum -c --status && echo "ok $3" || echo "FAILED $3"; }
export -f one; xargs -P 10 -L 1 bash -c 'one $0 $1 $2' < scripts/wheels.txt
[ "$(ls wheels/*.whl | wc -l)" = "$(wc -l < scripts/wheels.txt)" ] || { echo "missing wheels"; exit 1; }
sed -n 's/.* //p' scripts/wheels.txt | sed 's/^/wheels\//' > tmp/wheel_files.txt
env -u LD_LIBRARY_PATH -u PYTHONPATH venv/bin/python -m pip install -q --no-index --no-deps -r tmp/wheel_files.txt
env -u LD_LIBRARY_PATH -u PYTHONPATH -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE venv/bin/python -c "import torch,rdkit,transformers,sklearn,peft;print(torch.__version__,torch.cuda.is_available(),torch.version.cuda,rdkit.__version__,transformers.__version__)"
