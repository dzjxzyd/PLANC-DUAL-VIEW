#!/bin/bash
# Hugging Face downloads (public files, no token), with the container's own huggingface_hub
P=/workspace/planc; cd $P; export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=$P/hf_home
go() { tmux has-session -t "=$1" 2>/dev/null || tmux new-session -d -s "$1" "bash -c '$2' > $P/logs/setup_$1.log 2>&1; echo EXIT \$? >> $P/logs/setup_$1.log"; }
go hf_uniparc "hf download dzjxzyd/UniParc_len_0_50 --repo-type dataset --revision eb7ae77c35b636bfe3176cb17272f4b9dcc4b241 --local-dir data/uniparc; ls -la data/uniparc"
go hf_models "hf download dzjxzyd/PepBERT-large-UniParc --revision 7b0cbb2f925d05c9fca42c63c1712f94200fdb41 --local-dir third_party/pepbert; hf download facebook/esm2_t6_8M_UR50D --include \"*.json\" \"*.txt\" \"model.safetensors\" --local-dir third_party/esm2_t6_8M_UR50D; ls -la third_party/pepbert third_party/esm2_t6_8M_UR50D"
go hf_bench "hf download jiahuizhang/PepBenchData --repo-type dataset --include \"PepBenchData-50/*\" --exclude \"*.pt\" --exclude \"*.npz\" --local-dir data/PepBenchData; du -sh data/PepBenchData; ls data/PepBenchData/PepBenchData-50 | wc -l"
