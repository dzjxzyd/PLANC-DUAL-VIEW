# Clean environment for every process on the GPU box. The NVIDIA container switches TF32 on (so "FP32" would silently be reduced
# precision) and puts its own torch libraries on the search path of the venv's torch; both are removed here (found in plan A).
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE LD_LIBRARY_PATH LIBRARY_PATH TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION TORCHINDUCTOR_CUTLASS_DIR PYTHONPATH PYTORCH_HOME
export PLANC=/workspace/planc PATH=/workspace/planc/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HOME=/workspace/planc/hf_home HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore
export PYTHONUNBUFFERED=1 USE_HUB_KERNELS=0
cd /workspace/planc
