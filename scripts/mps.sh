#!/bin/bash
# NVIDIA multi-process service: lets several small jobs share the GPU. Started once.
mkdir -p /tmp/nvidia-mps /tmp/nvidia-log; export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
echo get_server_list | timeout 5 nvidia-cuda-mps-control > /dev/null 2>&1 || nvidia-cuda-mps-control -d; sleep 1; echo get_server_list | timeout 5 nvidia-cuda-mps-control && echo "MPS running"
