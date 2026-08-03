#!/usr/bin/env bash
# Launches an interactive TensorRT-LLM container with GPU access and the
# workspace bind-mounted. Used for model download, quantization experiments,
# and ad-hoc debugging. See DOCUMENTATION.md §1.1 for a per-flag explanation.
set -euo pipefail

HOST_WORKSPACE="${HOST_WORKSPACE:-$HOME/Nvidia_Tensor_RT/workspace}"
mkdir -p "${HOST_WORKSPACE}"

sudo docker run --rm -it \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --gpus=all \
  -v "${HOST_WORKSPACE}:/app/tensorrt_llm/workspace" \
  nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22
