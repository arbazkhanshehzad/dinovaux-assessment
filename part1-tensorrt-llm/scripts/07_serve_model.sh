#!/usr/bin/env bash
# Serves a Qwen3.5 checkpoint via TensorRT-LLM's PyTorch backend. This IS the
# engine-compilation-equivalent step for this TensorRT-LLM release — see
# DOCUMENTATION.md §1.3 for why there is no separate `trtllm-build` step and
# a full per-flag explanation.
#
# Usage:
#   ./07_serve_model.sh foreground [model_dir]   # run inside an already-started dev container
#   ./07_serve_model.sh background [model_dir]   # start a new, persistent, detached container
set -euo pipefail

MODE="${1:-foreground}"
MODEL_DIR="${2:-./workspace/models/qwen3.5-2b}"

SERVE_FLAGS=(
  --host 0.0.0.0
  --port 8000
  --backend pytorch
  --tp_size 1
  --max_batch_size 32
  --max_num_tokens 8192
  --max_seq_len 4096
  --kv_cache_free_gpu_memory_fraction 0.9
  --trust_remote_code
)

case "${MODE}" in
  foreground)
    # Run this INSIDE the container from 03_run_dev_container.sh.
    trtllm-serve "${MODEL_DIR}" "${SERVE_FLAGS[@]}"
    ;;
  background)
    # Starts a brand-new, detached, auto-restarting container whose main
    # process IS trtllm-serve (fixes the restart-loop bug — see §1.7, issue 8:
    # a bare `docker run -d` with no command exits immediately, so
    # --restart unless-stopped just restarts an empty container forever).
    HOST_WORKSPACE="${HOST_WORKSPACE:-$HOME/Nvidia_Tensor_RT/workspace}"
    sudo docker run -d \
      --restart unless-stopped \
      --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --gpus=all \
      -p 8000:8000 \
      -v "${HOST_WORKSPACE}:/app/tensorrt_llm/workspace" \
      --name trtllm-server \
      nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22 \
      trtllm-serve "${MODEL_DIR}" "${SERVE_FLAGS[@]}"
    echo "Started. Tail logs with: docker logs -f trtllm-server"
    ;;
  *)
    echo "Usage: $0 {foreground|background} [model_dir]" >&2
    exit 1
    ;;
esac
