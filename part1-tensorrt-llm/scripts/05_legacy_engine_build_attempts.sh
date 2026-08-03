#!/usr/bin/env bash
# Documents (and reproduces the failure of) the two "classic" checkpoint
# conversion / engine build paths that the assessment brief describes. Both
# are EXPECTED TO FAIL on TensorRT-LLM 1.3.0rc22 — the TensorRT backend and
# every CLI/script built around it were removed as of the 1.2 release. This
# script exists for transparency/reproducibility of the troubleshooting log
# (DOCUMENTATION.md §1.2 and §1.7), not as a working build step.
#
# The actual, working path is scripts/07_serve_model.sh.
set -uo pipefail  # deliberately no -e: failures here are expected and logged, not fatal

echo "=== Attempt 1: trtllm-build (expected: command not found) ==="
if command -v trtllm-build >/dev/null 2>&1; then
  trtllm-build \
    --hf-model-dir ./models/qwen3.5-9b \
    --output_dir engines/qwen3.5-9b-fp16-bs1-seq4k \
    --dtype float16 \
    --max-batch-size 1 \
    --max-input-len 4096 \
    --max-output-len 512
else
  echo "trtllm-build: command not found (removed in TensorRT-LLM >= 1.2 — PyTorch is now the sole backend)"
fi

echo
echo "=== Attempt 2: legacy convert_checkpoint.py from a pre-1.2 TensorRT-LLM commit ==="
echo "(expected: fails against the 1.3.0rc22 tensorrt_llm package's current internal APIs)"

LEGACY_COMMIT="ca88df0a400515b8206a19eb30cd047eb7661035"
if [ ! -d TensorRT-LLM ]; then
  git clone https://github.com/triton-inference-server/TensorRT-LLM.git
fi
git -C TensorRT-LLM checkout "${LEGACY_COMMIT}"

python3 TensorRT-LLM/examples/models/core/qwen/convert_checkpoint.py \
  --model_dir ./models/qwen3.5-2b \
  --output_dir ./models/qwen3.5-2b-engine \
  --dtype bfloat16 \
  --tp_size 1 \
  --pp_size 1 \
  --workers 4 \
  --use_parallel_embedding || \
  echo "convert_checkpoint.py failed: script predates the installed tensorrt_llm package's current API."
