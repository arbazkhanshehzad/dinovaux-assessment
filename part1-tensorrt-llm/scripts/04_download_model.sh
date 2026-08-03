#!/usr/bin/env bash
# Downloads the Qwen3.5 checkpoints from Hugging Face into the mounted
# workspace. Run this INSIDE the container started by 03_run_dev_container.sh.
# See DOCUMENTATION.md §1.2.
#
# Requires HF_TOKEN to be set in the environment (never hardcode it):
#   export HF_TOKEN="<your Hugging Face access token>"
set -euo pipefail

: "${HF_TOKEN:?Set HF_TOKEN in your environment before running this script}"

MODEL_REPO="${1:-Qwen/Qwen3.5-9B}"
LOCAL_DIR="${2:-./workspace/models/$(basename "${MODEL_REPO,,}")}"

hf download "${MODEL_REPO}" --local-dir "${LOCAL_DIR}" --token "${HF_TOKEN}"

echo "Downloaded ${MODEL_REPO} -> ${LOCAL_DIR}"
