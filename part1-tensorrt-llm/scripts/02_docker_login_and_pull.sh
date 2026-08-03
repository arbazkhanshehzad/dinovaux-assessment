#!/usr/bin/env bash
# Authenticates to NVIDIA's NGC container registry and pulls the TensorRT-LLM
# release image this whole assessment is pinned to. See DOCUMENTATION.md §1.1
# and §1.5 for the version-pinning rationale.
#
# Requires NGC_API_KEY to be set in the environment (never hardcode it):
#   export NGC_API_KEY="<your NGC personal API key>"
set -euo pipefail

: "${NGC_API_KEY:?Set NGC_API_KEY in your environment before running this script}"

echo "${NGC_API_KEY}" | docker login nvcr.io --username '$oauthtoken' --password-stdin

sudo docker pull nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22
