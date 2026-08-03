#!/usr/bin/env bash
# Equivalent of 08_client_inference.py as a raw curl call against the
# OpenAI-compatible endpoint. See DOCUMENTATION.md §1.4 for the
# sampling-parameter explanations.
set -euo pipefail

HOST="${HOST:-http://localhost:8000}"

curl -s "${HOST}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "qwen3.5",
        "messages": [
          {"role": "user", "content": "Explain KV-cache paging in one paragraph."}
        ],
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "stream": false
      }' | python3 -m json.tool 2>/dev/null || cat
