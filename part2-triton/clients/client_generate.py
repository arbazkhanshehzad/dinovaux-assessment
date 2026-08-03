"""
Simplest client: plain HTTP POST against Triton's `generate` endpoint.

Triton's generate endpoint takes input tensor names as flat top-level JSON keys, which
map directly to the inputs declared in the llmapi config.pbtxt. No tritonclient
dependency, no tensor construction — useful as the reference for what the wire protocol
actually looks like.

Works against either deployment (the multimodal repository is a superset — it serves
text-only requests through the same code path):
    --model qwen3.5-2b-trt   (text repository,       default)
    --model qwen3.5-2b-vl    (multimodal repository)

See DOCUMENTATION.md §2.4 for captured output and sampling-parameter rationale.

ON --stop: Qwen3.5 is a reasoning model that reliably answers correctly and then keeps
going — re-opening <think> blocks, inventing follow-up questions, and (on the multimodal
path, which applies a chat template) emitting literal `user` / `assistant` role markers.
max_tokens alone is not an output-shaping strategy: without a stop condition every
response costs its full token budget. See §2.4 obs. 0 and §2.8 #18. Candidates to try
against your checkpoint's tokenizer:
    --stop '<|im_end|>' --stop '<|endoftext|>'
    --stop $'\\nuser' --stop $'\\nassistant'      # blunt, but catches the chat run-on

Usage:
    python client_generate.py --prompt "Explain KV-cache paging in two sentences."
    python client_generate.py --prompt "..." --stop '<|im_end|>' --max-tokens 256
    python client_generate.py --model qwen3.5-2b-vl --url http://localhost:8000 --prompt "..."
"""

import argparse
import json
import sys

import requests


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="qwen3.5-2b-trt",
                   help="qwen3.5-2b-trt (text) or qwen3.5-2b-vl (multimodal)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=None,
                   help="Set for reproducible output; omit for sampled variation")
    p.add_argument("--stop", action="append", default=[],
                   help="Stop string. Repeatable. See the note in this file's docstring.")
    p.add_argument("--include-prompt", action="store_true",
                   help="Echo the prompt back in text_output (server default)")
    p.add_argument("--raw", action="store_true",
                   help="Print the full JSON response instead of just text_output")
    args = p.parse_args()

    payload = {
        "text_input": args.prompt,
        "sampling_param_max_tokens": args.max_tokens,
        "sampling_param_temperature": args.temperature,
        "sampling_param_top_p": args.top_p,
        # Without this the response redundantly repeats the prompt — see §2.4 obs. 2
        "sampling_param_exclude_input_from_output": not args.include_prompt,
    }
    if args.seed is not None:
        payload["sampling_param_seed"] = args.seed
    if args.stop:
        # TYPE_STRING with dims [-1] — a JSON list maps to the 1-D tensor.
        payload["sampling_param_stop"] = args.stop

    endpoint = f"{args.url}/v2/models/{args.model}/generate"
    try:
        r = requests.post(endpoint, json=payload, timeout=600)
    except requests.exceptions.ConnectionError:
        sys.exit(f"error: cannot reach {endpoint}\n"
                 f"       Is the server up, and are its ports published? (§2.8 #12)")

    if r.status_code != 200:
        # Triton returns backend exceptions in the body; show it rather than a bare code.
        sys.exit(f"error: HTTP {r.status_code} from {endpoint}\n{r.text}")

    body = r.json()
    print(json.dumps(body, indent=2) if args.raw
          else body.get("text_output", json.dumps(body, indent=2)))


if __name__ == "__main__":
    main()
