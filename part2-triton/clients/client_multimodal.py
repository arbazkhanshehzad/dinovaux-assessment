"""
Multimodal (vision-language) client for the Qwen3.5 VL deployment.

Sends an image or video alongside the text prompt. The `image_url` / `video_url` input
tensors carry a container-side path or an http(s) URL; the backend resolves them through
tensorrt_llm's default_multimodal_input_loader, which applies the chat template and
inserts the vision placeholder tokens the model's input processor expects.

Targets the SEPARATE multimodal repository (§2.9), which the text repository does not serve:
    --model qwen3.5-2b-vl

Only one of the two servers can hold the GPU at a time on a single 24 GB card, so this
defaults to port 8000 like every other client. Change --url only if you published different
host ports.

ON --stop: strongly recommended here. Routing through the loader puts the prompt in chat
format, so when Qwen3.5 fails to emit a terminating token it continues into the next turn
and the detokenizer renders the role markers as literal text (`...expression.user\\nThe user
wants to know...`). See §2.8 #18. Candidates to try against your tokenizer:
    --stop '<|im_end|>' --stop '<|endoftext|>'

See DOCUMENTATION.md §2.9 for the A/B evidence that the image is genuinely attended to.

Usage:
    python client_multimodal.py --prompt "Describe this image in one sentence." \\
        --image /opt/tritonserver/workspace/samples/demo.jpg

    python client_multimodal.py --prompt "What is written on the sign?" \\
        --image https://example.com/sign.png --max-tokens 256 --stop '<|im_end|>'

    # The negative control from §2.9 — same prompt with and without the image.
    python client_multimodal.py --prompt "Describe this image in one sentence." \\
        --image .../demo.jpg --temperature 0 --ab-test
"""

import argparse
import json
import sys

import requests


def build_payload(args, with_media: bool) -> dict:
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
        # TYPE_STRING with dims [-1] — a JSON list maps onto the 1-D tensor.
        payload["sampling_param_stop"] = args.stop
    if with_media:
        if args.image:
            payload["image_url"] = args.image
        else:
            payload["video_url"] = args.video
    return payload


def post(args, payload: dict) -> str:
    endpoint = f"{args.url}/v2/models/{args.model}/generate"
    try:
        r = requests.post(endpoint, json=payload, timeout=600)
    except requests.exceptions.ConnectionError:
        sys.exit(f"error: cannot reach {endpoint}\n"
                 f"       Is the multimodal server running? It and the text server cannot "
                 f"both hold the GPU (§2.9).")
    if r.status_code != 200:
        # Triton reports backend exceptions in the body; surface it, not a bare code.
        sys.exit(f"error: HTTP {r.status_code} from {endpoint}\n{r.text}")
    body = r.json()
    return json.dumps(body, indent=2) if args.raw else body.get("text_output", "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="qwen3.5-2b-vl")
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", action="append", default=[],
                   help="Container-side path or URL. Repeatable for several images.")
    p.add_argument("--video", action="append", default=[],
                   help="Container-side path or URL. Mutually exclusive with --image.")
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
    p.add_argument("--ab-test", action="store_true",
                   help="Also send the identical request WITHOUT the media tensor and print "
                        "both. Identical outputs mean the media is being ignored (§2.9).")
    args = p.parse_args()

    # The backend takes a single `modality` per request; fail here, not server-side.
    if args.image and args.video:
        sys.exit("error: pass --image or --video, not both.")
    if not args.image and not args.video:
        sys.exit("error: pass at least one --image or --video "
                 "(use client_generate.py for text-only requests).")

    if not args.ab_test:
        print(post(args, build_payload(args, with_media=True)))
        return

    if args.temperature != 0:
        print("note: --ab-test is only conclusive at --temperature 0, so that the media "
              "tensor is the sole variable.\n", file=sys.stderr)

    with_media = post(args, build_payload(args, with_media=True))
    without = post(args, build_payload(args, with_media=False))

    print("=== WITH media ===")
    print(with_media)
    print("\n=== WITHOUT media (negative control) ===")
    print(without)
    print("\n=== verdict ===")
    if with_media.strip() == without.strip():
        # A model asked to "describe this image" will invent one, so a plausible-looking
        # answer proves nothing on its own. Two identical answers mean the tensor is
        # not reaching the model.
        print("IDENTICAL — the media tensor is NOT reaching the model. See §2.9.")
        sys.exit(1)
    print("Outputs differ — the media tensor is reaching the model.")


if __name__ == "__main__":
    main()
