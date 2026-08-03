"""
Python client for the trtllm-serve OpenAI-compatible endpoint started by
07_serve_model.sh. Supports plain text prompts and multimodal (image + text)
prompts. See DOCUMENTATION.md §1.4 for the sampling-parameter explanations —
fill in real --temperature/--top-p/--max-tokens values used during your test
run before treating this as the final submission.

Usage:
    python 08_client_inference.py --prompt "Explain KV-cache paging in one paragraph."
    python 08_client_inference.py --prompt "Describe this image." --image path/or/url/to/image.jpg
"""

import argparse
import base64
import mimetypes

import requests


def build_messages(prompt: str, image: str | None) -> list[dict]:
    if not image:
        return [{"role": "user", "content": prompt}]

    if image.startswith("http://") or image.startswith("https://"):
        image_url = image
    else:
        mime, _ = mimetypes.guess_type(image)
        with open(image, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        image_url = f"data:{mime or 'image/jpeg'};base64,{encoded}"

    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://localhost:8000")
    parser.add_argument("--model", default="qwen3.5")
    parser.add_argument("--prompt", default="Write a small paragraph about why RAM prices will increase")
    parser.add_argument("--image", default=None, help="Local path or URL to an image")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": build_messages(args.prompt, args.image),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "stream": args.stream,
    }

    resp = requests.post(
        f"{args.host}/v1/chat/completions",
        json=payload,
        stream=args.stream,
        timeout=120,
    )
    resp.raise_for_status()

    if args.stream:
        for line in resp.iter_lines():
            if line:
                print(line.decode("utf-8"))
    else:
        data = resp.json()
        print(data["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
