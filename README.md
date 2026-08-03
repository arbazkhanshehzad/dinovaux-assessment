# Qwen3.5 on TensorRT-LLM and Triton Inference Server

Submission for the Agentic AI Engineer programming assessment.

- **Part 1** — run Qwen3.5 with TensorRT-LLM → [`part1-tensorrt-llm/DOCUMENTATION.md`](part1-tensorrt-llm/DOCUMENTATION.md)
- **Part 2** — serve it through Triton Inference Server → [`part2-triton/DOCUMENTATION.md`](part2-triton/DOCUMENTATION.md)

---

## Executive summary — read this first

**The workflow the assessment describes no longer exists.** The brief specifies the classic
TensorRT-LLM pipeline: convert an HF checkpoint → `trtllm-build` a compiled `.engine` → serve that
engine through Triton's `tensorrtllm_backend`, verifying that the backend version matches the
version that built the engine.

As of TensorRT-LLM **1.2**, the TensorRT backend was removed outright. `trtllm-build`,
`trtllm-refit`, `trtllm-prune`, `LLM(backend="tensorrt")` and every per-model
`convert_checkpoint.py` were deleted; PyTorch is now the sole execution backend, and the Hugging
Face checkpoint is loaded and optimised directly at runtime. **No engine artifact can be produced
for any model on any current release.**

Three consequences run through both parts of this submission:

1. **There is no engine, so there is no "engine version vs. backend version" to reconcile.** The
   compatibility question collapses to a different one: *does the TensorRT-LLM version inside the
   serving container support Qwen3.5?* Both parts are pinned to `1.3.0rc22`, the version that
   does.
2. **Triton's standard `inflight_batcher_llm` ensemble — the five-component layout the brief asks
   for — is unusable.** Both of its backends (`tensorrtllm` C++ and `python`) reach
   `tensorrt_llm.bindings.executor.Executor(gpt_model_path, …)`, which requires a compiled engine.
   The layout that *can* serve Qwen3.5 (`llmapi`) is deliberately a single model, not an ensemble.
   Both are documented; the working one is deployed.
3. **Nothing here was fabricated to fit the brief.** Where a requirement could not be met as
   written, the attempt, the failure, and the reason are recorded, and the working alternative is
   documented alongside it.

## What works

| | Status |
|---|---|
| Qwen3.5-2B via `trtllm-serve` (Part 1) | ✅ Serving, OpenAI-compatible API, text + image tested |
| Qwen3.5-2B via Triton + TensorRT-LLM backend (Part 2) | ✅ `READY`, HTTP/gRPC/metrics on 8000/8001/8002, inference verified |
| Qwen3.5-**9B** (the assessment's stated target) | ❌ Does not fit 24 GB at FP16. FP8 quantization succeeded (~21 GB) but crashed on load in a TensorRT-LLM weight-mapper bug specific to Qwen3.5's `linear_attn` layers — [Part 1 §1.7](part1-tensorrt-llm/DOCUMENTATION.md) |
| `trtllm-build` engine compilation | ❌ Command removed in TRT-LLM ≥ 1.2; the legacy per-model converters also never supported Qwen3.5's architecture |
| Triton `inflight_batcher_llm` ensemble | ❌ Engine-dependent by construction. Configured and fully explained in [Part 2 §2.2b](part2-triton/DOCUMENTATION.md), but cannot load |
| Token streaming (decoupled mode) | ⚠️ **Open.** `decoupled: True` applies and the backend has a streaming code path, but both HTTP and gRPC return one response containing the full generation. Seven hypotheses tested and eliminated; root cause not isolated — [Part 2 §2.5](part2-triton/DOCUMENTATION.md) |
| Triton-level request batching | ❌ Unimplemented on the `llmapi` path — NVIDIA's own template comment cites JIRA-4496. Concurrency is still handled by the TensorRT-LLM scheduler |

**Qwen3.5-2B is a substitute for the assessment's 9B target**, selected so that Parts 1 and 2 have
a genuinely running end-to-end deployment rather than none. The 9B investigation is documented in
full; it was blocked by a bug in TensorRT-LLM, not abandoned.

## Hardware

| Item | Value |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 4090, 24 GB VRAM |
| GPUs used | 1 (no tensor or pipeline parallelism) |
| Host | Ubuntu, Docker + NVIDIA Container Toolkit |

## Versions

| Component | Part 1 | Part 2 |
|---|---|---|
| Base image | `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22` | `nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3` |
| Triton Inference Server | — | `2.71.0` |
| TensorRT-LLM | `1.3.0rc22` | `1.2.1` bundled → **upgraded to `1.3.0rc22`** |
| Execution backend | PyTorch | PyTorch |
| Triton backend | — | `python` (not the compiled `libtriton_tensorrtllm.so`) |
| `transformers` | `5.5.4` | `4.57.3` bundled → **upgraded to `5.5.4`** |
| `torch` | `2.12.0a0+5aff3928d8.nv26.05` | `2.10.0a0+b4e4ee81d3.nv25.12` → **`2.11.0+cu130`** |
| Model | `Qwen/Qwen3.5-2B` (HF checkpoint, FP16, no engine) | same |

Exact resolved package set: [`part2-triton/pip-freeze.txt`](part2-triton/pip-freeze.txt).

The Triton image required three separate repairs before it could serve anything — a broken
`openai` dependency in the stock image, the TensorRT-LLM/`transformers` version pair, and a
file-ownership clash between two CUTLASS DSL wheels. All three are captured in
[`part2-triton/Dockerfile`](part2-triton/Dockerfile) with the reasoning for each.

## Repository structure

```
├── README.md
├── part1-tensorrt-llm/
│   ├── DOCUMENTATION.md          # Deliverables 1.1 – 1.5, 1.7
│   └── scripts/                  # Deliverable 1.6
├── part2-triton/
│   ├── DOCUMENTATION.md          # Deliverables 2.1 – 2.8 + reproducibility
│   ├── model_repository/         # Deliverable 2.2 — the deployed llmapi layout
│   ├── model_repository_ensemble/#   …and the ensemble layout, configured but unrunnable
│   ├── clients/                  # Deliverable 2.6
│   ├── scripts/                  # Build, install, launch, smoke-test
│   ├── Dockerfile                # Reproducible build of the working environment
│   └── pip-freeze.txt
└── evidence/                     # Terminal logs, indexed in evidence/README.md
```

Both parts follow the same shape: a scope note on what the assessment asked for versus what the
tooling now permits, the numbered deliverables, a reproducibility/version-pinning section, and an
issues log. Part 2 additionally carries a chronological **investigation log (Steps 0–9)** ahead of
its deliverables, because the path to a working server there was a sequence of diagnosed failures
and the reasoning at each step is the substance of the work.

> **Note on the deliverable list.** The brief's Part 2 table defines only 2.1, 2.2, 2.3 and 2.8;
> deliverables 2.4, 2.5, 2.6 and 2.7 are referenced in the submission-structure tree but their
> description rows are missing from the table (the same defect drops the rows for 1.5 and 1.6 in
> Part 1). Only 2.6 is unambiguous from the tree. Part 2 covers the four defined deliverables as
> specified, and treats client inference, streaming/decoupled mode, and observability as the most
> probable intent of the remaining three.

## Reproducing

### Part 1 — TensorRT-LLM standalone

```bash
cd part1-tensorrt-llm/scripts
./01_setup_container_toolkit.sh                 # once per host
export NGC_API_KEY=...  && ./02_docker_login_and_pull.sh
./03_run_dev_container.sh                       # interactive shell, GPU + workspace mounted
# inside the container:
export HF_TOKEN=...     && ./04_download_model.sh Qwen/Qwen3.5-2B
./07_serve_model.sh background ./workspace/models/qwen3.5-2b
./09_client_curl.sh
```

### Part 2 — Triton

```bash
cd part2-triton
docker build -t triton-qwen35:trtllm-1.3.0rc22 .

docker run --rm -it --gpus=all \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v ~/Nvidia_Tensor_RT/workspace:/opt/tritonserver/workspace \
  triton-qwen35:trtllm-1.3.0rc22 \
  tritonserver --model-repository=/opt/tritonserver/workspace/triton_model_repo

# then, from the host:
python clients/client_generate.py --prompt "What is the capital of France?"
./clients/curl_examples.sh
```

Point `model_repository/qwen3.5-2b-trt/1/model.yaml` at your checkpoint path before launching.

## Credentials

No API keys or tokens appear in this repository. NGC and Hugging Face credentials are read from
the `NGC_API_KEY` and `HF_TOKEN` environment variables.
