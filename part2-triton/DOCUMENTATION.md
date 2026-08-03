# Part 2 — Serving Qwen3.5 with Triton Inference Server

Qwen3.5-2B served on Triton Inference Server through the TensorRT-LLM backend, on a single
RTX 4090. This document covers what I built, the five things that had to be fixed to get there,
and what is still broken.

The brief's Part 2 table defines deliverables 2.1, 2.2, 2.3 and 2.8. The submission tree in §5
also references 2.4–2.7, but the rows describing them are missing from the table (the same gap
drops 1.5 and 1.6 in Part 1). Only 2.6 is unambiguous from the tree — `clients/`. I have covered
the four specified deliverables as written and read 2.4/2.5/2.7 as client inference, streaming,
and observability, which is what §4.1 of the brief enumerates.

| Deliverable | Section |
|---|---|
| 2.1 Container setup and version compatibility | [§2](#2-the-compatibility-problem), [§3](#3-getting-it-to-load), [Appendix A](#appendix-b--flag-reference) |
| 2.2 Model repository | [§4](#4-the-model-repository), |
| 2.3 Server launch | [§5](#5-launching-and-querying-it), [Appendix A](#appendix-b--flag-reference) |
| 2.4 Client inference | [§5](#5-launching-and-querying-it) |
| 2.5 Streaming / decoupled mode | [§6](#6-streaming-a-positional-argument-that-rebound) |
| 2.6 Clients | [§7](#7-clients), [`clients/`](clients/) |
| 2.7 Observability and metrics | [§8](#8-observability-and-why-tritons-latency-numbers-lie) |
| 2.8 Issues encountered | [§10](#10-known-broken-carried-forward), [Appendix B](#appendix-c--chronology) |
| 2.9 Multimodal inference (beyond the brief) | [§9](#9-the-model-was-a-vlm-all-along) |

---

## 1. What runs today

| | |
|---|---|
| Model | `Qwen/Qwen3.5-2B`, Hugging Face checkpoint, FP16, no engine |
| Image | `triton-qwen35:trtllm-1.3.0rc22`, built from `nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3` |
| Triton | 2.71.0 |
| TensorRT-LLM | 1.3.0rc22 (upgraded from the bundled 1.2.1) |
| `transformers` / `torch` | 5.5.4 / 2.11.0+cu130 |
| Execution backend | PyTorch. Triton backend is `python`, not the compiled `libtriton_tensorrtllm.so` |
| Endpoints | HTTP 8000, gRPC 8001, Prometheus 8002 |
| Served model name | `qwen3.5-2b-trt` (text), `qwen3.5-2b-vl` (multimodal) |
| KV cache | 14.85 GiB / 1,271,328 tokens, 32 tokens per block, block reuse on |
| Peak GPU | ≈21.6 GiB of 24 GB |

```bash
docker build -t triton-qwen35:trtllm-1.3.0rc22 part2-triton/
cp -r part2-triton/triton_model_repo ~/{PWD}/workspace/
docker run --rm -it --gpus=all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -p 8000:8000 -p 8001:8001 -p 8002:8002 -v ~/{PWD}/workspace:/opt/tritonserver/workspace --name triton-qwen35 triton-qwen35:trtllm-1.3.0rc22
```

Full reproduction steps are in [§11](#11-reproducing-this).

### What works

Text generation, token-by-token streaming over HTTP SSE and gRPC, in-flight batching at 5.4× on
8 concurrent requests, Prometheus metrics, and vision-language inference on a second repository.

### What doesn't

| | |
|---|---|
| Qwen3.5-9B | Does not fit 24 GB at FP16; the FP8 path hits a TensorRT-LLM weight-mapper bug (Part 1 §1.7) |
| A clean dependency graph | `pip check` reports four unresolved conflicts. The server runs anyway — see [§10](#10-known-broken-carried-forward) |
| FlashAttention | Its CUDA extension is built against `torch 2.10`; falls back to native PyTorch attention |

---

## 2. The compatibility problem

The brief asks that the backend version match the TensorRT-LLM version used to build the Part 1
engine, and that I document how I verified it. There is no engine. TensorRT-LLM removed the
TensorRT backend outright in 1.2, making PyTorch the only execution backend, and `trtllm-serve`
now loads a Hugging Face checkpoint directly with no ahead-of-time artifact (Part 1 §1.2).

With no engine there is no engine-version/backend-version pair to reconcile. The question becomes:
**does the TensorRT-LLM inside the Triton container support Qwen3.5?** The answer is no, and
closing that gap is most of this document.

### Choosing the image

`nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3`, from NVIDIA's release notes.

| Tag component | Meaning |
|---|---|
| `26.07` | July 2026, the latest build available |
| `trtllm` | Bundles the TensorRT-LLM backend, which the assessment requires |
| `python` | Bundles the Python backend, which everything on the `llmapi` path needs |
| `py3` | Python 3 userspace |

I rejected `vllm` (wrong backend), plain `py3` (TF/PyTorch/ONNX/OpenVINO, no LLM backends),
`pyt-python-py3` (PyTorch + Python only), `py3-min` (base for custom builds), and `py3-igpu*`
(Jetson).

### What the container actually ships

```bash
docker run --rm -it --gpus=all -v ~/{PWD}/workspace:/workspace \
  nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3 bash
```

```console
root@dcefa73fecd4:/opt/tritonserver# pip show tensorrt_llm torch transformers
Name: tensorrt_llm      Version: 1.2.1
Name: torch             Version: 2.10.0a0+b4e4ee81d3.nv25.12
Name: transformers      Version: 4.57.3


root@dcefa73fecd4:/opt/tritonserver# cat TRITON_VERSION
2.71.0
```

The gap is three-dimensional, not one:

| Package | Triton `26.07-trtllm-python-py3` | Needed (Part 1's environment) | Problem |
|---|---|---|---|
| `tensorrt_llm` | 1.2.1 | 1.3.0rc22 | No `modeling_qwen3_5.py` before the 1.3 line |
| `torch` | `2.10.0a0+b4e4ee81d3.nv25.12` | `2.12.0a0+5aff3928d8.nv26.05` | Two minor versions apart, both NVIDIA-internal builds |
| `transformers` | 4.57.3 | 5.5.4 | A major version apart. 4.x cannot recognize `qwen3_5` at all |

Part 1 established that Qwen3.5 — `Qwen3_5ForConditionalGeneration`, with hybrid gated-DeltaNet
`linear_attn` layers — is only recognized by 1.3.0rc22.

### The templates the container ships

`/app/all_models/` provides two model-repository layouts:

- **`inflight_batcher_llm`** — the five-component ensemble the brief asks for. Its `tensorrt_llm`
  model loads a compiled engine from `${engine_dir}`, under either the C++ or the Python backend,
  so it cannot run on any current TensorRT-LLM release. The template still advertises a workflow
  the installed version cannot produce artifacts for.
- **`llmapi`** — a single model driving TensorRT-LLM's high-level `LLM` API against a Hugging Face
  checkpoint. No engine. This is the same path Part 1 proved working with `trtllm-serve`.

`llmapi` is what I deployed.

### Version compatibility, as verified

| Check | Command | Stock | After |
|---|---|---|---|
| Triton | `cat /opt/tritonserver/TRITON_VERSION` | 2.71.0 | unchanged |
| TensorRT-LLM | `pip show tensorrt_llm` | 1.2.1 — no Qwen3.5 support | **1.3.0rc22** — matches Part 1 |
| `transformers` | `pip show transformers` | 4.57.3 — `KeyError: 'qwen3_5'` | **5.5.4** — matches Part 1 |
| `torch` | `pip show torch` | `2.10.0a0+…nv25.12` | `2.11.0+cu130` |
| GPU visible to torch | `torch.cuda.is_available()` | — | `True`, RTX 4090 |

The reconciliation that matters is that the TensorRT-LLM version inside the
Triton container matches the version Part 1 proved runs Qwen3.5. That is the only version pairing
this architecture admits, because with no ahead-of-time engine the container that serves the model
is also the one that builds it, at load time.

The [`Dockerfile`](Dockerfile) encodes every repair below as ordered `RUN` steps.

---

## 3. Getting it to load

I started from a deliberately minimal `model.yaml` — no tuning parameters — so that each failure
would be attributable to one cause:

```yaml
model: /opt/tritonserver/workspace/models/qwen3.5-2b
backend: "pytorch"
tensor_parallel_size: 1
pipeline_parallel_size: 1
trust_remote_code: true

triton_config:
  max_batch_size: 0
  decoupled: False
```

```bash
mkdir -p /opt/tritonserver/workspace/triton_model_repo
cp -r /app/all_models/llmapi/tensorrt_llm /opt/tritonserver/workspace/triton_model_repo/
tritonserver --model-repository=/opt/tritonserver/workspace/triton_model_repo
```

Five failures followed, in order.

### 3.1 The stock image cannot load any model

More worked than I expected. Triton 2.71.0 started, allocated its pinned-memory (256 MB) and CUDA
(64 MB) pools, detected the 4090, loaded the Python backend, reached
`TRITONBACKEND_ModelInstanceInitialize: tensorrt_llm_0_0 (CPU device 0)`, parsed `model.yaml`
correctly, and TensorRT-LLM confirmed `Using LLM with PyTorch backend`. Then:

```text
[TRT-LLM] [E] Failed to initialize executor on rank 0: cannot import name 'PartReasoningText'
from 'openai.types.responses.response_content_part_added_event'

  File ".../tensorrt_llm/_torch/pyexecutor/py_executor.py", line 15, in <module>
    from tensorrt_llm.serve.responses_utils import get_steady_clock_now_in_seconds
  File ".../tensorrt_llm/serve/__init__.py", line 1, in <module>
    from .openai_disagg_server import OpenAIDisaggServer
ImportError: cannot import name 'PartReasoningText' ...
```

This has nothing to do with Qwen3.5. The `openai` SDK bundled in the image is older than the
version `tensorrt_llm` 1.2.1 requires. The import is not lazy: `py_executor.py` — the core PyTorch
executor — imports `tensorrt_llm.serve.responses_utils` at module scope on line 15, and
`serve/__init__.py` eagerly pulls in the entire OpenAI-compatible server stack. An unsatisfied
dependency of the disaggregated OpenAI server, which this deployment never touches, breaks the
executor every deployment needs.

Two packages in the published NGC image are mutually incompatible out of the box, for any model,
with the stock template.

```bash
pip install -U openai
```

Scoped to one pure-Python SDK — no `torch`, no `transformers`, no compiled code — so the next
failure would be unambiguous.

One line earlier in the same log, before the crash:

```text
You are using a model of type qwen3_5 to instantiate a model of type .
This is not supported for all configurations of models and can yield errors.
```

`transformers` 4.57.3 reads `qwen3_5` from `config.json` and has no class registered for it. That
became the next failure.

### 3.2 `transformers` 4.x cannot parse the config

With `openai` fixed, the executor got past module import, past `create_py_executor`, into
`PyTorchModelEngine` construction:

```text
File ".../tensorrt_llm/_torch/pyexecutor/config_utils.py", line 59, in load_pretrained_config
  model_config = transformers.AutoConfig.from_pretrained(
File ".../transformers/models/auto/configuration_auto.py", line 1360, in from_pretrained
  config_class = CONFIG_MAPPING[config_dict["model_type"]]
KeyError: 'qwen3_5'
```

Clean, single-cause, and everything upstream now works. But upgrading `transformers` alone will
not fix it, and Part 1 already proved that: `transformers` 5.x inside a TensorRT-LLM 1.2.x
environment fails with `ImportError: cannot import name 'AutoModelForVision2Seq'` (Part 1 §1.7
item 11) — that class was removed in the 5.x line and 1.2.x still imports it. Meanwhile 1.2.1 has
no `modeling_qwen3_5.py` at all.

So `transformers` and `tensorrt_llm` have to move together.

### 3.3 The upgrade is not surgical, and `--no-deps` cannot work

```bash
pip install "tensorrt_llm==999"   # deliberate failure, to list available versions
```

The published versions end at `1.3.0rc22, 1.3.0rc23` — there is no 1.3.1. I took `1.3.0rc22`
because it is the exact version Part 1 proved Qwen3.5-2B serves on, keeping both parts pinned to
one version. `rc23` offers no known benefit and would add an unvalidated variable.

```bash
pip install --dry-run "tensorrt_llm==1.3.0rc22"
```

~130 packages, and the interesting rows:

| Package | Installed | Would become | Concern |
|---|---|---|---|
| `torch` | `2.10.0a0+…nv25.12` | `2.11.0` | Replaces NVIDIA's CUDA-patched build with a stock PyPI wheel |
| `torchvision` | NVIDIA build | `0.26.0` | Same |
| `triton` (compiler) | bundled | `3.6.0` | Follows torch |
| `transformers` | 4.57.3 | `5.5.4` | Exactly Part 1's version — this is the fix |
| CUDA runtime | container-native | `cublas 13.1.0.3`, `cudnn-cu13 9.19`, `cufft 12.0`, `cusolver`, `cusparse`, `nvrtc 13.0.88`, `nvjitlink`, `nvshmem-cu13`, `cuda-toolkit 13.0.2` | An entire parallel CUDA 13 stack delivered through pip |
| `numpy` | container | `2.3.5` | Major-version-adjacent churn |
| `flash-attn-4` | — | `4.0.0b11` | A beta build |

NGC images ship PyTorch compiled by NVIDIA against that image's exact CUDA userspace — the
`a0+<sha>.nv25.12` suffix marks it. Overwriting it with a stock wheel plus a pip-delivered CUDA 13
stack is the classic route to a `torch` that imports and then dies at the first kernel launch.

The resolution also drags in `jupyterlab`, `notebook`, `ipykernel`, `librosa`, `scikit-learn`,
`numba`, `graphviz` and `mcp`. The `tensorrt_llm` wheel declares its dependencies very loosely,
which matters if you are planning a production deployment on it.

So before committing ~15 GB, I tried the cheap experiment: install `tensorrt_llm` without
dependencies, keep NVIDIA's torch, and upgrade `transformers` separately.

```bash
pip install --no-deps tensorrt_llm==1.3.0rc22
pip install transformers==5.5.4
python -c "import tensorrt_llm; print(tensorrt_llm.__version__)"
```

The hypothesis: `tensorrt_llm` ships compiled pybind11 bindings linked against libtorch, built
against `torch 2.11` while the container has 2.10. If libtorch's C++ ABI is compatible across that
gap, the import succeeds and NVIDIA's CUDA stack survives. It is not:

```text
File ".../tensorrt_llm/_utils.py", line 67, in <module>
  from tensorrt_llm.bindings import DataType, GptJsonConfig, LayerType
ImportError: .../libtensorrt_llm.so: undefined symbol: _ZNK3c1010TensorImpl15decref_pyobjectEv
```

That demangles to `c10::TensorImpl::decref_pyobject() const`, present in `torch 2.11` and absent
in 2.10. A textbook C++ ABI mismatch — TensorRT-LLM's compiled bindings are hard-tied to the exact
torch minor version they were built against.

pip's conflict report quantifies why the upgrade cannot be partially applied:

| `tensorrt_llm` 1.3.0rc22 requires | Triton 26.07 has |
|---|---|
| **`torch==2.11.0`** (exact pin, no range) | `2.10.0a0+b4e4ee81d3.nv25.12` |
| `triton==3.6.0` | `3.5.1` |
| `numpy>=2.0.0,<2.4` | `1.26.4` |
| `flashinfer-python==0.6.14` | `0.6.4+79839409.nvinternal…` |
| `nvidia-cutlass-dsl[cu13]==4.5.0` | `4.3.4` |
| `onnx>=1.21.0` | `1.19.1` |
| `peft>=0.18.1,<0.19.0` | `0.19.1` |
| `click>=8.3.1,<8.4` | `8.4.2` |
| `mistral-common>=1.10.0` | `1.8.6` |
| ~20 packages absent entirely (`cache-dit`, `cuda-tile`, `flash-attn-4`, `msgspec`, `uvloop`, `xdsl`, …) | — |

`torch==2.11.0` as an exact pin rather than a range is the decisive detail. No version of this
package runs against the container's torch 2.10.

`transformers` did move to 5.5.4 cleanly without disturbing torch, so half the pair is
independently installable. The experiment cost ~2 GB instead of ~15 and closed the question.

### 3.4 Replacing NVIDIA's torch was fine; CUTLASS was not

```bash
pip install tensorrt_llm==1.3.0rc22
```

The principal risk did not materialise:

```console
$ python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
2.11.0+cu130 True NVIDIA GeForce RTX 4090
```

Public PyTorch wheels are self-contained — they ship their own CUDA runtime via the `nvidia-*` pip
packages, so what has to be compatible is the host driver, not the container's CUDA userspace. The
4090's driver satisfies CUDA 13. NVIDIA's container builds are better tuned for their image but
they are not uniquely functional, which is useful to know, because fear of touching them would
rule out this whole approach. The `decref_pyobject` error is gone.

A narrower failure replaced it:

```text
File ".../tensorrt_llm/_torch/modules/fused_moe/fused_moe_cute_dsl.py", line 28, in <module>
  from ...custom_ops.cute_dsl_custom_ops import (
ImportError: cannot import name 'Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner'
  from 'tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops'
```

`Sm100` is SM 10.0 — Blackwell. The missing symbol is a CUTLASS-DSL fused-MoE kernel runner for a
GPU generation this machine does not have. It breaks the import anyway because
`_torch/models/__init__.py` eagerly imports every model implementation at package load, and
`modeling_afmoe` pulls in the MoE kernel stack unconditionally.

Tracing it took four steps.

**The symbol exists, conditionally.** `grep -c` found 21 occurrences in `cute_dsl_custom_ops.py`,
and the class definition at line 3213 is *indented* — inside a block guarded by
`IS_CUTLASS_DSL_AVAILABLE`, imported from `cute_dsl_utils` at line 20. The flag was `False`.

That guard is itself a bug in 1.3.0rc22: `cute_dsl_custom_ops.py` defines these classes
conditionally, but `fused_moe_cute_dsl.py:28` and `cpp_custom_ops.py:11` import them
unconditionally. With CUTLASS DSL missing, the package fails to import rather than degrading —
while loading Blackwell kernels an Ada-generation card could never use.

**`import cutlass` failed despite all three packages reporting 4.5.0.**

```console
$ pip list | grep -i cutlass
nvidia-cutlass-dsl           4.5.0
nvidia-cutlass-dsl-libs-base 4.5.0
nvidia-cutlass-dsl-libs-cu13 4.5.0
$ python -c "import cutlass"
ModuleNotFoundError: No module named 'cutlass'
```

**The module is path-injected and the injector was gone.** `nvidia-cutlass-dsl` ships only
metadata. The real module lives in `libs-base`/`libs-cu13` at
`site-packages/nvidia_cutlass_dsl/python_packages/cutlass/`, placed on `sys.path` by a
`nvidia_cutlass_dsl.pth` file. That `.pth` was listed in both packages' manifests and absent from
disk.

**The directory had no `__init__.py`.** Adding it to `PYTHONPATH` made `import cutlass` succeed
with `__file__ = None` — a PEP 420 namespace package, which exposes subdirectories but not module
attributes, so the error moved on to `No module named 'cutlass.pipeline'`.

Root cause: `nvidia-cutlass-dsl-libs-base` and `nvidia-cutlass-dsl-libs-cu13` both claim ownership
of the same files, including `nvidia_cutlass_dsl.pth` and the package's `__init__.py`. pip
installed them sequentially during the large resolution, and one distribution's uninstall step
deleted shared files the other had already written. Two distributions must not own the same paths.

```bash
pip install --force-reinstall --no-deps \
    "nvidia-cutlass-dsl-libs-base==4.5.0" "nvidia-cutlass-dsl-libs-cu13==4.5.0"
```

Reinstalling both in one transaction lets pip resolve the overlap.

```console
$ python -c "import cutlass, cutlass.pipeline; print('OK', cutlass.__file__)"
OK .../nvidia_cutlass_dsl/python_packages/cutlass/__init__.py
```

`__file__` resolves to a real `__init__.py` rather than `None`, so this is a proper package and not
a namespace fallback. I removed the `PYTHONPATH` workaround before verifying, so the `.pth` is
doing the injection on its own.

### 3.5 The KV cache would not fit a single sequence

With 1.3.0rc22, `transformers` 5.5.4 and a repaired CUTLASS, the model loads:

```text
[TRT-LLM] [I] [llmapi] Using LLM with PyTorch backend
Loading safetensors weights in parallel: 100%|██████████| 1/1
Loading weights concurrently:            100%|██████████| 542/542
Model init total -- 2.48s
```

No `KeyError`, no import errors. The compatibility work is done. What remained was configuration:

```text
File ".../pyexecutor/mamba_cache_manager.py", line 1486, in __init__
File ".../pyexecutor/resource_manager.py", line 1286, in get_max_atten_window_upper_bound
  assert max_blocks_per_seq > 0
AssertionError: Impossible to fit in any sequence in kvCache
```

A direct consequence of the minimal `model.yaml`. With `max_seq_len` unset, TensorRT-LLM falls
back to the checkpoint's native context length, and the cache for one sequence of that length
exceeds what is left after weights load, so `max_blocks_per_seq` computes to zero.

The minimal config had done its job, so I added back Part 1's proven tuning values:

```yaml
max_seq_len: 4096
max_num_tokens: 8192
max_batch_size: 32
kv_cache_config:
  free_gpu_memory_fraction: 0.9
```

```text
I0802 15:59:23.603314 model_lifecycle.cc:849] "successfully loaded 'tensorrt_llm'"

+--------------+---------+--------+
| Model        | Version | Status |
+--------------+---------+--------+
| tensorrt_llm | 1       | READY  |
+--------------+---------+--------+

Started GRPCInferenceService at 0.0.0.0:8001
Started HTTPService at 0.0.0.0:8000
Started Metrics Service at 0.0.0.0:8002
```

`max_seq_len: 4096` was the parameter that resolved the assertion.


---

## 4. The model repository

Deployed layout, in [`triton_model_repo/`](triton_model_repo/):

```
triton_model_repo/
└── qwen3.5-2b-trt/           
    ├── config.pbtxt          
    └── 1/
        ├── model.py          # drives tensorrt_llm.LLM
        ├── helpers.py
        └── model.yaml        # all configuration lives here
```

### `fill_template.py` does not apply here

The brief says configs are populated "typically via the provided `fill_template.py` tooling." For
the ensemble layout that is true. The `llmapi` `config.pbtxt` contains **zero** `${...}` variables — `backend:
"python"` is hardcoded, not `${triton_backend}` — so the tooling has nothing to fill. All
configuration is in `model.yaml`.

### `model.yaml`

```yaml
model: /opt/tritonserver/workspace/models/qwen3.5-2b
backend: "pytorch"
tensor_parallel_size: 1
pipeline_parallel_size: 1
trust_remote_code: true

max_seq_len: 4096
max_num_tokens: 8192
max_batch_size: 32
kv_cache_config:
  free_gpu_memory_fraction: 0.9

triton_config:
  max_batch_size: 0
  decoupled: False
```

| Key | Purpose | Why this value |
|---|---|---|
| `model` | Path to the HF checkpoint | A local path, not a repo ID — no network fetch at start, and it pins the exact weights from Part 1 |
| `backend: "pytorch"` | TensorRT-LLM execution backend | The only one available since 1.2, and what makes engine-free loading possible |
| `tensor_parallel_size` / `pipeline_parallel_size` | Sharding degree | Both 1 — one 4090, nothing to shard |
| `trust_remote_code` | Permit custom modeling code | Qwen3.5 ships custom `modeling_*` code. The runtime logs `The argument trust_remote_code is to be used with Auto classes. It has no effect here and is ignored` — accepted but inert on this path; kept for parity with Part 1 |
| `max_seq_len: 4096` | Max prompt + generation per sequence | Required. Omitting it produced `Impossible to fit in any sequence in kvCache` (§3.5) |
| `max_num_tokens: 8192` | Token budget per forward-pass iteration | Above `max_seq_len`, so several short sequences share a step |
| `max_batch_size: 32` | TRT-LLM scheduler batch limit | Matches Part 1. Distinct from `triton_config.max_batch_size` |
| `kv_cache_config.free_gpu_memory_fraction: 0.9` | Share of post-weights free VRAM for the paged cache | Gave 14.85 GiB / 1.27M tokens. Aggressive; 0.7–0.8 if the GPU were shared |
| `triton_config.max_batch_size: 0` | Triton-level batching | Must be 0 — see below |
| `triton_config.decoupled` | One-request-many-responses | `False` for unary, `True` for token streaming ([§6](#6-streaming-a-positional-argument-that-rebound)) |


### Triton batching is off, and it costs nothing

`triton_config.max_batch_size` must be `0`. NVIDIA's template carries the comment *"The current
implementation does not support batching, batch support is tracked in JIRA-4496"*, and this is not
just roadmap deference: `_convert_request` raises `"only supports text_input being a 1D tensor"`,
and a non-zero `max_batch_size` is exactly what would make Triton coalesce requests into the 2-D
tensor that trips it.

Batching happens one layer down. There are two batchers and only the wrong one is off:

| Layer | Setting | State | Behaviour |
|---|---|---|---|
| Triton scheduler | `triton_config.max_batch_size: 0` | off | Static batching — wait for N requests or a timeout, run them as a fixed batch, every request finishes when the slowest does |
| TensorRT-LLM PyExecutor | `max_batch_size: 32`, `max_num_tokens: 8192` | **on** | Continuous / in-flight batching — admits and retires sequences mid-generation |

For variable-length LLM output the second is strictly better, and it is what the brief's §4.1 means
by `batching_strategy: inflight_fused_batching`. Stacking Triton's static batcher in front would
add queue latency for no throughput gain.

I measured it rather than assuming. Eight identical 200-token requests at `temperature: 0`,
sequential then concurrent:

```console
$ time (for i in $(seq 1 8); do curl -s -o /dev/null -X POST localhost:8000/v2/models/qwen3.5-2b-trt/generate \
    -H "Content-Type: application/json" \
    -d '{"text_input":"Write a short paragraph about the ocean.","sampling_param_max_tokens":200,
         "sampling_param_temperature":0,"sampling_param_exclude_input_from_output":true}'; done)
real    0m7.629s

$ # the same eight, backgrounded with `& done; wait`
real    0m1.402s
```

| | Wall clock | Per request | Aggregate |
|---|---|---|---|
| 8 sequential | 7.629 s | 953 ms | ≈210 tok/s |
| 8 concurrent | **1.402 s** | 175 ms | **≈1,140 tok/s** |

5.44×. The sequential figure matches the single-request baseline almost exactly, so the loop was
genuinely serialised and the comparison is clean. The concurrent run takes ~1.47× a single
request's latency while doing 8× the work — sequences are sharing forward passes, not queueing.
Per-token cost drops from 4.63 ms/token/user to ≈0.86 ms aggregate.

I did not test past 8, so this does not locate the saturation point. At 200 tokens each, 32
concurrent sequences is ≈6,400 tokens, under the 8,192 `max_num_tokens` budget, so
`max_batch_size` should bind first. Measuring at 16 and 32 would show which limit actually binds.

`nv_inference_exec_count` will equal `nv_inference_count` at any concurrency, because it counts
Triton executions and Triton is not the batcher. Triton's metrics cannot observe this speedup at
all — a concrete instance of the gap in [§8](#8-observability-and-why-tritons-latency-numbers-lie).

---

## 5. Launching and querying it

```bash
tritonserver --model-repository=/opt/tritonserver/workspace/triton_model_repo
```

`--model-repository` is the only required argument; every other setting is either a correct default
or belongs in the model repository.

The arguments the brief names, and why I left them alone, are in
[Appendix A](#appendix-b--flag-reference). One is a deliberate keep rather than an unexamined
default: `--strict-readiness 1` means the server reports ready only when every model loaded, which
is why each failure in §3 exited with `failed to load all models` instead of serving a broken
endpoint.

### Multi-GPU / world size

On the `llmapi` path these are not `tritonserver` arguments. Parallelism is declared in
`model.yaml` as `tensor_parallel_size` and `pipeline_parallel_size`, and TensorRT-LLM spawns its
own MPI processes — `MpiPoolSession` in the logs. Both are 1 here.

On the ensemble path the equivalents are the `gpu_device_ids`, `participant_ids` and `num_nodes`
template variables, with launches driven through `mpirun` or the backend's
`launch_triton_server.py`, which computes `--world_size` from the engine's parallelism config.
No engine can be built, so I did not exercise that path.

### Readiness and metadata

```console
$ curl -s -o /dev/null -w "ready: %{http_code}\n" localhost:8000/v2/health/ready
ready: 200

$ curl -s localhost:8000/v2/models/tensorrt_llm | python3 -m json.tool
{
    "name": "tensorrt_llm",
    "versions": ["1"],
    "platform": "python",
    "inputs": [
        {"name": "text_input",                 "datatype": "BYTES", "shape": [-1]},
        {"name": "streaming",                  "datatype": "BOOL",  "shape": [1]},
        {"name": "sampling_param_temperature", "datatype": "FP32",  "shape": [1]},
        {"name": "sampling_param_top_k",       "datatype": "INT32", "shape": [1]},
        ...
    ]
}
```

`"platform": "python"` confirms at runtime what `config.pbtxt` declares: this model is served by
Triton's Python backend driving TensorRT-LLM's PyTorch execution backend, not the compiled
`libtriton_tensorrtllm.so`.

The model takes `text_input` and returns `text_output` — raw strings both ways, which is the
structural reason `preprocessing` and `postprocessing` models are absent from this layout. The
`LLM` API tokenizes internally, so the client contract is simpler than the ensemble's
`input_ids`/`output_ids` tensors.

Sampling is per-request, not static config. `temperature`, `top_k`, `top_p`, `max_tokens`, `seed`,
`stop`, `best_of` and the penalties are all optional input tensors on every request, mapping onto
`tensorrt_llm.SamplingParams`.

### An inference request

Triton's `generate` endpoint takes input tensor names as flat top-level JSON keys:

```bash
curl -s -X POST localhost:8000/v2/models/qwen3.5-2b-trt/generate \
  -H "Content-Type: application/json" \
  -d '{"text_input": "What is the capital of France? Answer in one sentence.",
       "sampling_param_max_tokens": 256,
       "sampling_param_temperature": 0.7,
       "sampling_param_exclude_input_from_output": true}'
```

| Parameter | Effect and trade-off |
|---|---|
| `text_input` | Raw prompt text; the `LLM` API tokenizes internally, so no client-side `input_ids` |
| `sampling_param_max_tokens` | Hard cap on generated tokens. Must fit within `max_seq_len: 4096` minus prompt length |
| `sampling_param_temperature` | Logit scaling before sampling. Lower is more deterministic and repetitive, higher more diverse but drifts. `0` is greedy |
| `sampling_param_top_p` | Nucleus sampling — smallest token set with cumulative probability ≥ p. `1.0` disables it |
| `sampling_param_exclude_input_from_output` | Return only the completion. Defaults to `False`, which echoes the prompt back inside `text_output` |

```json
{
    "model_name": "qwen3.5-2b-trt",
    "model_version": "1",
    "text_output": "\n\n<think>\n\n</think>\n\nThe capital of France is Paris.\n<think>\nThinking Process:\n\n1.  **Analyze the Request:**\n    *   Question: \"What is the capital of France?\"\n    *   Constraint: \"Answer in one sentence.\"\n\n2.  **Identify the core question:** What is the capital of France?\n3.  **Determine the answer:** Paris.\n4.  **Check constraints:** The response must be exactly one sentence.\n5.  **Draft the response:** \"The capital of France is Paris.\" or \"Paris is the capital of France.\"\n6.  **Verify constraints:** One sentence? Yes. Accurate? Yes.\n7.  **Final Output Formulation:** ... Final check: \"Paris is"
}
```

---

## 6. Streaming: a positional argument that rebound

Set `triton_config.decoupled: True` in `model.yaml` — that sets Triton's
`model_transaction_policy` and lets one request emit many responses. Streaming requests go to
`generate_stream` instead of `generate` and pass `"streaming": true`.

```bash
curl -N -s -X POST localhost:8000/v2/models/qwen3.5-2b-trt/generate_stream \
  -H "Content-Type: application/json" \
  -d '{"text_input": "Count from 1 to 10.", "streaming": true,
       "sampling_param_max_tokens": 128,
       "sampling_param_exclude_input_from_output": true}'
```

Responses arrive as Server-Sent Events. `curl -N` is required — without it curl buffers the stream
and incremental delivery is invisible.

### The symptom

One event containing the whole output, instead of many. Two checks establish that, because "too
fast to see" and "not actually streaming" look identical otherwise.

Triton confirms the policy took effect:

```console
$ curl -s localhost:8000/v2/models/qwen3.5-2b-trt/config | python3 -m json.tool
    "model_transaction_policy": { "decoupled": true }
```

And stamping each SSE event on arrival, with a 300-word prompt and a 400-token budget — long
enough that incremental delivery would be obvious:

```bash
curl -N -s -X POST localhost:8000/v2/models/qwen3.5-2b-trt/generate_stream \
  -H "Content-Type: application/json" \
  -d '{"text_input": "Write a 300 word essay about the ocean.", "streaming": true,
       "sampling_param_max_tokens": 400, "sampling_param_exclude_input_from_output": true}' \
| while IFS= read -r l; do [ -n "$l" ] && printf '%s  %.70s\n' "$(date +%T.%3N)" "$l"; done
```

```text
16:33:26.218  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","text_output"
```

A single event. 400 tokens of genuine streaming would have produced events spread across several
hundred milliseconds.

### Eliminations

| Hypothesis | Verdict |
|---|---|
| `decoupled` not applied | Ruled out — Triton reports `model_transaction_policy.decoupled: true` |
| Backend has no streaming code path | Ruled out — `model.py:433` implements per-response sending |
| Response too fast to perceive | Ruled out — 400-token generation, one timestamped event |
| HTTP JSON→BOOL coercion fails | Ruled out — `sampling_param_exclude_input_from_output` is also `TYPE_BOOL`, passed the same way in the same request, and works |
| gRPC typed tensors would fix it | Ruled out — one event over gRPC too, with `InferInput('streaming', [1], 'BOOL')` |
| Events lost to a client race | Ruled out — the first gRPC event already contains the prompt plus a complete opening sentence |
| Malformed `streaming` tensor | Ruled out — a size mismatch raises `TritonModelException`; no exception was seen |
| `streaming` tensor never delivered | Ruled out — the flag arrives as `True` |

`model.py` implements both paths explicitly, so the backend was not missing the feature:

```text
411:      if streaming and not self.decoupled:      # rejects streaming without decoupled mode
415:      response_iterator = self._llm_engine.generate_async(
416:          prompt, SamplingParams(**sampling_params), streaming)
433:                  if streaming:                 # send each response
447:      if not streaming:                         # send one response with all outputs
```

### Root cause

`model.py:416` passes `streaming` as the third positional argument. The installed runtime's
signature:

```console
$ python3 -c "import inspect;from tensorrt_llm import LLM;print(inspect.signature(LLM.generate_async))"
(self, inputs, sampling_params=None, lora_request=None, prompt_adapter_request=None,
 streaming=False, kv_cache_retention_config=None, disaggregated_params=None, ...)
```

The third parameter is `lora_request`. `True` was being passed as a `LoRARequest`, and `streaming`
kept its default of `False`. TensorRT-LLM was never asked to stream.

That resolves the contradiction that made this hard to find. `streaming` *did* resolve to `True`
inside `model.py`, and the `if streaming:` branch *was* taken — but `generate_async` ran in
non-streaming mode, so `response_iterator` yielded exactly one result, and the streaming send loop
faithfully sent the single item it had. One SSE event containing the whole output is externally
indistinguishable from the `if not streaming:` branch, which is why every elimination above was
correct and none of them found the fault. It also explains the detail that looked most damning for
the client-race theory: the first gRPC event contained a full sentence because there was only ever
one result.

The `llmapi` template ships built against TensorRT-LLM 1.2.1. Upgrading to 1.3.0rc22 — mandatory
for Qwen3.5 to load at all — inserted `lora_request` and `prompt_adapter_request` ahead of
`streaming`. Python rebound the argument without complaint, because nothing type-checks a
`LoRARequest` at the call site. I have not verified 1.2.1's signature directly, so "that position
used to be `streaming`" is inference from the template's behaviour, not a confirmed fact. Either
way the template is version-coupled to the runtime it wraps, and the coupling is unchecked.

### The fix

```diff
- prompt, SamplingParams(**sampling_params), streaming)
+ prompt, SamplingParams(**sampling_params), streaming=streaming)
```

Across a version boundary, positional arguments fail silently and keyword arguments fail loudly —
a *renamed* parameter would have raised `TypeError: unexpected keyword argument` instead of quietly
doing nothing.

No second instance of the same mistake in the file:

```console
$ grep -n "generate_async\|SamplingParams(\|\.generate(" .../1/model.py
415:            response_iterator = self._llm_engine.generate_async(
416:                prompt, SamplingParams(**sampling_params), streaming=streaming)
483:        """Helper function to convert the request into a prompt for LLM.generate_async
```

### After

Same request, 300-token budget:

```text
15:22:06.166  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","te
15:22:06.169  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","te
15:22:06.174  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","te
...  (≈300 events total)
15:22:07.533  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","te
15:22:07.537  data: {"model_name":"qwen3.5-2b-trt","model_version":"1","te
```

≈300 events over 1.371 s, ~4.7 ms apart — one per decoded token, against the single event the same
command produced before. Time to first token is now ~3 ms rather than the full generation time,
which is the entire point of streaming, and it makes the `arrival_time_ns` →
`first_token_time_ns` delta in [§8](#8-observability-and-why-tritons-latency-numbers-lie) a
meaningful TTFT metric.

The model answered `1, 2, …, 10.` correctly, then invented a follow-up question
(`**Count from 1 to 100.**`) and began answering it, degrading into `13, 13, 16, 10, 10, 10, 11…`.
Same failure to terminate as [§5](#5-launching-and-querying-it).

---

## 7. Clients

Three clients in [`clients/`](clients/), covering both invocation styles the brief asks for. The
`curl` invocations quoted throughout this document work as-is.

| Client | Transport | Use when |
|---|---|---|
| [`client_generate.py`](clients/client_generate.py) | HTTP (`requests`) | Scripted use with no Triton dependency. Shows the raw wire protocol — flat JSON keys mapping to input tensors |
| [`client_multimodal.py`](clients/client_multimodal.py) | HTTP | Vision-language requests against `qwen3.5-2b-vl`. `--ab-test` runs the negative control and exits non-zero if the image is being ignored |

```bash

# Dependency-light, raw generate endpoint
python clients/client_generate.py --prompt "..." --max-tokens 512 --temperature 0.7

# Bound the run-on described in §5
python clients/client_generate.py --prompt "..." --stop '<|im_end|>'

# Vision-language, with the negative control
python clients/client_multimodal.py --prompt "Describe this image in one sentence." \
    --image /opt/tritonserver/workspace/samples/demo.jpg --temperature 0 --ab-test
```

The first default to `qwen3.5-2b-trt` and the third to `qwen3.5-2b-vl`; all accept `--model`.

Three things that cost me time and are easy to hit:

**Tensor shapes carry no batch dimension.** Because `triton_config.max_batch_size: 0`, Triton adds
no implicit leading batch axis — input tensors are shaped `[1]` exactly as declared in
`config.pbtxt`, not `[1, 1]`. Passing `[1, 1]` is a common failure when adapting examples written
for batched Triton models.

**`exclude_input_from_output` defaults to on** in `client_generate.py`. The server default echoes
the prompt inside `text_output`, which is almost never wanted; `--include-prompt` restores it.

---


## 8. The model was a VLM all along

Not asked for by the brief, which scopes Part 2 to text generation. I found it while investigating
§6: the deployed server was already running a vision-language model, with its vision encoder
loaded and paid for in VRAM, and NVIDIA's template made it unreachable.

### The finding

TensorRT-LLM does not execute the checkpoint's Hugging Face modeling code; it reimplements
architectures in `tensorrt_llm/_torch/models/`. `modeling_qwen3_5.py` registers four architecture
strings, two of them vision-language:

| `architectures` string | → class | Vision |
|---|---|---|
| `Qwen3_5ForCausalLM` (line 624) | `Qwen3_5ForCausalLM` | text only |
| `Qwen3_5MoeForCausalLM` (line 595) | `Qwen3_5MoeForCausalLM` | text only |
| `Qwen3_5MoeForConditionalGeneration` (line 717) | `Qwen3_5MoeVLModel` | encoder + input processor |
| **`Qwen3_5ForConditionalGeneration`** (line 730) | **`Qwen3_5VLModel`** | encoder + input processor |

The checkpoint declares the last one:

```console
$ python3 -c "import json;c=json.load(open('.../models/qwen3.5-2b/config.json'));print(c['architectures']);print('vision_config present:', 'vision_config' in c)"
['Qwen3_5ForConditionalGeneration']
vision_config present: True
```

So dispatch lands on `Qwen3_5VLModel`, decorated with
`@register_vision_encoder(Qwen3VisionModelBase, vlm_base_model=Qwen3VisionModel)` and
`@register_input_processor(Qwen3VLInputProcessorBase, ...)`. The text-only classes, and the
`# Drop vision tensors (not part of the language model graph)` path at line 449, are never reached.
The vision tower loads with the weights whether anything uses it or not.

What blocks it is one line in NVIDIA's template. `_convert_request` documents its return type as
*"prompt: A LLM PromptInputs object"* — the rich type that carries `multi_modal_data` — and then
builds a bare string:

```python
prompt = text_input[0]                       # model.py:503
if isinstance(prompt, bytes):
    prompt = prompt.decode("utf-8")          # model.py:505-506
```

Modality is discarded at the Triton wrapper, one layer above a runtime that fully supports it.
Same shape of gap as the unimplemented Triton batching ([§4](#4-the-model-repository)) and the
non-functional streaming flag ([§6](#6-streaming-a-positional-argument-that-rebound)): the
`llmapi` template is consistently thinner than the engine beneath it, and its
`# TODO: [JIRA-4496]` at line 408 sits directly above this code.

### The fix — two files, no image rebuild

`default_multimodal_input_loader` already ships in 1.3.0rc22, so the same image serves both
deployments:

```console
$ python3 -c "import tensorrt_llm.inputs as i;print([n for n in dir(i) if 'load' in n.lower() or 'prompt' in n.lower()])"
['PromptInputs', 'TextPrompt', 'TokensPrompt', 'async_load_audio', 'async_load_image',
 'async_load_video', 'default_multimodal_input_loader', 'load_base64_image_embeds',
 'load_image', 'load_video', 'prompt_inputs']
```

[`triton_model_repo_multimodal/`](triton_model_repo_multimodal/) ships already transformed. The
complete delta against NVIDIA's template is two files.

**`config.pbtxt`** — two optional inputs alongside `text_input`. `TYPE_STRING` carries a
container-side path or an http(s) URL; `dims: [-1]` allows several media items per request:

```diff
+   {
+     name: "image_url"
+     data_type: TYPE_STRING
+     dims: [ -1 ]
+     optional: true
+   },
+   {
+     name: "video_url"
+     data_type: TYPE_STRING
+     dims: [ -1 ]
+     optional: true
+   },
```

**`1/model.py`** — one import and a branch in `_convert_request`. The text-only path is untouched,
which is why every transcript in §5 and §6 stays valid on this repository:

```diff
+ from tensorrt_llm.inputs import default_multimodal_input_loader

          prompt = text_input[0]
          if isinstance(prompt, bytes):
              prompt = prompt.decode("utf-8")

+         # One modality per request: the loader takes a single `modality` argument.
+         media, modality = None, None
+         for tensor_name, tensor_modality in (('image_url', 'image'),
+                                              ('video_url', 'video')):
+             media_input = get_input_tensor_by_name(request, tensor_name)
+             if media_input is None or media_input.size == 0:
+                 continue
+             if media is not None:
+                 raise pb_utils.TritonModelException(
+                     "Provide only one of image_url / video_url per request.")
+             media = [m.decode("utf-8") if isinstance(m, bytes) else str(m)
+                      for m in media_input.reshape(-1)]
+             modality = tensor_modality
+
+         if media is not None:
+             loaded = default_multimodal_input_loader(
+                 tokenizer=self._llm_engine.tokenizer,
+                 model_dir=self.llm_engine_args["model"],
+                 model_type=self._get_model_type(),   # reads config.json, cached
+                 modality=modality,
+                 prompts=[prompt],
+                 media=[media],                       # nested: prompts[i] -> media[i]
+                 image_data_format='pt',
+                 device='cpu')
+             prompt = loaded[0]
+
          sampling_params = get_sampling_params_from_request(request)
```

plus a `_get_model_type()` helper that reads `model_type` from the checkpoint's `config.json` and
caches it, so the backend stays model-agnostic instead of hardcoding `qwen3_5`.

Route through the loader rather than building the dict by hand. The loader applies the model's chat
template *and* inserts the placeholder tokens the registered input processor expects —
`<|vision_start|><|image_pad|><|vision_end|>` for Qwen3.5 (`modeling_qwen3_5.py:646`).
Hand-constructing `{"prompt": text, "multi_modal_data": {"image": [...]}}` passes the pixels but
leaves the decoder with no placeholder to attend to, and the generation then looks entirely
plausible while ignoring the image — a silent wrong answer rather than an error.

```python
default_multimodal_input_loader(*, tokenizer, model_dir, model_type, modality,
    prompts: List[str], media: List[str] | List[List[str]] = None,
    image_data_format='pt', num_frames=8, mm_embeddings=None, device='cpu',
    extract_audio=False, trust_remote_code=True) -> List[dict]
```

Two easy mistakes: `media` is nested one level deeper than it looks — the loader maps `prompts[i]`
→ `media[i]`, so one prompt with N images is `[[url1, ..., urlN]]` — and `model_type` must be the
checkpoint's `model_type` string (`qwen3_5`), not an architecture name.

### Evidence

`temperature: 0` on both, identical prompts, the only variable being the image tensor. The test
image is the PyTorch-hub Samoyed — a fluffy white dog on grass.

With `image_url`:

```json
{"model_name":"qwen3.5-2b-vl","model_version":"1",
 "text_output":" A fluffy white dog with a bushy tail sits on a grassy lawn, gazing off to the side with a calm and content expression.user\nThe user wants to know the answer to the riddle: \\("}
```

Without it:

```json
{"model_name":"qwen3.5-2b-vl","model_version":"1",
 "text_output":"\n\nThe image shows a large, dark, and somewhat abstract sculpture made of what appears to be metal or stone, featuring a central, bulbous, bulbous shape with a smooth, rounded surface.\n\n<think>\n\n</think>\n\nThe image displays a large, dark, and abstract sculpture ... \nassistant\n<think>\n\n</think>\n\n..."}
```

The negative control is the load-bearing half of this. A model asked to "describe this image" will
invent one, so a plausible dog description proves nothing alone — it could have been guessed from
the word *image* while the tensor was silently dropped. Two different answers from one changed
tensor is what establishes that the first is grounded in pixels. Any future change to this path
should be validated the same way.


### Configuration differences

| Setting | Text | Multimodal | Why |
|---|---|---|---|
| `max_seq_len` | 4096 | **8192** | The encoder projects one image into hundreds-to-thousands of tokens, counted against `max_seq_len` alongside the text. At 4096 a single high-resolution image leaves almost no room for a prompt |
| `max_num_tokens` | 8192 | **16384** | Kept at 2× `max_seq_len` |
| `free_gpu_memory_fraction` | 0.9 | 0.9 | Unchanged deliberately — the encoder's weights load either way, so there is no extra weight allocation to make room for. Images cost KV-cache *tokens*, not VRAM for parameters |

The trade is explicit: 8192 halves how many sequences fit the same cache. Capping image resolution
client-side instead would let 4096 stand.

### Deployment

A separate repository, so the graded text deployment is never modified:

```
triton_model_repo_multimodal/
└── qwen3.5-2b-vl/
    ├── config.pbtxt          # + image_url / video_url
    └── 1/
        ├── model.py          # + _get_model_type, + multimodal branch
        ├── helpers.py        # unchanged
        └── model.yaml        # max_seq_len 8192
```

Both are built from the same pristine `/app/all_models/llmapi/tensorrt_llm` template, so every
difference between them is one of the edits above. The multimodal repository is a superset —
text-only requests take the original bare-string path — so it serves both. Only one can run at a
time on one 24 GB card; stop the other and reclaim its orphaned MPI workers
([§8](#8-observability-and-why-tritons-latency-numbers-lie)) first.

---

## 9. Known broken, carried forward

Four dependency conflicts. The deployment works, but it sits on a graph pip itself considers
inconsistent.

**`numpy`, and it is genuinely unresolvable.** `tensorrt_llm` 1.3.0rc22 requires
`numpy>=2.0.0,<2.4`; `tritonserver` 2.71.0 requires `numpy<2`. No single version satisfies both.
`2.3.5` is installed, satisfying TensorRT-LLM and violating Triton's declared constraint. The
server loads and serves correctly, so Triton's requirement looks conservative rather than strict,
but this is a real incompatibility carried by the deployment and the most likely source of the
next fault.

**`pydantic`.** `tritonfrontend` 2.71.0 wants `pydantic==2.10.6` against the installed `2.13.4`.
Same shape, no observed effect.

**FlashAttention silently degrades.** `flash_attn is installed but failed to import: No module
named 'flash_attn_2_cuda'` — its CUDA extension was compiled against `torch 2.10` and will not load
against the `torch 2.11` the upgrade required. TensorRT-LLM falls back to native PyTorch attention,
so this is a performance regression, not a correctness one. Rebuilding `flash-attn` from source
against 2.11 would recover it at the cost of a long compile; I did not attempt it.

**`nvidia-modelopt` warns on every import.** `UserWarning: transformers version 5.5.4 is
incompatible with nvidia-modelopt and may cause issues`. Benign here — modelopt is the
quantization toolkit and this serves FP16 — but it would matter if Part 1's FP8 path were revisited.


---

## 10. Reproducing this

### Hardware

| Item | Value |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 4090, 24 GB VRAM |
| GPU count | 1 — `tensor_parallel_size: 1`, `pipeline_parallel_size: 1`, no sharding |
| Peak GPU memory | 23,143,120,896 bytes ≈ 21.6 GiB of 24 GB |
| Host | Ubuntu, Docker + NVIDIA Container Toolkit (Part 1 §1.1) |

### Version pinning

| Component | Version | Note |
|---|---|---|
| Base image | `nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3` | Digest-pinning would be stronger than tag-pinning for anything long-lived |
| Triton | 2.71.0 | From `/opt/tritonserver/TRITON_VERSION` |
| TensorRT-LLM | **1.3.0rc22** | Upgraded from 1.2.1. Same as Part 1 |
| `transformers` | **5.5.4** | Upgraded from 4.57.3. Same as Part 1 |
| `torch` | **2.11.0+cu130** | Replaced NVIDIA's `2.10.0a0+b4e4ee81d3.nv25.12`; required by TRT-LLM's exact pin |
| `openai` | upgraded | Stock version too old for `tensorrt_llm` (§3.1) |
| `nvidia-cutlass-dsl` (+ `-libs-base`, `-libs-cu13`) | 4.5.0 | Force-reinstalled together to repair a file-ownership clash (§3.4) |
| Model | `Qwen/Qwen3.5-2B`, HF checkpoint, FP16, no engine | Substitute for the 9B target — see README |

### Steps

Four commands from a machine with the NVIDIA Container Toolkit set up (Part 1 §1.1). Every flag is
explained in [Appendix A](#appendix-b--flag-reference).

**1. Get the model** — or reuse Part 1's checkpoint, same weights, no engine involved:

```bash
export HF_TOKEN=... && hf download Qwen/Qwen3.5-2B --local-dir ~/{PWD}/workspace/models/qwen3.5-2b
```

**2. Build the image.** The [`Dockerfile`](Dockerfile) encodes all three environment repairs from
§3 as ordered `RUN` steps, each annotated with the failure it addresses:

```bash
cd part2-triton && docker build -t triton-qwen35:trtllm-1.3.0rc22 .
```

**3. Install the model repository** into the bind-mounted workspace. The `model:` key in
`model.yaml` is an absolute *container* path; adjust it only if your checkpoint lives elsewhere:

```bash
cp -r triton_model_repo ~/{PWD}/workspace/
```

**4. Launch.** The image's `CMD` already serves `triton_model_repo`:

```bash
docker run --rm -it --gpus=all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -p 8000:8000 -p 8001:8001 -p 8002:8002 -v ~/{PWD}/workspace:/opt/tritonserver/workspace --name triton-qwen35 triton-qwen35:trtllm-1.3.0rc22
```

**5. Verify:**

```bash
curl -s -o /dev/null -w "ready: %{http_code}\n" localhost:8000/v2/health/ready
```

```bash
curl -s -X POST localhost:8000/v2/models/qwen3.5-2b-trt/generate -H "Content-Type: application/json" -d '{"text_input":"What is the capital of France? Answer in one sentence.","sampling_param_max_tokens":128,"sampling_param_temperature":0,"sampling_param_exclude_input_from_output":true}'
```

Expect `qwen3.5-2b-trt` as `READY` in Triton's status table, HTTP/gRPC/metrics on 8000/8001/8002,
and ~14.85 GiB allocated to the paged KV cache.


### The multimodal deployment

Same image, nothing extra to install, repository ships already patched. Only one server can hold
the GPU at a time.

```bash
cp -r triton_model_repo_multimodal ~/{PWD}/workspace/
```

```bash
docker run --rm -it --gpus=all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -p 8000:8000 -p 8001:8001 -p 8002:8002 -v ~/{PWD}/workspace:/opt/tritonserver/workspace --name triton-qwen35-vl triton-qwen35:trtllm-1.3.0rc22 tritonserver --model-repository=/opt/tritonserver/workspace/triton_model_repo_multimodal
```

Restarting either server requires reclaiming GPU memory first
([§8](#8-observability-and-why-tritons-latency-numbers-lie)):

```bash
pkill -9 -f trtllmExecutorWorker; pkill -9 -f triton_python_backend_stub; sleep 2; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

---

## Appendix A — flag reference

### `docker run`

```bash
sudo docker run --rm -it \
  --gpus=all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v ~/{PWD}/workspace:/opt/tritonserver/workspace \
  --name triton-qwen35 \
  triton-qwen35:trtllm-1.3.0rc22 \
  tritonserver --model-repository=/opt/tritonserver/workspace/triton_model_repo
```

| Flag | What it does | Why this value |
|---|---|---|
| `--rm` | Removes the container on exit | Right for an image-defined deployment with no state in the container layer. During the interactive debugging in §3 it meant every `pip install` was lost on exit, so the working environment had to be preserved with `docker commit` mid-session — now captured properly in the [`Dockerfile`](Dockerfile) |
| `-it` | TTY + interactive STDIN | Keeps server logs on the console. Swap for `-d --restart unless-stopped` to run as a persistent service |
| `--gpus=all` | Exposes host GPUs via the NVIDIA Container Runtime | One GPU, so equivalent to `--gpus device=0`; `all` is the portable form. Requires the NVIDIA Container Toolkit (Part 1 §1.1) |
| `--ipc=host` | Shares the host IPC namespace | TensorRT-LLM's executor spawns MPI workers (`MpiPoolSession`) that communicate over `/dev/shm`. The container's small default `/dev/shm` causes hangs. `--shm-size=8g` is a more isolated alternative |
| `--ulimit memlock=-1` | Unlimited locked/pinned memory | CUDA pinned-memory allocations fail past the default 64 KB limit. Triton allocates a 256 MB pinned pool at startup |
| `--ulimit stack=67108864` | 64 MB stack | Recommended by NVIDIA to avoid stack overflows in the native extensions |
| `-p 8000:8000` | HTTP inference service | Omitted during the debugging sessions, which made the server unreachable from the host and forced `docker exec` to test it |
| `-p 8001:8001` | gRPC inference service | Needed for `tritonclient.grpc` and for streaming |
| `-p 8002:8002` | Prometheus metrics | Needed for [§8](#8-observability-and-why-tritons-latency-numbers-lie) |
| `-v ~/…/workspace:/opt/tritonserver/workspace` | Bind-mounts the workspace | Holds the Part 1 checkpoints and the model repository. Keeping weights outside the image avoids a multi-GB image and lets the model be swapped without a rebuild |
| `--name triton-qwen35` | Fixed container name | Lets `docker logs -f` / `stop` / `exec` target it by name |
| trailing `tritonserver …` | Overrides the image CMD | Makes the server the container's main process. Part 1 §1.7 issue 8 records that omitting this with `--restart unless-stopped` produces an infinite restart loop, since the container exits immediately with nothing to supervise |

### `tritonserver`

| Argument | Default | Why left alone |
|---|---|---|
| `--model-repository=<path>` | — | The only required argument. May be repeated to merge repositories |
| `--http-port` | 8000 | Remapping is better done at the Docker layer (`-p 8080:8000`) so the container's internal contract stays stable |
| `--grpc-port` | 8001 | Used by `tritonclient.grpc`, required for streaming |
| `--metrics-port` | 8002 | Prometheus scrape endpoint |
| `--allow-http` / `--allow-grpc` / `--allow-metrics` | all true | All three protocols wanted. Disabling unused ones reduces attack surface in production |
| `--log-verbose` | 0 | Raise to 1+ when diagnosing model-load failures; extremely noisy under load |
| `--model-control-mode` | `MODE_NONE` | All models load at startup and cannot change at runtime. `MODE_EXPLICIT` enables load/unload via the API — useful for multi-model hosting, unnecessary for one dedicated model |
| `--strict-readiness` | 1 | Kept deliberately. Ready only when every model loaded, which is why §3's failures exited rather than serving a broken endpoint |
| `--exit-timeout-secs` | 30 | Grace period for in-flight requests during shutdown |
| `--pinned-memory-pool-byte-size` | 268435456 (256 MB) | Staging buffer for host↔device transfers; sufficient for text I/O |
| `--cuda-memory-pool-byte-size` | 67108864 (64 MB) | Small because TensorRT-LLM manages its own 14.85 GiB KV-cache allocation independently of Triton's pool |

---

## Appendix B — chronology

Every failure, in the order it happened. Five `tritonserver` launches were captured with `tee`;
every traceback quoted in this document comes from them.

| # | What happened | Where |
|---|---|---|
| 1 | `tritonserver --version` is not a valid flag. The version is in `/opt/tritonserver/TRITON_VERSION` and the startup banner | [§2](#2-the-compatibility-problem) |
| 2 | The container ships TensorRT-LLM 1.2.1, not the 1.3.0rc22 Qwen3.5 needs. The central blocker, and why the brief's version-matching check had to be reframed | [§2](#2-the-compatibility-problem) |
| 3 | The gap is three-dimensional — also two `torch` minor versions and one `transformers` major version behind Part 1 | [§2](#2-the-compatibility-problem) |
| 4 | Of the two shipped template sets, only `llmapi` is usable; `inflight_batcher_llm` needs an engine no current release can build | [§2](#2-the-compatibility-problem) |
| 5 | Accepted trade-off: `llmapi` is a single model, not an ensemble. The brief's five-component layout and a running Qwen3.5 server are mutually exclusive on this release |  |
| 6 | `fill_template.py` does not apply to the deployed layout — no `${...}` variables exist in its `config.pbtxt` | [§4](#4-the-model-repository) |
| 7 | Triton-level batching unavailable (`max_batch_size` must be 0, JIRA-4496). Recorded as a functional gap, then measured: TRT-LLM's in-flight batcher gives 5.44× on 8 concurrent requests, so the gap is nominal | [§4](#4-the-model-repository) |
| 8 | `--model-repository` typo → `error: creating server: Internal - failed to stat file`. Evidence of fail-fast behaviour on a bad path | [§5](#5-launching-and-querying-it) |
| 9 | **Launch 1, stock image:** `ImportError: cannot import name 'PartReasoningText'`. The stock NGC image cannot load any model on this path — two bundled packages are mutually incompatible. Fixed with `pip install -U openai` | [§3.1](#31-the-stock-image-cannot-load-any-model) |
| 10 | Same log: *"You are using a model of type qwen3_5 to instantiate a model of type ."* — the next blocker, sighted early | [§3.1](#31-the-stock-image-cannot-load-any-model) |
| 11 | Segfault in `triton::backend::python::Stub::~Stub()` on teardown after each failed init. A consequence of the load failure unwinding, not an independent fault — it stopped once the model loaded | — |
| 12 | **Launch 2:** `KeyError: 'qwen3_5'` from `CONFIG_MAPPING`. One variable changed, so the `transformers` blocker is isolated | [§3.2](#32-transformers-4x-cannot-parse-the-config) |
| 13 | Server unreachable from the host — `-p` omitted from the debugging containers. Second occurrence of this mistake; Part 1 §1.7 issue 9 records the first. Now in the `Dockerfile` header | [Appendix A](#appendix-b--flag-reference) |
| 14 | `--no-deps` install fails at the binding layer: `undefined symbol: c10::TensorImpl::decref_pyobject()`. `torch==2.11.0` is an exact pin; the partial upgrade route is closed for ~2 GB instead of ~15 | [§3.3](#33-the-upgrade-is-not-surgical-and---no-deps-cannot-work) |
| 15 | Full upgrade: replacing NVIDIA's torch with `2.11.0+cu130` was safe — public wheels are self-contained and only the host driver has to match | [§3.4](#34-replacing-nvidias-torch-was-fine-cutlass-was-not) |
| 16 | `ImportError: Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner`. Root cause: two CUTLASS DSL wheels claim ownership of the same files, so one's uninstall deleted the other's `.pth` and `__init__.py`. Fixed by force-reinstalling both in one transaction | [§3.4](#34-replacing-nvidias-torch-was-fine-cutlass-was-not) |
| 17 | Latent TRT-LLM 1.3.0rc22 bug found on the way: `cute_dsl_custom_ops.py` defines classes conditionally on CUTLASS availability, but two modules import them unconditionally, so the package fails to import rather than degrading | [§3.4](#34-replacing-nvidias-torch-was-fine-cutlass-was-not) |
| 18 | **Launch 3:** Qwen3.5 loads — 542/542 weights, `Model init total -- 2.48s`. Remaining failure is configuration: `Impossible to fit in any sequence in kvCache` from `mamba_cache_manager.py` | [§3.5](#35-the-kv-cache-would-not-fit-a-single-sequence) |
| 19 | **Launch 4:** `max_seq_len: 4096` added → `READY`. Two-pass KV estimation (0.40 GiB probe → 14.85 GiB / 1,271,328 tokens), and the two window sizes that expose the hybrid attention: 4096 on full-attention layers, `INT32_MIN` on linear-attention layers | [§3.5](#35-the-kv-cache-would-not-fit-a-single-sequence) |
| 20 | Model renamed `tensorrt_llm` → `qwen3.5-2b-trt`. Not a fault, but the directory name and `config.pbtxt`'s `name:` field must agree, and on the ensemble layout the DAG steps and `tensorrt_llm_model_name` would need updating too | [§4](#4-the-model-repository) |
| 21 | **Launch 5:** `decoupled: True` → `READY`, and Triton registers `model_transaction_policy.decoupled: true` — which is what ruled out "the setting never applied" and pushed the streaming investigation toward the call site | [§6](#6-streaming-a-positional-argument-that-rebound) |
| 22 | Streaming returned one response instead of many. `model.py:416` passed `streaming` as the third positional argument to `generate_async`, where 1.3.0rc22 has `lora_request`. Eight hypotheses eliminated downstream of the real fault. Fixed with `streaming=streaming`; ≈300 SSE events over 1.371 s afterwards | [§6](#6-streaming-a-positional-argument-that-rebound) |
| 23 | `nv_inference_request_duration_us` reports 744 µs for multi-second generations. The Python backend dispatches asynchronously, so Triton times only its accept path. Real latency must come from the model's own timestamp tensors | [§8](#8-observability-and-why-tritons-latency-numbers-lie) |
| 24 | Restarting after a `Ctrl+C` OOMs: orphaned MPI workers survive and hold the full 14.85 GiB allocation, and the error blames model size | [§8](#8-observability-and-why-tritons-latency-numbers-lie) |
| 25 | The deployed checkpoint is a VLM. `Qwen3_5ForConditionalGeneration` → `Qwen3_5VLModel` with a registered vision encoder, loaded regardless; the template discarded it at `model.py:503`. Closed with a two-file patch and a separate repository, no image rebuild | [§9](#9-the-model-was-a-vlm-all-along) |
| 26 | Chat-template role tokens leak into `text_output` on the multimodal path, because the loader puts the prompt in chat format and the model does not stop. Makes `sampling_param_stop` mandatory there | [§9](#9-the-model-was-a-vlm-all-along) |
| 27 | Four unresolved dependency conflicts carried by the deployment: `numpy` (genuinely unsatisfiable), `pydantic`, `flash-attn`, `nvidia-modelopt` | [§10](#10-known-broken-carried-forward) |
