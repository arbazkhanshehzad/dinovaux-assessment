# Part 1 — Running Qwen3.5 with TensorRT-LLM

Deliverables 1.1 – 1.5 and 1.7 of the Agentic AI Engineer programming assessment. Deliverable 1.6
(runnable scripts) lives in [`scripts/`](scripts/).

## Scope note — what actually happened, and why this doc says so

The assessment brief describes the classic TensorRT-LLM workflow:
convert an HF checkpoint → `trtllm-build` a compiled `.engine` → run that engine. That workflow
does not exist anymore in the TensorRT-LLM release available today (`1.3.0rc22`, and confirmed
in the `1.2` release notes). TensorRT-LLM removed the TensorRT backend outright — `trtllm-build`,
`trtllm-refit`, `trtllm-prune`, and every per-model `convert_checkpoint.py` script were deprecated.
PyTorch is now the only execution backend, and `trtllm-serve` loads the Hugging Face checkpoint
directly, compiling/optimizing it at load time. There is no separate build artifact to produce.

Rather than fabricate a `trtllm-build` transcript that could never have run against this
container image, this document records what was actually attempted (including the two build
paths that failed, and why), and documents the real, working alternative — `trtllm-serve` on the
PyTorch backend — as the engine-compilation-equivalent step. Every command below either ran on
the author's machine or is explicitly marked as a documented-but-failed attempt.

---

## 1.1 Environment Setup

### Hardware and host OS

| Item | Value |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 4090, 24 GB VRAM |
| Docker | Installed on host; NVIDIA Container Toolkit added (see below — GPUs were not visible to containers until this was installed) |

### Step 1 — NVIDIA Container Toolkit

Docker could not see the GPU (`--gpus=all` had no effect) until the NVIDIA Container Toolkit was
installed and registered as a Docker runtime.

```bash
# Add the NVIDIA container toolkit apt repo and its signing key
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Register the NVIDIA runtime with the Docker daemon and restart it
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

| Command / flag | What it does | Why |
|---|---|---|
| `nvidia-ctk runtime configure --runtime=docker` | Edits `/etc/docker/daemon.json` to register `nvidia` as an available OCI runtime for Docker | This is the actual fix — without it, `--gpus=all` is accepted by the CLI but silently does nothing |
| `systemctl restart docker` | Reloads the daemon so the new runtime config takes effect | `daemon.json` changes are not picked up until the daemon restarts |

### Step 2 — NGC authentication and image pull

```bash
docker login nvcr.io
# username: $oauthtoken
# password: $NGC_API_KEY      (NGC personal API key — redacted; generated from an NGC account)

sudo docker pull nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22
```

| Argument | Explanation |
|---|---|
| `nvcr.io` | NVIDIA's container registry (NGC). All official TensorRT-LLM/Triton images are published here, not Docker Hub. |
| `username: $oauthtoken` | Literal, fixed username NGC requires for API-key based docker logins — it is not an actual username, it tells NGC's registry to authenticate the credential that follows as an API key. |
| `password: $NGC_API_KEY` | The NGC personal API key (redacted here; kept out of version control). Authenticates the pull against the account's entitlements. |
| `nvidia/tensorrt-llm/release:1.3.0rc22` | The official TensorRT-LLM release image. Tag `1.3.0rc22` was chosen because it was the current release candidate on NGC at the time and is the version this whole write-up is pinned to. |

### Step 3 — Run the container

```bash
sudo docker run --rm -it \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --gpus=all \
  -v ~/Nvidia_Tensor_RT/workspace:/app/tensorrt_llm/workspace \
  nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22
```

| Flag | What it does | Why this value |
|---|---|---|
| `--rm` | Deletes the container when it exits | This is an interactive exploration container, not the long-lived server — no reason to keep dead containers around |
| `-it` | Allocates a TTY and keeps STDIN open | Needed for an interactive shell inside the container |
| `--ipc=host` | Shares the host's IPC namespace with the container | PyTorch's multiprocessing data loaders and TensorRT-LLM's multi-process executor use `/dev/shm`-backed shared memory; the container's small default `/dev/shm` causes silent hangs/crashes without this |
| `--ulimit memlock=-1` | Removes the cap on locked (pinned) memory | CUDA pinned-memory allocations (used for fast host↔device transfers) fail past the default 64 KB limit without this |
| `--ulimit stack=67108864` | Raises the stack size limit to 64 MB | Recommended by NVIDIA's TensorRT-LLM container docs to avoid stack-overflow crashes in some of the native/C++ extensions |
| `--gpus=all` | Exposes all host GPUs to the container via the NVIDIA Container Runtime | Only one GPU is present (the RTX 4090), so this is equivalent to `--gpus device=0` here, but `all` is the standard/portable form |
| `-v ~/Nvidia_Tensor_RT/workspace:/app/tensorrt_llm/workspace` | Bind-mounts a host directory into the container at `/app/tensorrt_llm/workspace` | Keeps downloaded model weights, quantized checkpoints, and scripts on the host filesystem (and editable from the host in VS Code) instead of inside the ephemeral container layer, so nothing is lost when the container exits |

**Alternatives / trade-offs considered:**
- `--shm-size=<N>g` instead of `--ipc=host` — more isolated (doesn't share the whole host IPC
  namespace) but requires guessing a size up front; `--ipc=host` was simpler for a single-user dev
  box and is what NVIDIA's own quickstart docs use.
- `--gpus device=0` — more explicit/safer on a multi-GPU box (prevents a stray process from
  grabbing the wrong GPU), not needed here with a single GPU.

---

## 1.2 Model Acquisition & Checkpoint Conversion

### Model acquisition

Weights and tokenizer were pulled from Hugging Face with the `hf` CLI:

```bash
hf download Qwen/Qwen3.5-9B --local-dir ./workspace/models/qwen3.5-9b --token $HF_TOKEN
```

| Argument | Explanation |
|---|---|
| `Qwen/Qwen3.5-9B` | The Hugging Face repo ID for the base checkpoint targeted by this assessment |
| `--local-dir ./workspace/models/qwen3.5-9b` | Downloads into the bind-mounted workspace (see 1.1) rather than the default `~/.cache/huggingface`, so the weights persist across container restarts and are visible from the host |
| `--token $HF_TOKEN` | Hugging Face access token (redacted). Needed because Qwen3.5 is a gated/rate-limited repo for anonymous pulls at the volume required here |

Files live inside the container at `/app/tensorrt_llm/workspace/models/qwen3.5-9b` (i.e.
`~/Nvidia_Tensor_RT/workspace/models/qwen3.5-9b` on the host, via the bind mount).

### Checkpoint conversion — attempted, and why there is no conversion artifact

**Attempt 1 — `trtllm-build` (fails: command does not exist)**

```bash
trtllm-build \
  --hf-model-dir ./models/qwen3.5-9b \
  --output_dir engines/qwen3.5-9b-fp16-bs1-seq4k \
  --dtype float16 \
  --max-batch-size 1 \
  --max-input-len 4096 \
  --max-output-len 512
```

Result: `trtllm-build` is not an installed console script in the `1.3.0rc22` image. As of
TensorRT-LLM's `1.2` release, the TensorRT backend — and every CLI built around it
(`trtllm-build`, `trtllm-refit`, `trtllm-prune`, `LLM(backend="tensorrt")`, and the per-model
`convert_checkpoint.py` scripts) — was removed outright. PyTorch is now the sole execution
backend, and the equivalent of "conversion" is simply pointing `trtllm-serve` at the raw HF
checkpoint directory (see §1.3) — there is no intermediate TensorRT-LLM-format checkpoint to
produce or inspect.

| Flag (as intended, had it existed) | Meaning |
|---|---|
| `--hf-model-dir` | Source Hugging Face checkpoint directory |
| `--output_dir` | Where the converted/compiled artifact would be written |
| `--dtype float16` | Compute precision for the conversion — FP16 chosen over BF16 for broader kernel support on the pre-Blackwell RTX 4090, and over FP32 to fit in 24 GB |
| `--max-batch-size 1` | Upper bound on concurrent requests baked into the engine at build time (legacy TensorRT engines are shape-specialized) |
| `--max-input-len` / `--max-output-len` | Upper bounds on prompt and generation length, also baked into the legacy engine's static shape profile |

**Attempt 2 — legacy `convert_checkpoint.py` from an older TensorRT-LLM commit (fails: library/script version mismatch)**

After finding a tutorial that still used the classic build flow, an older commit of the
TensorRT-LLM repo (pre-`1.2`, back when the TensorRT backend and per-model conversion scripts
still existed) was cloned specifically to recover the Qwen `convert_checkpoint.py`:

```bash
python3 TensorRT-LLM/examples/models/core/qwen/convert_checkpoint.py \
  --model_dir ./models/qwen3.5-2b \
  --output_dir ./models/qwen3.5-2b-engine \
  --dtype bfloat16 \
  --tp_size 1 \
  --pp_size 1 \
  --workers 4 \
  --use_parallel_embedding
```

| Flag | Meaning |
|---|---|
| `--model_dir` | Source HF checkpoint |
| `--output_dir` | Destination for the TensorRT-LLM–format checkpoint (pre-engine-build intermediate representation) |
| `--dtype bfloat16` | Precision for the converted checkpoint — BF16 has the same exponent range as FP32 (more stable for models with large activation outliers) at half the memory of FP32 |
| `--tp_size 1` / `--pp_size 1` | Tensor-parallel / pipeline-parallel degree — both `1` because this is a single-GPU box, no model sharding needed |
| `--workers 4` | Number of parallel worker processes used to convert checkpoint shards | Trade-off: higher values convert faster but use more host RAM simultaneously |
| `--use_parallel_embedding` | Splits the embedding table across ranks | No effect at `tp_size=1`, included only because the example command carried it over from a multi-GPU recipe |

Result: the *script* is from an old commit, but the *installed* `tensorrt_llm` Python package in
the `1.3.0rc22` container is the current one — its internal APIs have diverged enough that the
legacy script fails against it. Downgrading the package to match the script would mean giving up
`1.3.0rc22` (and its Qwen3.5 support) entirely, which defeats the purpose. This confirmed the
conversion/build step is genuinely gone for this model on this TensorRT-LLM version, not just a
missing flag or a documentation gap.

**Conclusion:** on TensorRT-LLM `1.3.0rc22`, "checkpoint conversion" and "engine compilation" for
Qwen3.5 collapse into a single step — pointing `trtllm-serve --backend pytorch` at the raw HF
directory. That step, and every flag in it, is documented in full in §1.3.

---

## 1.3 "Engine Compilation" — the PyTorch-backend equivalent

There is no `.engine` artifact in this workflow (see §1.2). The closest equivalent —
the command that takes the raw HF checkpoint and produces a running, optimized model — is
`trtllm-serve` itself. All the decisions that would normally live in a `trtllm-build` invocation
(precision, batch size, sequence-length limits, KV-cache budget) are instead passed directly to
`trtllm-serve` as launch flags.

### Attempt on the 9B checkpoint (initial failure, before quantization)

```bash
trtllm-serve ./models/qwen3.5-9b \
  --backend pytorch \
  --max_batch_size 1 \
  --max_num_tokens 4096 \
  --max_seq_len 4608
```

Result: model did not load in FP16 within 24 GB of VRAM, which is what motivated the
quantization work described in §1.7.

### Final, working command (Qwen3.5-2B, FP16, PyTorch backend)

```bash
trtllm-serve ./workspace/models/qwen3.5-2b/ \
  --host 0.0.0.0 \
  --port 8000 \
  --backend pytorch \
  --tp_size 1 \
  --max_batch_size 32 \
  --max_num_tokens 8192 \
  --max_seq_len 4096 \
  --kv_cache_free_gpu_memory_fraction 0.9 \
  --trust_remote_code
```

| Flag | What it does | Why this value / trade-offs |
|---|---|---|
| `./workspace/models/qwen3.5-2b/` | Path to the raw HF checkpoint to load and serve | The smaller Qwen3.5-2B — see §1.7 for why the 9B was dropped |
| `--host 0.0.0.0` | Binds the HTTP server to all interfaces inside the container | Needed so the port published with `-p 8000:8000` on `docker run` can actually reach the process; `127.0.0.1` would only be reachable from inside the container |
| `--port 8000` | TCP port for the OpenAI-compatible HTTP server | Arbitrary but conventional choice; matched on the `docker run -p 8000:8000` mapping |
| `--backend pytorch` | Selects TensorRT-LLM's PyTorch-native execution backend | Mandatory on this release — the legacy `tensorrt` backend was removed (§1.2) |
| `--tp_size 1` | Tensor-parallel degree | Single GPU, no sharding possible or needed |
| `--max_batch_size 32` | Maximum number of sequences the scheduler will batch together | 32 is generous headroom for a single interactive tester on a 2B model; a lower value (e.g. 4–8) would use less KV-cache reservation and is more appropriate under real concurrency limits, a higher value risks OOM under bursty load |
| `--max_num_tokens 8192` | Cap on total tokens (across the batch) processed per forward-pass iteration | Bounds per-step compute/memory; set well above `max_seq_len` to allow multiple short sequences to batch together in one step |
| `--max_seq_len 4096` | Maximum combined prompt + generation length for any single sequence | Matches the assessment's Part 1 scope (no long-context testing); requests exceeding this are rejected rather than silently truncated |
| `--kv_cache_free_gpu_memory_fraction 0.9` | Fraction of *currently free* GPU memory (after model weights are loaded) that the KV-cache paged allocator is allowed to claim | `0.9` is aggressive — it maximizes achievable batch size/context length on a memory-constrained 24 GB card, at the cost of leaving little headroom for anything else running on the GPU. A safer production value would be `0.7`–`0.8` |
| `--trust_remote_code` | Allows executing custom `modeling_*.py` code shipped inside the HF repo instead of only built-in `transformers` model classes | Required — Qwen3.5's hybrid gated-DeltaNet/attention architecture (`Qwen3_5ForConditionalGeneration`) ships as custom modeling code, not (yet) a class built into a stable `transformers` release, checked from a Github issue |

### Making it a persistent server

The first background attempt used a bare `docker run -d` with no command, which restarted in a
loop (`--restart unless-stopped` kept relaunching a container whose entrypoint immediately
exited idle). The fix was to pass the `trtllm-serve` invocation itself as the container's
foreground command, so the container's main process *is* the server and stays alive:

```bash
sudo docker run -d \
  --restart unless-stopped \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --gpus=all \
  -p 8000:8000 \
  -v ~/Nvidia_Tensor_RT/workspace:/app/tensorrt_llm/workspace \
  --name trtllm-server \
  nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22 \
  trtllm-serve ./workspace/models/qwen3.5-2b/ \
    --host 0.0.0.0 --port 8000 --backend pytorch --tp_size 1 \
    --max_batch_size 32 --max_num_tokens 8192 --max_seq_len 4096 \
    --kv_cache_free_gpu_memory_fraction 0.9 --trust_remote_code
```

| New flag vs. the interactive run in §1.1 | What it does | Why |
|---|---|---|
| `-d` | Detached mode | Server should keep running after the shell disconnects |
| `--restart unless-stopped` | Restarts the container automatically (on crash or host reboot) unless it was explicitly `docker stop`-ped | Standing service, not a one-off task |
| `-p 8000:8000` | Publishes container port 8000 to the same host port | This was missed on the very first background run — the container was up but unreachable until this was added (§1.7) |
| `--name trtllm-server` | Fixed container name | Lets `docker logs -f trtllm-server` / `stop` / `start` / `exec` target it without looking up an ID each time |
| trailing `trtllm-serve ...` | Overrides the image's default CMD | This is what actually fixed the restart loop — without a long-running foreground process, `--restart unless-stopped` just restarts an immediately-exiting container forever |

Operational commands used day-to-day:

```bash
docker logs -f trtllm-server      # tail server logs
docker stop trtllm-server         # stop
docker start trtllm-server        # start again (keeps the same config)
docker exec -it trtllm-server bash  # shell into the running container
```

---

## 1.4 Inference

### Interface

`trtllm-serve` exposes an OpenAI-compatible HTTP API (`/v1/chat/completions`,
`/v1/completions`) on the port configured in §1.3. Both a `curl` example and a Python client are
provided in [`scripts/`](scripts/) (deliverable 1.6):

- [`scripts/08_client_inference.py`](scripts/08_client_inference.py) — Python client (text and
  image/multimodal prompts) against the OpenAI-compatible endpoint.
- [`scripts/09_client_curl.sh`](scripts/09_client_curl.sh) — equivalent `curl` request.

---

## 1.5 Reproducibility, Version Pinning & Hardware Disclosure

| Item | Value |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 4090, 24 GB VRAM |
| Container image (final, working) | `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc22` |
| Container image (also pulled, for Part 2 compatibility testing) | `nvcr.io/nvidia/tensorrt-llm/release:1.2.1` |
| Execution backend | PyTorch (`--backend pytorch`) — the only backend available; the legacy TensorRT backend is removed as of TensorRT-LLM `1.2` |
| Model served (final, working) | `Qwen/Qwen3.5-2B` (base/original weights, FP16) |
| Model attempted (blocked) | `Qwen/Qwen3.5-9B` — FP16 didn't fit in 24 GB; FP8 quantized version hit a TensorRT-LLM weight-mapper bug (§1.7) |
| Quantization method attempted on the 9B | FP8 (dynamic, weights + activations) via `llm-compressor` (vLLM project), `compressed-tensors` format | Reduced footprint to ~21 GB, but the resulting checkpoint could not be *served* by TensorRT-LLM `1.3.0rc22` — see §1.7, Appendix 1.1 |

**Reproducing this from scratch:**

1. Run [`scripts/01_setup_container_toolkit.sh`](scripts/01_setup_container_toolkit.sh) once per
   host.
2. Run [`scripts/02_docker_login_and_pull.sh`](scripts/02_docker_login_and_pull.sh) with
   `NGC_API_KEY` set in your shell environment.
3. Run [`scripts/03_run_dev_container.sh`](scripts/03_run_dev_container.sh) to get an interactive
   shell with GPU access and the workspace mounted.
4. Inside the container, run
   [`scripts/04_download_model.sh`](scripts/04_download_model.sh) with `HF_TOKEN` set.
5. `scripts/05_legacy_engine_build_attempts.sh` reproduces (and documents the failure of) the two
   conversion paths described in §1.2 — informational only, not required for a working deployment.
6. Run [`scripts/07_serve_model.sh`](scripts/07_serve_model.sh) to launch the server exactly as in
   §1.3.
7. Query it with [`scripts/08_client_inference.py`](scripts/08_client_inference.py) or
   [`scripts/09_client_curl.sh`](scripts/09_client_curl.sh).

---

## 1.7 Issues Encountered and How I Solved Them

1. **GPUs not visible inside the container.** `--gpus=all` was accepted but the container saw no
   GPU. Cause: the NVIDIA Container Toolkit wasn't installed/registered with Docker yet. Fixed by
   installing `nvidia-container-toolkit` and running `nvidia-ctk runtime configure --runtime=docker`
   followed by a Docker daemon restart (§1.1).

2. **`trtllm-build` not found.** TensorRT-LLM `1.3.0rc22` has no `trtllm-build` console script.
   Root cause: as of the `1.2` release, the legacy TensorRT backend and every CLI/script built
   around it were removed in favor of the PyTorch-native `trtllm-serve` path (confirmed against
   the official `1.2` release notes' "[BREAKING CHANGE] TensorRT backend removed" entry). Resolved
   by switching the entire Part 1 workflow to `trtllm-serve --backend pytorch` (§1.3), which loads
   the HF checkpoint directly with no separate build step.

3. **Qwen3.5-9B didn't fit in 24 GB VRAM at FP16.** Attempted FP8 quantization to shrink it.

4. **NVIDIA ModelOpt's `quantize.py` doesn't support the Qwen3.5 architecture.** Its
   `MODEL_NAME_PATTERN_MAP` has no entry for `Qwen3_5ForConditionalGeneration` — only the older
   `QWen` and `Qwen2VLForConditionalGeneration` classes are recognized. Worked around this by
   switching quantization tools entirely, to vLLM's `llm-compressor`.

5. **`llm-compressor` had no ready-made Qwen3.5 example.** Adapted the project's
   `qwen3_vl_moe_fp8_example.py` (for the architecturally-related Qwen3-VL-MoE) to target
   Qwen3.5, using FP8 dynamic quantization of both weights and activations. Quantization
   completed successfully and reduced peak VRAM from "didn't fit" to ~21 GB — but four tokenizer
   /preprocessor files (`vocab.json`, `merges.txt`, `preprocessor_config.json`,
   `video_preprocessor_config.json`) were dropped by the quantization export and had to be
   manually copied back from the original checkpoint directory before the quantized model
   directory was usable.

6. **The FP8-quantized 9B model crashed on load in `trtllm-serve` (see Appendix 1.1 below), even
   though quantization itself succeeded.** Root cause, from the traceback: Qwen3.5-9B is a hybrid
   architecture where most layers use gated-DeltaNet linear attention (`linear_attn`) and only
   every 4th layer uses regular full attention. The quantization config correctly lists all
   `linear_attn` submodules under `ignore` (i.e. kept in full precision, un-quantized). But
   TensorRT-LLM `1.3.0rc22`'s `qwen3_5_weight_mapper.py` unconditionally tries to dequantize
   `linear_attn` weights as if they *were* per-tensor FP8-scaled — it grabs a mismatched scale
   tensor (shape `32`, apparently left over from a neighboring quantized module) and tries to
   multiply it against the full `4096`-dim weight tensor, producing a shape-mismatch crash. This
   is a bug in this TensorRT-LLM release's Qwen3.5 weight-mapping code, not a mistake in the
   quantization config. No workaround was found within the assessment's time budget; documented
   here rather than silently worked around.

7. **9B still doesn't fit even considering the above — switched to the 2B checkpoint from the
   same model family** (`Qwen/Qwen3.5-2B`) to get an end-to-end, actually-running deployment for
   this assessment, rather than leaving Part 1 with no working server at all. It served correctly
   in FP16 on the PyTorch backend on the first attempt (§1.3).

8. **Background container kept restarting in a loop.** `docker run -d --restart unless-stopped`
   with no explicit command exits immediately (nothing keeps the container's foreground process
   alive), so Docker kept relaunching it. Fixed by passing the full `trtllm-serve ...` invocation
   as the container's command, so the server process itself is what Docker supervises (§1.3).

9. **Server unreachable from outside the container on the very first background run.** The port
   mapping (`-p 8000:8000`) was left out of that `docker run` command. Fixed by adding it (§1.3).

10. **Explored alternative pre-quantized checkpoints for the 9B** (`mlx-community/Qwen3.5-9B-MLX-4bit`,
    `QuantTrio/Qwen3.5-9B-AWQ`) while the FP8 issue above was being investigated. MLX was ruled
    out immediately — it's Apple-unified-memory-specific with a completely different, incompatible
    weight/graph format from TensorRT-LLM's ahead-of-time-compiled engines (this also rules out
    GGUF for the same reason: incompatible runtime, not just format). The AWQ checkpoint looked
    more promising (claims compatibility with `transformers`, vLLM, and SGLang), so it was served
    with the same `trtllm-serve` command used for the working 2B model. It fails at load time,
    before any weights are read: TensorRT-LLM detects the pre-quantized checkpoint and then raises
    `NotImplementedError: Unsupported quantization_config` (Appendix 1.2). Cause: this is an
    **AutoAWQ**-style export (`quant_method: 'awq'`, `version: 'gemm'`, 4-bit/group-128), and
    `1.3.0rc22`'s `_update_from_hf_quant_config` only accepts ModelOpt and `compressed-tensors`
    exports. TensorRT-LLM does support INT4-AWQ, but only from a ModelOpt-produced checkpoint —
    and ModelOpt can't quantize Qwen3.5 at all (issue 4). No flag changes this, which closed the
    last path to a working 9B and led to the 2B fallback (issue 7).

11. **(Part 2 spillover, noted here for completeness)** While checking Triton/TensorRT-LLM backend
    version compatibility for Part 2, hit `ImportError: cannot import name 'AutoModelForVision2Seq'
    from 'transformers'` after upgrading `transformers` to try to match an older TensorRT-LLM
    release. Root cause: `AutoModelForVision2Seq` was deprecated in favor of
    `AutoModelForImageTextToText` and has been removed entirely in `transformers` 5.x. This
    confirmed that pinning TensorRT-LLM and Triton backend versions together (rather than
    independently upgrading libraries underneath either one) is required — see Part 2
    documentation for how this was ultimately handled.

### Appendix 1.1 — FP8 9B load failure, key excerpt

```text
[TRT-LLM] [E] [executor] Failed to initialize executor on rank 0: The size of tensor a (4096)
must match the size of tensor b (32) at non-singleton dimension 1
...
File ".../tensorrt_llm/_torch/models/checkpoints/hf/qwen3_5_weight_mapper.py", line 365, in
_dequantize_linear_attn_fp8_per_tensor
    (weight.to(torch.float32) * scale.to(torch.float32)).to(target_dtype).contiguous()
RuntimeError: The size of tensor a (4096) must match the size of tensor b (32) at non-singleton
dimension 1
```

Full traceback captured in the working notes; trimmed here to the load-bearing frames.

### Appendix 1.2 — AWQ 9B load failure, key excerpt

```text
[TRT-LLM] [I] [llmapi] Found quantization_config field in
  workspace/models/qwen3.5-9b-awq/config.json, pre-quantized checkpoint is used.
[TRT-LLM] [I] [llmapi] Use quantization_config from .../config.json:
  quantization_config={'quant_method': 'awq', 'bits': 4, 'group_size': 128,
  'version': 'gemm', 'zero_point': True, 'modules_to_not_convert':
  ['visual', 'linear_attn', 'self_attn', 'model.layers.0.', 'mtp']}
...
File ".../tensorrt_llm/llmapi/llm_utils.py", line 282, in _update_from_hf_quant_config
    raise NotImplementedError(
NotImplementedError: Unsupported quantization_config: {'quant_method': 'awq', 'bits': 4,
'group_size': 128, 'version': 'gemm', 'zero_point': True, 'modules_to_not_convert':
['visual', 'linear_attn', 'self_attn', 'model.layers.0.', 'mtp']}.
```

The crash is in config parsing, not weight loading — the run never reaches the weight mapper that
broke on the FP8 checkpoint (Appendix 1.1).
