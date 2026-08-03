# Reproducible build of the Triton + TensorRT-LLM 1.3.0rc22 environment that serves
# Qwen3.5 on the PyTorch backend.
#
# Every RUN below corresponds to a diagnosed failure documented in DOCUMENTATION.md.
# The order matters — each step was derived by isolating one variable at a time.
#
# Build:
#   docker build -t triton-qwen35:trtllm-1.3.0rc22 .
#
# docker run --rm -it \
#     --gpus all \
#     --ipc=host \
#     --ulimit memlock=-1 \
#     --ulimit stack=67108864 \
#     -p 8000:8000 \
#     -p 8001:8001 \
#     -p 8002:8002 \
#     -v ~/Nvidia_Tensor_RT/workspace:/opt/tritonserver/workspace \
#     triton-qwen35:trtllm-1.3.0rc22

FROM nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3

# ---------------------------------------------------------------------------
# Fix 1 — the stock image ships two mutually incompatible packages
#
# tensorrt_llm's serve/responses_utils.py imports `PartReasoningText` from the
# openai SDK at module scope, but the bundled openai predates that symbol. Because
# py_executor.py imports that module eagerly, the core executor cannot load at all.
# This breaks ANY model on the llmapi path, out of the box, unrelated to Qwen3.5.
# ---------------------------------------------------------------------------
RUN pip install -U openai

# ---------------------------------------------------------------------------
# Fix 2 — upgrade TensorRT-LLM and transformers as a MATCHED PAIR 
#
# Neither upgrade works alone:
#   - transformers 4.57.3          -> KeyError: 'qwen3_5' (no config class registered)
#   - transformers 5.x + trtllm 1.2 -> ImportError: AutoModelForVision2Seq (removed in 5.x)
#   - trtllm 1.2.1                  -> has no modeling_qwen3_5.py at all
#
# This also replaces NVIDIA's CUDA-patched torch 2.10.0a0+...nv25.12 with the public
# torch 2.11.0+cu130 wheel, because tensorrt_llm 1.3.0rc22 pins torch==2.11.0 exactly.
# That replacement was verified safe — public wheels ship their own CUDA runtime, so
# only the HOST DRIVER must be compatible:
#   python -c "import torch; print(torch.cuda.is_available())"  ->  True
#
# transformers is pinned explicitly rather than left to the resolver so the version is
# reproducible and matches the one validated in Part 1.
# ---------------------------------------------------------------------------
RUN pip install "tensorrt_llm==1.3.0rc22" "transformers==5.5.4"

# ---------------------------------------------------------------------------
# Fix 3 — repair the CUTLASS DSL install (§2.8, Step 8 Result 3)
#
# nvidia-cutlass-dsl-libs-base and -libs-cu13 BOTH declare ownership of the same
# files (nvidia_cutlass_dsl.pth and python_packages/cutlass/__init__.py). Installed
# sequentially by the resolver above, one distribution's uninstall step deletes the
# other's files, leaving the directory tree without its __init__.py or .pth. Python
# then resolves `cutlass` as a PEP 420 namespace package with no submodules, and
# tensorrt_llm fails with:
#   ImportError: cannot import name 'Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner'
#
# Reinstalling both in a SINGLE transaction makes pip resolve the file overlap correctly.
# ---------------------------------------------------------------------------
RUN pip install --force-reinstall --no-deps \
        "nvidia-cutlass-dsl-libs-base==4.5.0" \
        "nvidia-cutlass-dsl-libs-cu13==4.5.0"


EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/opt/tritonserver/workspace/triton_model_repo"]
# CMD ["tritonserver", "--model-repository=/opt/tritonserver/workspace/triton_model_repo_multimodal"]

# ---------------------------------------------------------------------------
# KNOWN REMAINING ISSUES (documented, not fixed — see §2.8)
#
# 1. numpy conflict, unresolvable:
#      tensorrt_llm 1.3.0rc22 requires numpy>=2.0.0,<2.4
#      tritonserver  2.71.0    requires numpy<2
#    Mutually exclusive. numpy 2.3.5 is installed, satisfying TRT-LLM. Triton has not
#    failed in practice, but `pip check` flags it and it is the most likely source of
#    a future fault.
#
# 2. tritonfrontend 2.71.0 requires pydantic==2.10.6; pydantic 2.13.4 is installed.
# ---------------------------------------------------------------------------
