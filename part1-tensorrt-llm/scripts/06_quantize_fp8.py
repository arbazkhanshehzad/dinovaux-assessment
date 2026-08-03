"""
FP8 (dynamic, weights + activations) quantization of Qwen3.5-9B using
`llm-compressor` (the vLLM project's quantization toolkit) — NOT NVIDIA
ModelOpt, because ModelOpt's quantize.py has no entry for
`Qwen3_5ForConditionalGeneration` in its MODEL_NAME_PATTERN_MAP (see
DOCUMENTATION.md §1.7, issue 4).

Adapted from llm-compressor's own multimodal FP8 example
(`examples/quantization_w8a8_fp8/qwen3_vl_moe_fp8_example.py`,
https://github.com/vllm-project/llm-compressor) which targets the
architecturally-related Qwen3-VL-MoE, retargeted here at Qwen3.5.

Quantization itself succeeded and dropped peak load from "doesn't fit in
24GB" to ~21GB. Serving the *result* on TensorRT-LLM 1.3.0rc22 then failed —
see Appendix 1.1 in DOCUMENTATION.md; that failure is in TensorRT-LLM's
weight-loading code, not in this script.
"""

from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

# NOTE: Requires a minimum of transformers 4.57.0

MODEL_ID = "./models/qwen3.5-9b"

# Load model.
with load_context(Qwen3_5ForConditionalGeneration):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# Configure the quantization algorithm and scheme.
# In this case, we:
#   * quantize the weights to fp8 with channel-wise quantization
#   * quantize the activations to fp8 with dynamic token activations
# NOTE: only datafree quantization is supported for Qwen3-VL-MoE currently
recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",
    ignore=[
        "re:.*lm_head",
        "re:model.visual.*",
        "re:.*mlp.gate$",
    ],
)

# Apply quantization.
oneshot(model=model, recipe=recipe)

# Save to disk in compressed-tensors format.
SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-FP8-DYNAMIC"
model.save_pretrained(SAVE_DIR)
processor.save_pretrained(SAVE_DIR)