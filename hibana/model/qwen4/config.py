# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen4-35B-A3B checkpoint and geometry (RadixArk's NVFP4 export): Flash-Next's architecture at a smaller
size, served by the Flash-Next model code (`target.QWEN4` replaces FLASHNEXT's geometry)."""

MODEL_ID = "RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
MODEL_CACHE_KEY = "models--RadixArk--Qwen4-35B-A3B-NVFP4"
MODEL_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
# The Jinja chat template and `tokenizers` vocabulary (the Qwen3.5 BPE) beside the checkpoint's Python encoder
TOKENIZER_DIR = "tokenizer-compat"
# The protocol tags its vocabulary marks special, decoded as text as in the Qwen3.8 vocabularies (same ids), so the
# reply parsers see them
TEXT_TOKENS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")
# Its template's reasoning efforts are xhigh, high (the default), low and off (thinking off): low and medium ask for
# less than the default (as Nemotron's efficient reasoning), high for the default, xhigh and max for more.
TEMPLATE_EFFORTS = {"minimal": "low", "low": "low", "medium": "low", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
# No calibrated 3-bit copies yet: every profile serves the checkpoint's NVFP4 experts.
W3_REPO = W3_REVISION = None

HIDDEN_SIZE = 2048
NUM_LAYERS = 40
# Three Gated DeltaNet layers then one sparse-attention layer, ten times.
LAYER_TYPES = tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(NUM_LAYERS))
NUM_ATTENTION_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
LINEAR_NUM_VALUE_HEADS = 32
MAX_POSITION_EMBEDDINGS = 1_048_576

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
MOE_INTERMEDIATE_SIZE = 512
SHARED_EXPERT_INTERMEDIATE_SIZE = 512
HC_LOWRANK = 256
PLE_EMBED_DIM = 2048
# RadixArk's DFlash2 draft: five sliding-window layers (2,048 tokens) reading target layers 19-35, a block of 8.
# The draft reads each tapped layer's output as the next layer's attention input (SGLang's Qwen4 capture), not
# Flash-Next's stream mean
DRAFT_FEATURES = "attn_input"
DRAFT_PINS = {
    "dflash2": ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"),
    # DMTP (arXiv 2611.37561): the block drafter that continues the MTP head's first token (proposers/dmtp.py)
    "dmtp": ("Piggy12/Qwen4-35B-A3B-dmtp", "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe"),
}

# Resident weights: NVFP4 experts ~18 GB, BF16 trunk ~4 GB, FP8 n-gram table, embeddings and head, plus one layer's
# expert shards staged during the load.
WEIGHT_LOAD_PEAK_BYTES = 56 * 2**30
PREFILL_CHUNK = 4096
SOLO_PREFILL_CHUNK = 8192
