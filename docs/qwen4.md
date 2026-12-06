# Qwen4-35B-A3B

`hibana serve qwen4` serves `Qwen/Qwen4-35B-A3B` (text, and images with `HIBANA_VISION=1`), as RadixArk's NVFP4 export
(`RadixArk/Qwen4-35B-A3B-NVFP4`), on one Spark, on port 30008. `qwen4-35b` and `35b` are aliases. The checkpoint is
pinned in `hibana/model/qwen4/config.py` and downloaded by the normal launcher (47 GB).

```bash
hibana serve qwen4
hibana serve qwen4 --exact
HIBANA_PROPOSER=mtp hibana serve qwen4       # the MTP head instead of the profile's drafter
hibana chat qwen4
```

## The model

Qwen4 is Flash-Next's architecture at a smaller size, so the Flash-Next model code serves it (`target.QWEN4` replaces
`FLASHNEXT`'s geometry; [Flash-Next](flashnext.md) describes the blocks): three Gated DeltaNet layers then one
sparse-attention layer, ten times; hyper-connections over four residual streams; the PLE n-gram embedding before layer
1; a routed MoE with a shared expert in every layer; one MTP layer.

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Hidden size, layers | 2,560, 48 | 2,048, 40 |
| Attention heads (KV) / DeltaNet value heads | 24 (2) / 48 | 16 (2) / 32 |
| Routed experts, per token, width | 512, 10, 640 | 256, 8, 512 |
| Hyper-connection rank, PLE width, n-gram vocabulary | 320, 2,560, 20M | 256, 2,048, 10M |
| Context | 262,144 | 1,048,576 (served up to 262,144) |

The checkpoint's tensor names are Flash-Next's. RadixArk quantized only the routed experts (NVFP4) and the PLE table
(FP8, 128-byte rows where Flash-Next's are 160, read from the shards); attention, DeltaNet, hyper-connections, shared
experts, routers, embeddings, the vocabulary head and the MTP layer are the source BF16.

## Tokenizer and chat format

Qwen4 ships a Python chat encoder (`encoding_qwen4.py`, tiktoken) and, for Jinja runtimes, `tokenizer-compat/`: a
`tokenizers` vocabulary (the Qwen3.5 BPE, the Qwen3.8 ids) and a chat template, which Hibana serves
(`Target.tokenizer_dir`). The template is written for transformers (`generation` blocks), so it renders in that
dialect, as Inkling's does. Replies use the Qwen3.8 tags (`<think>`, `<tool_call>` with `<function=...>` and
`<parameter=...>`), so the Qwen reply parsers split them; the compat vocabulary marks those tags special, so the
server decodes them as text (`Target.text_tokens`). Tool results render under a `tool` role.

The reasoning effort is a system line, "Reasoning effort is set to X.", with xhigh, high (the default), low and off.
A client's effort maps onto it (`Target.template_efforts`): `none` turns thinking off, `minimal`, `low` and `medium`
ask for `low`, `high` for `high`, `xhigh` and `max` for `xhigh`.

## Images

With `HIBANA_VISION=1` the checkpoint's vision tower is served (0.84 GiB of BF16 weights; with the 2.3 GiB reserved for
one encode at the pixel cap, the pools get about 3.2 GiB less memory), and the API serves image input on it
([images](api.md#images)): one token per 32 x 32 pixels after the resize to 65,536-16,777,216 pixels, the interleaved
M-RoPE of the text config (`[11, 11, 10]` over the first quarter of the head) rotating each token by its row and column,
and the drafter and the sparse attention indexer serving image requests as text ones.

The tower has the Qwen3.8 checkpoints' shape (`model/qwen_vision.py`), so it shares that module's weights,
preprocessing (bitwise the checkpoint's own processor's), grid and encoder protocol, but not its rounding: `QwenVision`
follows the FP32 reference (FP32 frequencies, the temporal kernel folded into one linear) and fuses its norms and GELU,
and agrees with the BF16 reference the served model is to a cosine of 0.999 on six test images (0.92 for the worst
embedding). `model/qwen4/vision.py` keeps the reference's rounding instead: the Conv3d patch embedding, the position
table's four taps summed in FP32, the rotary angles in FP32 from the reference's BF16 frequency buffer, unfused norms and
GELU, and the merger's erf GELU. Against `Qwen4ExpVisionModel` itself (transformers 5.19, as SGLang's image has it) the
tower is bitwise on six images. `tests/gpu/test_qwen_vision.py` covers it with transformers 5.15's Qwen3-VL vision
model under that rotary.

The encode shares `QwenVision`'s rotary kernel (`kernels/vision.py`, bitwise the reference's FP32 rotary) but not its
fused norms and GELU: 0.10 s for 1,024 tokens, 0.81 s for 4,096 and 9.3 s for 16,384 on one GB10, where `QwenVision`
takes 0.09, 0.76 and 9.0 s.

## Drafters

Each profile drafts with the drafter measured fastest there: RadixArk's DFlash2 draft
(`RadixArk/Qwen4-35B-A3B-Dflash2`, five sliding-window layers reading target layers 19-35, a block of 8) in `exact` and
`fast`, the MTP head in `throughput`; `HIBANA_PROPOSER` chooses either. Past 2,047 tokens DFlash2 drafts on the far
pages the target attends to most ([operations](operations.md)).

The draft reads each tapped layer as the next layer's attention input: the four streams as that layer's
hyper-connection mixes and normalizes them, SGLang's capture for Qwen4 (`Target.draft_features`). Flash-Next's mean of
the output streams cost it: on GSM8K (thinking on, greedy, one request) it accepted 4.03 tokens a round against 5.73,
the model card's 5.8.

One Spark, 18 h2h prompts with thinking on; tok/s, the median of one request, else the aggregate:

| Profile, requests | DFlash2 greedy / T 0.7 | MTP greedy / T 0.7 |
|---|---|---|
| exact, 1 | **73.9 / 63.9** | 59.0 / 55.3 |
| fast, 1 | **95.5 / 102.0** | 84.6 / 88.5 |
| fast, 4 | **229.2 / 236.8** | 205.7 / 206.7 |
| throughput, 16 | 457.4 / 470.3 | **604.1 / 630.0** |
| throughput, 64 | 983.6 / 1,041.9 | **1,260.3 / 1,321.7** |

From 16 requests verification is wide enough that MTP's 3 rows a request beat DFlash2's block.

## Profiles

All three serve the NVFP4 experts (no calibrated 3-bit copies yet), NVFP4 K/V and the SSD tier. NVFP4 K/V is the
model's own arithmetic: Qwen4's attention rounds K and V through FP4 after RoPE (16-value blocks, an E4M3 scale of
amax / 6), the pool's format; SGLang round-trips them the same way whenever its cache is not FP4.

- **exact**: the BF16 trunk as published, exact verification of DFlash2's 7 drafts, up to 4 requests.
- **fast** (the default): DFlash2 (depth 9 for one request, 7 for two to four), its selector's top 16 from the 2-bit
  copy of the lm_head (a shortlist of 64 rescored by the FP8 rows: a draft 4.5 -> 2.8 ms; thinking on, 1 / 4 requests
  greedy and T 0.7 tok/s 97.9 / 106.1, 233.9 / 263.0 against 94.3 / 98.7, 223.9 / 241.2), the trunk and vocabulary
  head in FP8 at load, device-resident acceptance, expert sharing (each token keeps its top 4 of 8 experts, a decode or verify
  call reads at most 24 a request and 64 in all), and soft acceptance s = 0.5 for sampled requests. Greedy requests
  verify exactly.
- **throughput**: the MTP head, up to 128 requests decoded together, verifying 2 drafts from 16 requests, Flash-Next's
  sharing (12 experts a request), and the 8-bit DeltaNet state.

Quality, paired item by item against `exact` (200 items each, 4 requests at a time):

| Setting | GSM8K (thinking, greedy) | MMLU-Pro (greedy) | GSM8K (thinking, T 1.0) | MMLU-Pro (T 1.0) |
|---|---|---|---|---|
| exact | 98.5% | 83.5% | 98.0% | 82.5% |
| fast (DFlash2, sharing 24 a request) | 99.0% (+0.5) | 82.0% (-1.5) | | |
| fast with MTP (sharing 12 a request) | 98.0% (-0.5) | 83.0% (-0.5) | 97.5% (-0.5) | 83.0% (+0.5) |
| throughput (MTP, 16 at a time) | 99.0% (+0.5) | 83.0% (-0.5) | | |

None is significant (p >= 0.66). The model card reports 98.5% on the same 200 GSM8K items for this checkpoint
(SGLang, two GPUs).

DFlash2 shares 24 experts a request where MTP shares 12: its verify block of 8-10 rows split 12 below 2 of a token's 8,
and a JSON-schema reply ran into digits until its token cap. At 24 it closed as `exact` does; keeping 6 of 8 at 32
a request decoded slower (one request 86.4 / 90.1 tok/s against 95.5 / 102.0).

Greedy acceptance stays exact: with expert sharing, Flash-Next's relaxed top-3 within 2.0 sent 2 of 200 GSM8K answers
into a loop to the 16K cap and cost MMLU-Pro 3.5 points; top-2 within 0.5 was within noise but wrote 7-8% longer
answers for 4% faster decoding.

Throughput, closed-loop streams (greedy / T 0.7, tok/s in all):

| Streams | depth 2 from 16, up to 128 (served) | depth 3, up to 64 | depth 3, up to 128 |
|---|---|---|---|
| 16 | 632 / 650 | 599 / 623 | |
| 32 | | 803 / 846 | |
| 64 | 1,310 / 1,347 | 1,038 / 1,157 | 1,194 / 1,243 |
| 128 | 1,797 / 1,818 | | 1,652 / 1,707 |

Depth 1 at 128 decoded 1,745 / 1,772.

## Where a round goes

One request, MTP at depth 4 with the FP8 trunk: a round takes about 39 ms, 27 ms of it verifying 5 rows and 10 ms
drafting. Verification is close to memory bandwidth: the routed experts (about 35 distinct a layer for 5 rows) take
9.5 ms and the FP8 trunk and head 9.8 ms. Faster single-request decoding needs fewer bytes: calibrated 3-bit copies of
the trunk and experts, as Flash-Next serves.

## 3-bit copies

`fast` and `throughput` serve the FP8 trunk and NVFP4 experts until a calibrated 3-bit checkpoint exists: there are no
published copies yet. The path is wired (Flash-Next's `TrunkLinear` copies and the 3-bit expert kernel's `Qwen4Shape`),
so a calibration in Flash-Next's format ([calibration](w3-calibration.md)) serves with

```bash
HIBANA_W3_DECODE=1 HIBANA_W3_CHECKPOINT=/path/to/calibration hibana serve qwen4
```

or from `$HIBANA_RESULTS/w3-checkpoints/qwen4-current`; without one the setting falls back to the FP8 trunk with a
warning. With them on, DFlash2's selector reads the lm_head's 3-bit copy instead of the 2-bit one. A nearest-rounded
(uncalibrated) copy of every trunk matrix and expert cut a `fast` round at one request from about 31 to 21.7 ms; its
lower fidelity also lowered acceptance (math 4.8 -> 3.15 tokens a round).

A GPTQ calibration with Flash-Next's tools (`HIBANA_TARGET=qwen4`; trunk and routed experts, on 1,600 of Qwen4's own
thinking-on answers) kept acceptance (math 4.64 tokens a round, 202.7 tok/s at one request in process) but failed the
lossy-change gate against `exact`: KL 0.372 against a floor of 0.108 (fast without the copies: 0.124), HumanEval -8.5
points (p 0.003), x1.94 the speed. By part, in-process: the 3-bit experts alone KL 0.188, the trunk alone 0.290, the
3-bit vocabulary head +0.02 for x1.74 -> x1.94. The trunk would need quantization-aware distillation, as Flash-Next's
published trunk is trained.

## Limits

- One Spark: tensor parallel serves the 27B and Flash-Next.
- No calibrated 3-bit copies published yet: `fast` reads the FP8 trunk and NVFP4 experts unless one is given (above).
