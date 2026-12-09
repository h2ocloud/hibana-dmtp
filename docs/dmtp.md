# DMTP on Qwen4 (`HIBANA_PROPOSER=dmtp`)

DMTP (arXiv 2611.37561) drafts the first token T1 with the target's own MTP head and the next six with a DFlash-style
block drafter that is conditioned on the head's state. This is an experimental proposer for Qwen4 on one Spark:
`HIBANA_PROPOSER=dmtp hibana serve qwen4`. The default proposers are unchanged.

```bash
HIBANA_PROPOSER=dmtp hibana serve qwen4 --fast       # HIBANA_SPEC 7, depths 2:7,4:7, bf16 draft
```

## One round

1. The MTP head steps once from the pending token `A` (`MtpProposer.first_step`): `h_mtp`, the head's input (the MTP
   layer's hyper-connection mixer output, 2048 wide), and `T1 = argmax(lm_head(h_mtp))` through the draft head.
2. The block is always eight rows `[A, T1, M+1 .. M+6]` at positions `L .. L+7` (`M` the checkpoint's `mask_token_id`;
   the six mask ids are consecutive). Row 1 (`T1`) gets `Δ = proj(down_proj(RMSNorm(h_mtp)))` added to its embedding:
   linear, rank 256, no activation, a standard (not zero-centered) RMSNorm gamma.
3. Five hyper-connection decoder layers (four streams, `gated_residual_simple`, per-branch Gemma norm, a 2-tap grouped
   convolution around attention and MLP, a sigmoid output gate on attention, MLP outputs clamped to ±1000) run the block.
   Layers 0-3 attend a 2048-token window relative to each query, layer 4 the whole committed context; the block attends
   itself non-causally. Attention is 16 query / 2 KV heads of 256, queries and keys Gemma-normed, 64 of the 256 channels
   rotated (neox, θ = 1e7). The final hyper-connection mixer gives `[B, 8, 2048]`.
4. Rows 1..6 (each row predicts the *next* slot) go through the candidate selector: the target's head's top 16 per row,
   scored by a low-rank predecessor/successor lattice whose first predecessor is `T1`. The greedy walk gives T2..T7.
5. The target verifies `[A, T1..T7]` like any proposer's drafts. Nothing about verification is DMTP's.
6. After acceptance the MTP head's KV and the drafter's context K/V advance over the committed rows.

The context K/V of every layer are `k/v_proj(hidden_norm(fc(concat of five taps)))` of the target's features:
the attention inputs of layers 1, 11, 21 and 31 (the target's `attn_input` capture, as for DFlash2: layer
`L+1`'s mixed attention input, after its PLE) and the final hyper-connection mixer's output, which the proposer computes
from the verified `norm` stream.

## What it needs

- The drafter: `Piggy12/Qwen4-35B-A3B-dmtp`, pinned in `hibana/model/qwen4/config.py` (684.5 MiB, BF16, Apache-2.0 on its
  card). `HIBANA_DRAFT=<directory>` serves another checkpoint of the same form.
- Memory: the MTP head (as `HIBANA_PROPOSER=mtp`), the drafter's weights (0.67 GiB), a 2048-row window ring per sliding
  layer for each active request, and the full-attention layer's K and V per target page (2 KiB a token, beside the MTP
  head's 2 KiB): `hibana/cache/spec_budget.py` counts them.

## Current limits

Greedy-only: a sampled request decodes without drafts. A request that resumes from a cached prefix is not drafted (the
drafter's features were not stored with the prefix): it decodes plainly, exactly as without speculation. HIBANA_SPEC may be
1..7; depth 1 is the MTP head alone. The accepted rows' context K/V are written eagerly after each verification (no device
feedback yet), and the sliding window needs at least seven rows (the block's own rows share FlashInfer's window).

Memory: the full-context layer keeps K/V rows per target page, so the drafter's persistent footprint scales with the KV page
pool (on a Spark with 262144-token context and 8 slots: 9.5-10 GiB for `mtp` head plus drafter, against 5.7 GiB for the MTP head
alone and 2.3 GiB for DFlash2). There is no FP8 draft path: `HIBANA_DRAFT_PRECISION` is `bf16` (DFlash2's default is `fp8`).

With CUDA graphs (`capture_graphs`, as for every proposer) a round is the MTP step's graph, one block graph per batch bucket
(embedding, conditioner, five layers, selector; FlashInfer paged prefill over the caches) and the greedy walk; without them
the reference attention runs over gathered rows, many times slower and meant for tests.

## Correctness

Drafts never decide an output: the target verifies each one. Hibana does not promise bit-identical greedy output across
speculation settings (batch shape and verification width change the target's arithmetic: see
[numerical limits](operations.md#numerical-limits)), so DMTP is checked in layers (`tests/unit/test_dmtp_*.py`):

- the drafter's forward against an independent transcription of the publisher's reference, on tiny random weights and on
  the published checkpoint's shapes (`test_dmtp_draft.py`);
- Hibana's own Scheduler, Executor, SpecDecoder and StateManager around an exact stub target: whatever a drafter proposes,
  the greedy output is the exact continuation, every accepted count from 1 to 8 occurs, and the drafter's stored context
  K/V equal the reference computed from the target's rows (`test_dmtp_proposer.py`).

## Credits

The architecture is DMTP's (arXiv 2611.37561); the equations follow the publisher's checkpoint and the Apache-2.0
`sglang-dmtp` fork (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
