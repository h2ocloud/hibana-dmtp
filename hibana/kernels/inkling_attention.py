# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's decode and verification attention on tensor cores, split over the keys, with the relative bias
computed in the kernel from the rows' states and the projection (never materialized); without the bias, the DSpark
drafter's block attention.

grid (sequences, KV heads, splits): a program holds all of a sequence's rows (the pending token and its drafts, each
with the KV head's three query heads: up to 64 packed rows) and scores one share of the sequence's keys through two
tensor-core products with an online softmax, so the keys are read once however many drafts are verified. A key
block that carries the bias (within E = 1,024 of a row) scores it per token: one K = 16 product of the token's three
rows' states with the projection rows of its distances to the block's keys (a reversed contiguous range of the 32 KB
table), rounded to BF16 (as prefill rounds it). A full layer's verification runs its far keys (E or more behind
the first row: no bias, no mask) as a separate launch compiled without the bias code, so the long stream keeps the
lean kernel's registers and pipeline stages. A second kernel joins the splits with each row's sink and the output
gate; a call of one launch and one split (16 sequences and more of a sliding layer or of one-row decode) writes its
output from the scoring kernel. Its timings are in docs/inkling.md.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hibana.kernels.inkling_prefill import _fp8_rows, _sigmoid

MAX_STEPS = 21  # rows a sequence a program holds: 64 packed rows of three query heads
WINDOW_BLOCK_N = 32  # keys a block of a sliding layer's launch (and of one-row decode's): its keys start on one
LOG2E = tl.constexpr(1.4426950408889634)  # scores in log2 units: exp2 instead of exp


@triton.jit
def _block(q, m_i, l_i, acc, K, V, Proj, states, RowLen, seq, steps, Index, n, hi, kv_head, pos, qk_scale, H: tl.constexpr,
           G: tl.constexpr, D: tl.constexpr, E: tl.constexpr, WINDOW: tl.constexpr, FP8: tl.constexpr, BLOCK_N: tl.constexpr,
           NEAR: tl.constexpr, STEPS: tl.constexpr, BIAS: tl.constexpr):
    """Key block n (keys below `hi`) through the online softmax, scores in log2 units. Far (NEAR False): every key
    visible to every row and at least E behind it, so no mask and no bias. BIAS False (the drafter): masked, no bias."""
    offs = tl.arange(0, D)
    keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
    key_valid = keys < hi
    at = tl.load(Index + keys, mask=key_valid, other=0).to(tl.int64) * (H // G) * D + kv_head * D  # the key's row of the pool
    if FP8:
        k = _fp8_rows(K, at, key_valid, D).to(q.dtype).T
    else:
        k = tl.load(K + at[None, :] + offs[:, None], mask=key_valid[None, :], other=0.0)
    s = tl.dot(q, k) * qk_scale
    if NEAR:
        behind = pos[:, None] - keys[None, :]
        visible = (behind >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= behind < WINDOW
        if BIAS:
            # token t's three rows see key j at distance pos_t - j: one K = 16 product a token, its states masked to its
            # rows; the distance from each token's own position, not the first row's plus t
            bias = tl.zeros(s.shape, tl.float32)
            r = tl.arange(0, s.shape[0])
            for t in tl.static_range(STEPS):
                dist = tl.load(RowLen + seq * steps + t) - 1 - keys
                p = tl.load(Proj + dist[:, None] * 16 + tl.arange(0, 16)[None, :], mask=((dist >= 0) & (dist < E))[:, None], other=0.0)
                a = tl.where((r // G == t)[:, None], states, 0.0).to(tl.bfloat16)
                bias = tl.dot(a, tl.trans(p), bias)
            s += tl.where(visible & (behind < E), bias.to(tl.bfloat16).to(tl.float32), 0.0) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = m_new
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(s - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    if FP8:
        v = _fp8_rows(V, at, key_valid, D)
    else:
        v = tl.load(V + at[:, None] + offs[None, :], mask=key_valid[:, None], other=0.0).to(tl.float16)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)  # weights and values as FP16, as prefill's
    return m_new, l_i, acc


@triton.jit
def _attention_split(Q, K, V, States, Proj, Indptr, Indices, RowLen, Part, Stat, Sink, Gate, Out, gate_stride, gate_at, scale, steps,
                     split_off, total_splits, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
                     WINDOW: tl.constexpr, FP8: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FINAL: tl.constexpr,
                     GATED: tl.constexpr, STEPS: tl.constexpr, PART: tl.constexpr, FAR_N: tl.constexpr, BIAS: tl.constexpr):
    """PART 0: all of the rows' keys; 1: a full layer's far keys (compiled without the bias); 2: its near keys. The
    far/near boundary is a multiple of FAR_N, the larger of the two launches' blocks. FINAL (one split in all): the
    program joins the sink, gates and writes BF16 rows itself; otherwise its split's weighted values go to `Part` and
    their maximum and weight sum to `Stat`, at split `split_off + split` of the call's `total_splits`."""
    seq = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    splits = tl.num_programs(2)
    r = tl.arange(0, BLOCK_M)
    tok = seq * steps + r // G  # the row (pending token or draft) of this packed row
    valid = r < steps * G
    head = kv_head * G + r % G
    row = tok.to(tl.int64) * H + head
    pos = tl.load(RowLen + tok, mask=valid, other=0) - 1  # a row sees keys 0 .. pos (its own last); an idle row none
    base = tl.load(Indptr + seq)
    n_last = tl.load(RowLen + seq * steps + steps - 1)  # the last row sees every key
    n_first = tl.load(RowLen + seq * steps)
    lo_key = 0
    if WINDOW > 0:
        lo_key = tl.maximum(n_first - WINDOW, 0)
    lo_key = lo_key // BLOCK_N * BLOCK_N  # splits start on block boundaries: no block is scored twice
    hi_key = n_last
    if PART != 0:
        far_key = tl.maximum(n_first - E, 0) // FAR_N * FAR_N
        if PART == 1:
            hi_key = far_key
        else:
            lo_key = far_key
    per = tl.cdiv(tl.cdiv(hi_key - lo_key, splits), BLOCK_N) * BLOCK_N
    start = lo_key + split * per
    stop = tl.minimum(start + per, hi_key)
    b0 = start // BLOCK_N
    b1 = tl.cdiv(stop, BLOCK_N)
    far = tl.maximum(tl.minimum(tl.maximum((n_first - E) // BLOCK_N, b0), stop // BLOCK_N), b0)  # blocks before: no bias, no mask
    if WINDOW > 0 or PART == 2:
        far = b0
    offs = tl.arange(0, D)
    q = tl.load(Q + row[:, None] * D + offs[None, :], mask=valid[:, None], other=0.0)
    if FP8:  # E4M3 keys convert to FP16 in one instruction a pair (as prefill's attention)
        q = q.to(tl.float16)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    idx = Indices + base
    states = tl.zeros([BLOCK_M, 16], tl.bfloat16)
    if BIAS and PART != 1:  # the rows' relative states [R, heads, 16] (BF16-valued FP32)
        states = tl.load(States + row[:, None] * 16 + tl.arange(0, 16)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
    if PART != 2:
        for n in range(b0, far):
            m_i, l_i, acc = _block(q, m_i, l_i, acc, K, V, Proj, states, RowLen, seq, steps, idx, n, stop, kv_head, pos,
                                   scale * LOG2E, H, G, D, E, WINDOW, FP8, BLOCK_N, False, STEPS, BIAS)
    if PART != 1:
        for n in range(far, b1):
            m_i, l_i, acc = _block(q, m_i, l_i, acc, K, V, Proj, states, RowLen, seq, steps, idx, n, stop, kv_head, pos,
                                   scale * LOG2E, H, G, D, E, WINDOW, FP8, BLOCK_N, True, STEPS, BIAS)
    if FINAL:
        total = l_i + tl.exp2(tl.load(Sink + row, mask=valid, other=0.0) * LOG2E - m_i)
        out = acc / total[:, None]
        if GATED:
            gv = tl.load(Gate + tok.to(tl.int64)[:, None] * gate_stride + gate_at + head[:, None] * D + offs[None, :],
                         mask=valid[:, None], other=0.0).to(tl.float32)
            out = out * _sigmoid(gv)
        tl.store(Out + row[:, None] * D + offs[None, :], out.to(tl.bfloat16), mask=valid[:, None])
    else:
        at = row * total_splits + split_off + split
        tl.store(Part + at[:, None] * D + offs[None, :], acc, mask=valid[:, None])
        tl.store(Stat + at * 2, m_i, mask=valid)
        tl.store(Stat + at * 2 + 1, l_i, mask=valid)


@triton.jit
def _attention_merge(Part, Stat, Sink, Gate, Out, gate_stride, gate_at, SPLITS: tl.constexpr, SPLITS_P2: tl.constexpr,
                     D: tl.constexpr, H: tl.constexpr, GATED: tl.constexpr):
    """grid (rows * heads): join a (row, head)'s splits and its sink logit (whose share is dropped), then the gate."""
    rh = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, SPLITS_P2)
    live = s < SPLITS
    offs = tl.arange(0, D)
    m = tl.load(Stat + (rh * SPLITS + s) * 2, mask=live, other=float("-inf"))
    l = tl.load(Stat + (rh * SPLITS + s) * 2 + 1, mask=live, other=0.0)
    top = tl.max(m, 0)
    w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - top))
    acc = tl.sum(tl.load(Part + (rh * SPLITS + s)[:, None] * D + offs[None, :], mask=live[:, None], other=0.0) * w[:, None], 0)
    total = tl.sum(l * w, 0) + tl.exp2(tl.load(Sink + rh) * LOG2E - top)
    out = acc / total
    if GATED:
        row = rh // H
        head = rh % H
        out = out * _sigmoid(tl.load(Gate + row * gate_stride + gate_at + head * D + offs).to(tl.float32))
    tl.store(Out + rh * D + offs, out.to(tl.bfloat16))


def _launches(seqs: int, steps: int, kv_heads: int, window: int | None) -> list[tuple[int, int, int, int, int]]:
    """(part, splits, block_n, stages, warps) per launch, tuned with cold caches on a GB10 (in a served round several
    GB of expert weights pass between attention visits): the splits fill about 128 programs, one from 16 sequences;
    one-row decode streams 32-key blocks; blocks that carry the bias are 32 keys in three stages (two from 11 rows a
    sequence); a full layer's far keys stream 128-key blocks in their own launch."""
    splits = 1
    while seqs * kv_heads * splits < 128 and splits < 64:
        splits *= 2
    wide = steps * 3 > 32  # 64 packed rows: at 21 rows three stages of bias blocks pass the 99 KB of shared memory (101,504 B)
    if steps == 1:
        return [(0, splits, WINDOW_BLOCK_N, 2, 4)]
    if window:
        return [(0, splits, WINDOW_BLOCK_N, 2 if wide else 3, 4)]
    return [(1, splits, 128, 3, 8 if wide else 4), (2, splits, 32, 2 if wide else 3, 4)]


def attention(q: torch.Tensor, states: torch.Tensor | None, proj: torch.Tensor | None, sink: torch.Tensor, caches: tuple[torch.Tensor, torch.Tensor],
              indptr: torch.Tensor, indices: torch.Tensor, row_len: torch.Tensor, window: int | None, scale: float,
              gate: torch.Tensor | None = None, gate_offset: int = 0, steps: int = 1) -> torch.Tensor:
    """q [R, heads, 128] BF16; states [R, heads, 16] FP32 (BF16-valued, prep's `rel`) and proj [extent, 16] BF16 give
    the bias (both None: none, the DSpark drafter's attention); sink [R, heads] FP32; caches the [pages, 1, kv_heads,
    128] E4M3 or BF16 pool; indptr, indices int32, each sequence's pages by position; row r sees the first row_len[r]
    (int32) keys of its sequence (its own last), the last `window` in a sliding layer; with `gate` (BF16 rows), the
    output times sigmoid(gate[:, gate_offset + head * 128 + d]). Rows come `steps` (<= MAX_STEPS) to a sequence, the
    first seeing the fewest keys and the last the most (verification: consecutive positions; the drafter: all equal).
    -> [R, heads, 128] BF16."""
    rows, heads, dim = q.shape
    k_pool, v_pool = caches
    kv_heads = k_pool.shape[-2]
    group = heads // kv_heads
    if steps > MAX_STEPS or rows % steps:
        raise ValueError(f"rows must come steps <= {MAX_STEPS} to a sequence")
    seqs, packed = rows // steps, steps * group
    block_m = 16 if packed <= 16 else 32 if packed <= 32 else 64
    launches = _launches(seqs, steps, kv_heads, window)
    total = sum(splits for _, splits, _, _, _ in launches)
    far_n = max(block_n for _, _, block_n, _, _ in launches)
    final, gated, biased = total == 1, gate is not None, states is not None
    out = torch.empty_like(q)
    part = torch.empty((0 if final else rows * heads * total, dim), dtype=torch.float32, device=q.device)
    stat = torch.empty((0 if final else rows * heads * total, 2), dtype=torch.float32, device=q.device)
    gate_rows, gate_stride = (gate, gate.stride(0)) if gated else (q, 0)  # ungated, unbiased: pointers the kernels do not read
    states, proj = (states, proj) if biased else (q, q)
    split_off = 0
    for which, splits, block_n, stages, warps in launches:
        _attention_split[(seqs, kv_heads, splits)](
            q, k_pool, v_pool, states, proj, indptr, indices, row_len, part, stat, sink, gate_rows, out, gate_stride, gate_offset,
            scale, steps, split_off, total, H=heads, G=group, D=dim, E=proj.shape[0] if biased else 0, WINDOW=window or 0,
            FP8=k_pool.dtype == torch.float8_e4m3fn, BLOCK_M=block_m, BLOCK_N=block_n, FINAL=final, GATED=gated, STEPS=steps,
            PART=which, FAR_N=far_n, BIAS=biased, num_warps=warps, num_stages=stages)
        split_off += splits
    if not final:
        _attention_merge[(rows * heads,)](part, stat, sink, gate_rows, out, gate_stride, gate_offset, SPLITS=total,
                                          SPLITS_P2=triton.next_power_of_2(total), D=dim, H=heads, GATED=gated, num_warps=4)
    return out


@triton.jit
def _window_indices(Indptr, Indices, RowLen, Map, Out, OutPages, OutWindow, steps, window, BLOCK: tl.constexpr,
                    KEY_BLOCK: tl.constexpr, STEPS_P2: tl.constexpr):
    """grid (sequences, blocks): a sequence's window pages at the positions a sliding layer's attention reads (from the
    block that holds its first row's first key, as `_attention_split` starts, through its last row); block 0 also maps
    the sequence's rows' own pages."""
    seq = tl.program_id(0)
    blk = tl.program_id(1)
    base = tl.load(Indptr + seq)
    lo = tl.maximum(tl.load(RowLen + seq * steps) - window, 0) // KEY_BLOCK * KEY_BLOCK
    hi = tl.load(RowLen + seq * steps + steps - 1)
    at = lo + blk * BLOCK + tl.arange(0, BLOCK)
    live = at < hi
    page = tl.load(Indices + base + at, mask=live, other=0)
    tl.store(Out + base + at, tl.load(Map + page, mask=live, other=0), mask=live)
    if blk == 0:
        r = tl.arange(0, STEPS_P2)
        own = r < steps
        row = seq * steps + r
        tl.store(OutWindow + row, tl.load(Map + tl.load(OutPages + row, mask=own, other=0), mask=own, other=0), mask=own)


def window_indices(indptr: torch.Tensor, indices: torch.Tensor, row_len: torch.Tensor, steps: int, window_map: torch.Tensor,
                   window: int, out_pages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`attention`'s page lists for a sliding layer whose K/V live in a sliding pool (`cache/sliding_pool.py`), in one
    launch: each sequence's pages by position (`indptr`, `indices`, the KV pool's) mapped through `window_map` at the
    positions a sliding layer reads (the positions before them are left unwritten: never read), and the rows' own
    pages `out_pages` (`steps` a sequence) mapped likewise -> (int32 like `indices`, int32 like `out_pages`)."""
    out = torch.empty_like(indices)
    out_window = torch.empty(out_pages.shape, dtype=torch.int32, device=out_pages.device)
    seqs = row_len.shape[0] // steps
    block = 256
    _window_indices[(seqs, triton.cdiv(window + WINDOW_BLOCK_N + MAX_STEPS, block))](
        indptr, indices, row_len, window_map, out, out_pages.contiguous(), out_window, steps, window, BLOCK=block,
        KEY_BLOCK=WINDOW_BLOCK_N, STEPS_P2=triton.next_power_of_2(MAX_STEPS))
    return out, out_window
