"""Far pages for the DFlash2 draft, for every request of a round at once (proposers/parallel.py).

`page_mass`: where the target looks. mass[request, page] = sum over heads and a request's kept queries of
softmax_j(q . k_j / sqrt(d)) over the page's keys, each query's softmax taken over the cached keys at or before its own
position. Queries and keys are the target's own at one attention layer: the queries as that layer attended with them,
the keys read from its KV pool in the pool's format (BF16, FP8 or NVFP4). The kernel keeps each row's max and exp-sum
per 64-key block in one read of the keys; their log-sum-exp is the row's normalizer, and a page's mass for a row is
exp(m - lse) * l. No [heads, rows, keys] score matrix is stored. The block a request's recent tokens start in counts
only the keys before them (`cut`).
"""
import torch
import triton
import triton.language as tl

BLOCK = 64  # = proposers.parallel.PAGE
FORMATS = {'bf16': 0, 'fp8': 1, 'nvfp4': 2}


@triton.jit
def _e4m3(b):
    """E4M3 bytes (as int32) -> FP32: (8 + m) 2^(e - 10), subnormals m 2^-9."""
    e = (b >> 3) & 15
    m = b & 7
    magnitude = tl.where(e == 0, m << 1, (8 + m) << e).to(tl.float32) * 0.0009765625
    return tl.where((b & 128) != 0, -magnitude, magnitude)


@triton.jit
def _stats(Q, K, SF, Pages, M, L, Mc, Lc, Slot, Qpos, Off, N, Cut, stride_qs, stride_qr, stride_qh, stride_kp, stride_kh,
           stride_sp, scale, NB, GROUP: tl.constexpr, ROWS: tl.constexpr, RG: tl.constexpr, D: tl.constexpr,
           BLOCK: tl.constexpr, CHUNK: tl.constexpr, FMT: tl.constexpr, STAGES: tl.constexpr):
    """Request g's query rows' max m and exp-sum l over each 64-key block of its context, KV head h, blocks c*CHUNK..;
    for the block holding position `cut`, also over its keys before `cut` (Mc, Lc)."""
    h, c, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n = tl.load(N + g)
    if c * CHUNK * BLOCK >= n:
        return
    slot, off, cut = tl.load(Slot + g), tl.load(Off + g), tl.load(Cut + g)
    ri = tl.arange(0, RG)  # a query and one of its heads of the group; RG pads ROWS x GROUP to a power of two
    r, qh = ri // GROUP, h * GROUP + ri % GROUP
    q = tl.load(Q + slot * stride_qs + r[:, None] * stride_qr + qh[:, None] * stride_qh + tl.arange(0, D)[None, :],
                mask=(r < ROWS)[:, None], other=0.).to(tl.bfloat16)
    qpos = tl.load(Qpos + g * ROWS + r, mask=r < ROWS, other=-1)  # -1: no query in this row (no key is at or before it)
    d = tl.arange(0, D)
    edge = (g * tl.num_programs(0) + h) * RG
    out = edge * NB
    for i in tl.range(CHUNK, num_stages=STAGES):
        b = c * CHUNK + i
        pos = b * BLOCK + tl.arange(0, BLOCK)
        valid = pos < n
        page = tl.load(Pages + off + pos, mask=valid, other=0).to(tl.int64)
        at = page[:, None] * stride_kp + h * stride_kh
        if FMT == 0:
            k = tl.load(K + at + d[None, :], mask=valid[:, None], other=0.).to(tl.bfloat16)
        elif FMT == 1:
            k = _e4m3(tl.load(K + at + d[None, :], mask=valid[:, None], other=0).to(tl.int32)).to(tl.bfloat16)
        else:  # two E2M1 codes a byte (the even element low), one E4M3 scale per 16 values
            code = (tl.load(K + at + (d // 2)[None, :], mask=valid[:, None], other=0).to(tl.int32) >> ((d % 2) * 4)[None, :]) & 15
            e, m = (code & 7) >> 1, code & 1
            magnitude = tl.where(e == 0, m, (2 + m) << tl.maximum(e - 1, 0)).to(tl.float32) * 0.5
            sf = _e4m3(tl.load(SF + page[:, None] * stride_sp + h * (D // 16) + (d // 16)[None, :], mask=valid[:, None], other=0).to(tl.int32))
            k = (tl.where((code & 8) != 0, -magnitude, magnitude) * sf).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        seen = valid[None, :] & (pos[None, :] <= qpos[:, None])
        keep = b * BLOCK < n
        # a row that sees no key of the block: m = -inf, l = 0
        m = tl.max(tl.where(seen, s, float('-inf')), 1)
        l = tl.sum(tl.where(seen, tl.exp(s - tl.where(m == float('-inf'), 0., m)[:, None]), 0.), 1)
        tl.store(M + out + b * RG + ri, m, mask=keep)
        tl.store(L + out + b * RG + ri, l, mask=keep)
        far = seen & (pos[None, :] < cut)
        m = tl.max(tl.where(far, s, float('-inf')), 1)
        l = tl.sum(tl.where(far, tl.exp(s - tl.where(m == float('-inf'), 0., m)[:, None]), 0.), 1)
        tl.store(Mc + edge + ri, m, mask=keep & (b == cut // BLOCK))
        tl.store(Lc + edge + ri, l, mask=keep & (b == cut // BLOCK))


def page_mass(queries, meta, qpos, pages, keys, scales, fmt, blocks, *, chunk=16, stages=3):
    """queries [slots, Q, heads, d] bf16, each request's kept queries at its slot; qpos int64 [G, Q], their positions
    (-1: none). meta int64 [4, G] on the device, per request: slot, context tokens n, cut (its recent tokens start
    there), and where its n KV pages start in `pages` (int32). keys: the pool's [pool pages, 1, kv_heads, d] (bf16, E4M3
    bytes, or d / 2 bytes of NVFP4 codes with `scales` [pool pages, kv_heads, d / 16] E4M3 bytes). blocks (host int): at
    least ceil(n / 64) of every request. Returns FP32 [G, blocks]: the mass of each request's page p on its keys
    64 p .. min(64 p + 64, cut) - 1; entries at and past ceil(cut / 64) mean nothing."""
    slots, n, cut, off = meta
    g_n = meta.shape[1]
    _, rows, heads, d = queries.shape
    kv = keys.shape[2]
    group = heads // kv
    assert queries.is_contiguous() and keys.stride(-1) == 1 and qpos.shape == (g_n, rows)
    if scales is None:
        scales = keys
    R = max(16, triton.next_power_of_2(rows * group))
    M = torch.full((g_n, kv, blocks, R), float('-inf'), dtype=torch.float32, device=keys.device)
    L = torch.zeros_like(M)
    Mc, Lc = M.new_full((g_n, kv, R), float('-inf')), M.new_zeros((g_n, kv, R))
    _stats[(kv, triton.cdiv(blocks, chunk), g_n)](
        queries, keys, scales, pages, M, L, Mc, Lc, slots, qpos, off, n, cut, queries.stride(0), queries.stride(1),
        queries.stride(2), keys.stride(0), keys.stride(2), scales.stride(0), d ** -0.5, blocks, GROUP=group, ROWS=rows, RG=R, D=d,
        BLOCK=BLOCK, CHUNK=chunk, FMT=FORMATS[fmt], STAGES=stages,
        # 128 rows (Flash-Next: 8 queries x 12 heads a KV head) over NVFP4 keys need 8 warps: several times slower on 4
        num_warps=8 if R >= 128 else 4)
    lse = torch.logsumexp(M + L.log(), dim=2, keepdim=True)  # [G, kv, 1, R]; -inf for a ring row without a query
    row = torch.arange(R, device=keys.device) // group
    live = ((row < rows) & (qpos[:, row.clamp(max=rows - 1)] >= 0))[:, None, :]  # [G, 1, R]
    mass = torch.where(live[:, :, None], L * (M - lse).exp(), 0.).sum((1, 3))
    edge = torch.where(live, Lc * (Mc - lse[:, :, 0]).exp(), 0.).sum((1, 2))
    return mass.scatter_(1, (cut // BLOCK)[:, None], edge[:, None])
