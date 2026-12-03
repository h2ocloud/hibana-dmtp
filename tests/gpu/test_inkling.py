"""Inkling's decode and prefill kernels against the layer in PyTorch operators, on random weights under the
checkpoint's names, and the engine's decode against a prefill of the same tokens on the pinned checkpoint."""

import contextlib
import dataclasses
import gc

import pytest
import torch

from hibana.cache.kv_pool import KvPool
from hibana.kernels import inkling as kernels
from hibana.kernels import inkling_prefill as prefill
from hibana.model.inkling import attention, config as c
from hibana.model.inkling.attention import Layout, Sequence, rms
from hibana.model.inkling.model import Layer, attn_res, decode_visit, prefill_visit
from hibana.model.inkling.moe import Moe
from hibana.target import INKLING

DEVICE = torch.device("cuda")
H, KV = c.HIDDEN_SIZE, c.KV_SIZE


class Weights(dict):
    def get(self, name):
        return self[name]


def experts(gen, rows: int, columns: int, fp4: bool) -> dict:
    """A layer's packed expert matrix under the checkpoint's names' suffixes: NVFP4 or MXFP8 as the checkpoint stores them."""
    e = c.NUM_EXPERTS
    if fp4:
        scale = (torch.rand((e, rows, columns // 16), generator=gen) * 0.006 + 0.002).to(torch.float8_e4m3fn)
        return {"": torch.randint(0, 256, (e, rows, columns // 2), generator=gen, dtype=torch.uint8), "_scale": scale,
                "_amax": torch.rand(e, generator=gen) + 0.5, "_outer_scale_denominator": torch.full((e,), 2.0)}
    return {"": (torch.randn((e, rows, columns), generator=gen) * 4).to(torch.float8_e4m3fn),
            "_scale": torch.randint(118, 121, (e, rows, columns // 32), generator=gen, dtype=torch.uint8)}


def layer_weights(index: int, fp4: bool = True) -> Weights:
    gen = torch.Generator().manual_seed(index)
    bf16 = lambda *shape, scale=0.02: (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)  # noqa: E731
    gain = lambda *shape: (1 + 0.1 * torch.randn(shape, generator=gen)).to(torch.bfloat16)  # noqa: E731
    p = f"{c.PREFIX}.layers.{index}"
    heads, local = c.NUM_ATTENTION_HEADS, index in c.LOCAL_LAYERS
    # Biases two apart rank the experts by themselves: scores (in 0..1) a rounding apart must not pick different
    # experts in the two paths under comparison. The weights still come from each row's scores.
    bias = torch.randperm(c.NUM_EXPERTS, generator=gen).float() * 2
    w = Weights({f"{p}.mlp_norm.weight": gain(H), f"{p}.attn_sconv.weight": bf16(H, 1, 4, scale=0.3), f"{p}.mlp_sconv.weight": bf16(H, 1, 4, scale=0.3),
                 f"{p}.attn.wq_du.weight": bf16(heads * 128, H, scale=0.2), f"{p}.attn.wr_du.weight": bf16(heads * c.D_REL, H, scale=0.2),
                 f"{p}.attn.gate_attn.weight": bf16(heads * 128, H), f"{p}.attn.attn_sink_proj.weight": bf16(heads, H),
                 f"{p}.attn.wk_dv.weight": bf16(KV, H, scale=0.2), f"{p}.attn.wv_dv.weight": bf16(KV, H), f"{p}.attn.wo_ud.weight": bf16(H, heads * 128),
                 f"{p}.attn.q_l2_clip.scale": gain(heads, 128), f"{p}.attn.rel_l2_clip.scale": gain(heads, c.D_REL),
                 f"{p}.attn.rel_logits_proj.proj": bf16(c.D_REL, c.REL_EXTENT, scale=0.3),
                 f"{p}.mlp.gate.weight": bf16(c.NUM_EXPERTS, H), f"{p}.mlp.gate.bias": bias,
                 f"{c.PREFIX}.attn_res.attn_queries.{index - 1}": torch.randn((1 if local else 3, H), generator=gen),
                 f"{c.PREFIX}.attn_res.mlp_queries.{index}": torch.randn(H, generator=gen)})
    for name in ("attn_norm",) if local else ("q_input_norm", "k_input_norm", "v_input_norm"):
        w[f"{p}.{name}.weight"] = gain(H)
    for stream in "kv":
        if local:
            w[f"{p}.attn.{stream}_sconv.weight"] = bf16(KV, 1, 4, scale=0.3)
        else:
            w[f"{p}.attn.{stream}_sconv.static_w"] = bf16(4, KV, scale=0.3)
            w[f"{p}.attn.{stream}_sconv.weight_proj"] = bf16(c.NUM_KV_HEADS * 4, H)
    for name in ("attn", "k", "v", "mlp"):
        w[f"{p}.controllers.{name}.down_weight"] = bf16(c.GATE_RANK, 2 * H)
        w[f"{p}.controllers.{name}.forget_weight"] = bf16(H, c.GATE_RANK, scale=0.1)
        w[f"{p}.controllers.{name}.gain_weight"] = bf16(H, c.GATE_RANK, scale=0.1)
    for name, (rows, columns) in (("w13", (2 * c.MOE_INTERMEDIATE_SIZE, H)), ("w2", (H, c.MOE_INTERMEDIATE_SIZE))):
        w.update({f"{p}.mlp.experts.{name}_weight{suffix}": t for suffix, t in experts(gen, rows, columns, fp4).items()})
    return w


def checkpoint():
    """The pinned checkpoint's snapshot; the test skips without it, as the suite's other checkpoint modules do."""
    try:
        return INKLING.snapshot_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def load():
    """The pinned checkpoint's model, loaded once the memory an earlier module cached is free, as the suite's other
    checkpoint modules load theirs."""
    from hibana.target import load_model
    snap = checkpoint()
    gc.collect()
    torch.cuda.empty_cache()
    return load_model(INKLING, snap, log=None)


@contextlib.contextmanager
def window_pool(model, on: bool):
    """With `on` False, the model's target without window layers: its sliding visits' K/V in the full pool, as one pool
    for all 48 visits (the baseline the window pool must match)."""
    target = model.target
    if not on:
        model.target = dataclasses.replace(target, window_layer_ids=())
    try:
        yield
    finally:
        model.target = target


def cosine(a, b) -> float:
    return torch.nn.functional.cosine_similarity(a.double().flatten(1), b.double().flatten(1), dim=-1).min().item()


def paged_pool(counts: list[int], kv_dtype, gen) -> tuple:
    """A one-layer pool of random keys (scale 1.5) and values, and each sequence's `counts[i]` random pages ->
    (caches, pages, indptr)."""
    pool = KvPool(sum(counts) + 64, DEVICE, target=INKLING, layer_ids=[0], dtype=kv_dtype)
    caches = pool.cache(0)
    pages = [torch.randperm(pool.num_pages - 1, generator=gen)[:n].add(1).to(torch.int32).to(DEVICE) for n in counts]
    for cache, scale in zip(caches, (1.5, 1.0)):
        cache.copy_((torch.randn(cache.shape, generator=gen) * scale).to(kv_dtype))
    indptr = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32, device=DEVICE)
    return caches, pages, indptr


@pytest.mark.parametrize("index, fp4, message, kv_dtype, steps, trunk", [
    (7, True, False, torch.float8_e4m3fn, 1, "bf16"),   # sliding layer, first pass
    (7, True, True, torch.bfloat16, 1, "bf16"),         # sliding layer with messages
    (11, True, True, torch.float8_e4m3fn, 1, "bf16"),   # full attention with messages
    (12, False, False, torch.float8_e4m3fn, 1, "bf16"),  # a layer that opens a block, MXFP8 experts
    (7, True, True, torch.float8_e4m3fn, 4, "bf16"),    # verification: four rows a sequence, sliding layer
    (11, True, False, torch.bfloat16, 3, "bf16"),       # verification, full attention (per-token convolution taps)
    (11, True, True, torch.float8_e4m3fn, 8, "bf16"),   # DFlash2's depth 7: eight rows a sequence on FP8 full attention, 24 gated rows
    (7, True, False, torch.float8_e4m3fn, 2, "bf16"),   # two rows a sequence, sliding layer
    (7, True, True, torch.float8_e4m3fn, 4, "fp8"),     # FP8 trunk: prefill's projections quantize from the producers' maxima
    (11, True, True, torch.float8_e4m3fn, 3, "fp8"),    # the same on full attention (the Triton kernel's tile maxima)
])
def test_kernel_visit_matches_the_reference_layer(index, fp4, message, kv_dtype, steps, trunk):
    """One layer visit of three sequences with different histories through the decode kernels (`decode_visit`: mix,
    gate, prep, attention, conv, route, experts), through prefill's (`prefill_visit`: mix, gate, convolution and
    attention kernels) and through `Layer.forward` in PyTorch operators: the same hidden, K/V rows and windows.
    With `steps` rows a sequence the decode kernels verify: a row's convolution reads its sequence's earlier rows, the
    stored windows stay and the window after each row is recorded. A wrong tap order, window, bias index, gate or
    state slot would still produce plausible numbers."""
    gen = torch.Generator().manual_seed(100 + index)
    layer = Layer(layer_weights(index, fp4), index, DEVICE, trunk)
    # an FP8 trunk quantizes the projections' inputs, so a rounding apart upstream is an E4M3 code apart in K, V and the
    # windows (main's kernels on these cases: K/V 0.9987-0.9996, windows 0.9997)
    kv_bound, window_bound = (0.998, 0.9995) if trunk == "fp8" else (0.9995, 0.9999)
    visit, lens = 20, [steps, 700, 1500]  # keys each sequence's last row sees, its own included: past the 1,024-key window for the last
    seqs, rows, pages_total = len(lens), len(lens) * steps, 2400
    pool = KvPool(pages_total, DEVICE, target=INKLING, layer_ids=[visit], dtype=kv_dtype)
    for cache, scale in zip(pool.cache(visit), (1.5, 1.0)):
        cache.copy_((torch.randn(cache.shape, generator=gen) * scale).to(kv_dtype))
    pages = [torch.randperm(pages_total - 1, generator=gen)[:n].add(1).to(torch.int32).to(DEVICE) for n in lens]
    positions = torch.cat([torch.arange(n - steps, n) for n in lens]).to(DEVICE)
    slots = torch.tensor([3, 1, 2], dtype=torch.int32, device=DEVICE)
    state = (torch.randn((4, c.NUM_VISITS, c.CONV_KERNEL - 1, c.CONV_WIDTH), generator=gen) * 0.5).to(torch.bfloat16).to(DEVICE)
    hidden = torch.randn((rows, H), generator=gen).to(torch.bfloat16).to(DEVICE)
    count = 2
    states = torch.zeros((rows, 5, H), device=DEVICE)
    blocks16 = torch.randn((rows, count, H), generator=gen).to(torch.bfloat16).to(DEVICE)
    states[:, :count] = rms(blocks16)
    sources = queries = messages = None
    if message:
        previous = torch.randn((rows, H), generator=gen).to(DEVICE)
        sources = torch.stack([states[:, 1], rms(previous)], dim=1).contiguous()
        queries = torch.randn((4, H), generator=gen).to(DEVICE)
        messages = attn_res([states[:, 1]], previous, queries)

    ref_state = state.clone()
    blocks = [states[:, n] for n in range(count)]
    layout = Layout([Sequence(i * steps, steps, n - steps, pages[i], int(slots[i])) for i, n in enumerate(lens)], ref_state, [])
    attention.FUSED = False
    try:
        expected = layer.forward(hidden, blocks, messages, positions, layout, visit, pool)
    finally:
        attention.FUSED = True
    own = torch.cat([p[-steps:] for p in pages]).long()
    expected_kv = [cache[own].float() for cache in pool.cache(visit)]
    for cache in pool.cache(visit):  # the kernels must write the rows' own pages themselves
        cache[own] = 0

    filled, fill_state = prefill.States.empty(rows, 5, H, DEVICE), state.clone()  # prefill keeps the BF16 blocks and their scales
    for n in range(count):
        kernels.state(blocks16[:, n].contiguous(), *filled, n)
    got = prefill_visit(layer, hidden, filled, count, messages.permute(1, 0, 2).contiguous() if message else None, positions,
                        Layout(layout.seqs, fill_state, []), visit, pool)
    assert cosine(got, expected) > 0.999  # the experts quantize their inputs: a rounding apart upstream is a code apart there
    for cache, want in zip(pool.cache(visit), expected_kv):
        assert cosine(cache[own].float(), want) > kv_bound
        cache[own] = 0
    assert torch.equal(fill_state[0], state[0]) and cosine(fill_state[slots.long(), visit].float(), ref_state[slots.long(), visit].float()) > window_bound
    if layer.boundary:
        assert cosine(filled.values[:, count].float() * filled.scales[:, count, None], rms(hidden)) > 0.999999

    indptr = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=DEVICE)
    windows = None if steps == 1 else torch.zeros((seqs, steps + 1, *state.shape[1:]), dtype=state.dtype, device=DEVICE)
    before = state.clone()
    layout = Layout([], state, [], (indptr, torch.cat(pages)), own.to(torch.int32), slots, (positions + 1).to(torch.int32), steps,
                    windows)
    got = decode_visit(layer, hidden, states, count, (sources, queries) if message else None, positions, layout, visit, pool)

    assert cosine(got, expected) > 0.999  # the experts quantize their inputs: a rounding apart upstream is a code apart there
    for cache, want in zip(pool.cache(visit), expected_kv):
        assert cosine(cache[own].float(), want) > kv_bound  # FP8 rows may round a last bit apart
    used = slots.long()
    if steps == 1:  # decode advances the stored windows
        after = state[used, visit]
        assert torch.equal(state[0], before[0]) and torch.equal(state[used, visit + 1], before[used, visit + 1])
    else:  # verification leaves them and records the window after each row: the last is the reference's
        after = windows[:, steps - 1, visit]
        assert torch.equal(state, before)
        assert torch.equal(windows[:, 0, visit, :2], before[used, visit, 1:])  # after the first row: the stored window shifted by one
    assert cosine(after.float(), ref_state[used, visit].float()) > window_bound
    if layer.boundary:  # the block the layer opened: rms of its input
        assert cosine(states[:, count], rms(hidden)) > 0.999999


@pytest.mark.parametrize("steps, lens, local, kv_dtype", [
    (1, [1, 700, 1500, 0], True, torch.float8_e4m3fn),      # decode: a first token, inside the window, past it, an idle sequence
    (1, [3000, 1, 1030], False, torch.bfloat16),           # decode on a full layer: keys with and without the bias in one launch
    (4, [700, 2498, 0, 1500], True, torch.float8_e4m3fn),   # verification: four rows a sequence, splits joined by the merge kernel
    (8, [5000, -1, 2049], False, torch.float8_e4m3fn),      # eight rows on a full layer: a far and a near launch; a padded sequence
    (8, [1508] * 16, True, torch.bfloat16),                # 16 sequences: one split, the scoring kernel writes the output
    (4, [3000] * 16, False, torch.float8_e4m3fn),           # 16 sequences on a full layer: one far and one near split each
    (12, [5000, -1, 2049], False, torch.float8_e4m3fn),     # 12 rows (64-row tiles, wide launches): far and near; a padded sequence
    (16, [20000, 0, 9000, 1100], False, torch.float8_e4m3fn),  # DFlash2's deepest verification on a full layer; an idle sequence
    (16, [1520] * 16, True, torch.bfloat16),               # 16 rows of 16 sequences, sliding: one split
    (21, [4000, 1500], False, torch.float8_e4m3fn),         # the most rows a program holds (MAX_STEPS)
])
def test_decode_attention_matches_the_reference(steps, lens, local, kv_dtype):
    """`kernels.attention` (`inkling_attention`) against `relative_attention` in PyTorch operators, on random rows,
    pools and page lists with the output gate on. A sequence of length n has its `steps` rows at positions n - steps ..
    n - 1; 0 is an idle one (its rows see no key and give zeros) and -1 one a graph pads its bucket with (every row at
    position 0). The keys at each row's window and bias edge carry 16-fold values: a split, far/near or window boundary
    a key off, a bias row a distance off or a token's states on another token's rows would still give plausible rows."""
    gen = torch.Generator().manual_seed(steps + len(lens))
    heads, dim, window = c.NUM_ATTENTION_HEADS, c.HEAD_DIM, c.SLIDING_WINDOW if local else None
    seen = [torch.arange(n - steps + 1, n + 1) if n > 0 else torch.full((steps,), -n) for n in lens]  # keys each row sees, its own last
    row_len = torch.cat(seen).to(torch.int32).to(DEVICE)
    counts = [int(rows[-1]) for rows in seen]
    caches, pages, indptr = paged_pool(counts, kv_dtype, gen)
    for own, rows in zip(pages, seen):  # the first key outside each row's window (and bias) and the last inside
        edge = own[max(int(rows[0]) - 1 - c.REL_EXTENT, 0):max(int(rows[-1]) - c.REL_EXTENT + 1, 0)].long()
        caches[1][edge] = (caches[1][edge].float() * 16).to(kv_dtype)
    rows = len(lens) * steps
    q = (torch.randn((rows, heads, dim), generator=gen) * 0.5).to(torch.bfloat16).to(DEVICE)
    states = torch.randn((rows, heads, c.D_REL), generator=gen).to(torch.bfloat16).float().to(DEVICE)
    proj = (torch.randn((c.REL_EXTENT, c.D_REL), generator=gen) * 0.3).to(torch.bfloat16).to(DEVICE)
    sink = (torch.randn((rows, heads), generator=gen) + 6).to(DEVICE)  # a share of the softmax like a thousand keys'
    gate_at = heads * (dim + c.D_REL)  # as in the query projection's rows: q | relative states | output gate
    gate = torch.randn((rows, gate_at + heads * dim), generator=gen).to(torch.bfloat16).to(DEVICE)

    got = kernels.attention(q, states, proj, sink, caches, indptr, torch.cat(pages), row_len, window, dim ** -0.5, gate, gate_at, steps)
    bias = (states @ proj.float().T).to(torch.bfloat16)  # [rows, heads, extent], by backward distance
    expected = torch.zeros(q.shape, dtype=torch.float32, device=DEVICE)
    for i, (own, n) in enumerate(zip(pages, counts)):
        mine = slice(i * steps, (i + 1) * steps)
        if n:
            k, v = (cache[own.long(), 0].float() for cache in caches)
            expected[mine] = attention.relative_attention(q[mine], bias[mine], sink[mine], k, v, row_len[mine].long() - 1, 0, window)
    expected *= torch.sigmoid(gate[:, gate_at:].float()).view(rows, heads, dim)
    live = row_len > 0
    assert cosine(got[live], expected[live]) > 0.99999  # lowest row: 0.9999982
    assert not got[~live].any()


@pytest.mark.parametrize("tokens, history", [(64, 5), (300, 0), (1100, 2000)])
@pytest.mark.parametrize("raw", [False, True])
def test_prefill_sliding_attention_matches_the_reference(tokens, history, raw):
    """Prefill's sliding-window attention (the CUDA kernel, csrc/inkling.cu `prefill_swa`) on an E4M3 pool: from the
    queries `prefill.queries` wrote, or (`raw`) straight from the query projection, against `relative_attention` with
    the output gate; chunks of many 21-token tiles, after no history, a short one and one past the window. The keys at
    the last row's window edge (the first outside, the last inside) carry 16-fold values. The tile maxima the FP8 output
    projection quantizes from equal the largest |value| of each tile's 21 rows of its three query heads."""
    gen = torch.Generator().manual_seed(tokens + history + raw)
    heads, dim, window, tile = c.NUM_ATTENTION_HEADS, c.HEAD_DIM, c.SLIDING_WINDOW, 21
    q_size, r_size = heads * dim, heads * c.D_REL
    gate_at, sink_at = q_size + r_size, 2 * q_size + r_size
    caches, (pages,), _ = paged_pool([history + tokens], torch.float8_e4m3fn, gen)
    edge = pages[max(history + tokens - 1 - window, 0):max(history + tokens - window + 1, 0)].long()
    caches[1][edge] = (caches[1][edge].float() * 16).to(torch.float8_e4m3fn)
    pq = (torch.randn((tokens, sink_at + heads), generator=gen) * 0.5).to(torch.bfloat16).to(DEVICE)
    pq[:, sink_at:] += 6  # a sink's share of the softmax like a thousand keys'
    q_scale = (1 + 0.1 * torch.randn((heads, dim), generator=gen)).to(DEVICE)
    r_scale = (1 + 0.1 * torch.randn((heads, c.D_REL), generator=gen)).to(DEVICE)
    proj = (torch.randn((c.D_REL, c.REL_EXTENT), generator=gen) * 0.3).to(torch.bfloat16).to(DEVICE)
    first = max(0, history - window + 1)
    index = pages[first:history + tokens].contiguous()
    keys, values = (cache.view(-1, c.NUM_KV_HEADS, dim) for cache in caches)
    clips = (c.QK_CLIP, c.REL_CLIP, c.LOG_SCALING_FLOOR, c.LOG_SCALING_ALPHA)
    if raw:
        got, peaks = prefill.attention_raw(pq, q_scale, r_scale, c.QK_CLIP, c.REL_CLIP, proj.T.contiguous(), gate_at, sink_at, keys, values,
                                           index, history, first, window, dim ** -0.5, peaks=True)
    else:
        q, states = prefill.queries(pq, q_scale, r_scale, proj, None, *clips, table=False)
        got, peaks = prefill.attention(q, states, proj, pq, gate_at, sink_at, keys, values, index, history, first, window, dim ** -0.5,
                                       peaks=True)
    q, bias = prefill.queries(pq, q_scale, r_scale, proj, None, *clips, table=True)
    k, v = (cache[index.long(), 0].float() for cache in caches)
    expected = attention.relative_attention(q, bias, pq[:, sink_at:].float(), k, v, torch.arange(history, history + tokens, device=DEVICE),
                                            first, window)
    expected *= torch.sigmoid(pq[:, gate_at:sink_at].float()).view(tokens, heads, dim)
    assert cosine(got, expected) > 0.9999
    tiles = -(-tokens // tile)
    padded = torch.zeros((tiles * tile, heads, dim), dtype=got.dtype, device=DEVICE)
    padded[:tokens] = got
    want = padded.view(tiles, tile, c.NUM_KV_HEADS, heads // c.NUM_KV_HEADS, dim).float().abs().amax((1, 3, 4))
    assert torch.equal(peaks.view(tiles, c.NUM_KV_HEADS), want)


@pytest.mark.parametrize("bad", ["short index", "narrow pq", "no window", "misaligned gate input"])
def test_prefill_kernels_reject_inputs_they_would_misread(bad):
    """The sliding attention and gate kernels refuse what they would read out of bounds or misaligned, or silently
    attend the wrong keys with: an index short of the chunk, a query projection without its gates and sinks, a zero
    window, a gate input off its 16-byte alignment."""
    heads, dim, tokens = c.NUM_ATTENTION_HEADS, c.HEAD_DIM, 30
    q_size, r_size = heads * dim, heads * c.D_REL
    gate_at, sink_at = q_size + r_size, 2 * q_size + r_size
    if bad == "misaligned gate input":
        layer = Layer(layer_weights(11), 11, DEVICE, "bf16")
        x = torch.randn(3 * tokens * H + 1, device=DEVICE)[1:].view(3, tokens, H)
        with pytest.raises(RuntimeError, match="aligned"):
            layer.gate(x, torch.randn((3, tokens, H), device=DEVICE), 0, torch.ones((3, H), device=DEVICE))
        return
    caches, (pages,), _ = paged_pool([tokens], torch.float8_e4m3fn, torch.Generator().manual_seed(0))
    keys, values = (cache.view(-1, c.NUM_KV_HEADS, dim) for cache in caches)
    pq = torch.zeros((tokens, (sink_at if bad == "narrow pq" else sink_at + heads)), dtype=torch.bfloat16, device=DEVICE)
    index = pages[:tokens - 1] if bad == "short index" else pages
    window = 0 if bad == "no window" else c.SLIDING_WINDOW
    scales = torch.ones((heads, dim), device=DEVICE), torch.ones((heads, c.D_REL), device=DEVICE)
    proj_t = torch.zeros((c.REL_EXTENT, c.D_REL), dtype=torch.bfloat16, device=DEVICE)
    from hibana.kernels.inkling import _module
    with pytest.raises(RuntimeError):
        _module().prefill_swa(pq.new_empty(0), pq.new_empty(0), proj_t, pq, gate_at, sink_at, keys, values, index, 0, 0, window, dim ** -0.5,
                              False, *scales, c.QK_CLIP, c.REL_CLIP)


@pytest.mark.parametrize("rows", [9, 37, 300])
@pytest.mark.parametrize("shared", [True, False])
def test_prefill_gate_matches_the_reference(rows, shared):
    """Prefill's message gates (the CUDA kernel, csrc/inkling.cu `prefill_gate`: 16-row tiles over 4-block clusters,
    a last tile part-filled) against `MessageGate` and the RMS norm in PyTorch operators, three gates on one shared
    input or each on its own; each output row's largest |value| in `peaks`."""
    gen = torch.Generator().manual_seed(rows + shared)
    layer = Layer(layer_weights(11), 11, DEVICE, "bf16")
    gates = 3
    x = torch.randn((1 if shared else gates, rows, H), generator=gen).to(DEVICE)
    message = torch.randn((gates, rows, H), generator=gen).to(DEVICE)
    weight = (1 + 0.1 * torch.randn((gates, H), generator=gen)).to(DEVICE)
    peaks = torch.empty((gates, rows), dtype=torch.float32, device=DEVICE)
    got = layer.gate(x, message, 0, weight, peaks)
    for g in range(gates):
        expected = rms(layer.gates[g](x[0 if shared else g], message[g]), weight[g])
        assert cosine(got[g], expected) > 0.99999
    assert torch.equal(peaks, got.float().abs().amax(-1))


@pytest.mark.parametrize("knob, fp4", [("ACT_PAIRS", True), ("LONG_PAIRS", True), ("LONG_PAIRS", False)])
def test_long_chunk_experts_keep_their_bits(monkeypatch, knob, fp4):
    """Prefill's experts on a long chunk (4,096 rows: past both thresholds) with the NVFP4 up projection's fused
    activation (ACT_PAIRS) or the long-chunk launch steps (LONG_PAIRS), against the same call with the threshold out
    of reach: the separate activation kernel, the short-chunk steps. The same bits either way."""
    moe = Moe(layer_weights(3, fp4), f"{c.PREFIX}.layers.3.mlp", DEVICE)
    x = torch.randn((4096, H), generator=torch.Generator().manual_seed(4)).to(torch.bfloat16).to(DEVICE)
    got = moe(x)
    monkeypatch.setattr(prefill, knob, 1 << 40)
    assert torch.equal(got, moe(x)) and got.float().abs().mean() > 0.01


@pytest.mark.parametrize("lens, local", [([1500, 40, 3000], True), ([5000, 9, 1100], False)])
def test_drafter_attention_matches_the_reference(lens, local):
    """The DSpark drafter's block attention: no bias, no sink, no gate, every row of a block seeing its context and
    the whole block (the sliding layers' window widened by the block), on a BF16 pool; against `relative_attention`
    with a zero bias. Keys at the window's edge carry 16-fold values."""
    gen = torch.Generator().manual_seed(len(lens) + local)
    steps, heads, dim = 8, c.NUM_ATTENTION_HEADS, c.HEAD_DIM
    window = c.SLIDING_WINDOW + steps if local else None
    caches, pages, indptr = paged_pool(lens, torch.bfloat16, gen)
    if local:
        for own, n in zip(pages, lens):  # the first key outside the window and the last inside
            edge = own[max(n - window - 1, 0):max(n - window + 1, 0)].long()
            caches[1][edge] = caches[1][edge] * 16
    rows = len(lens) * steps
    seen = torch.tensor(lens, dtype=torch.int32).repeat_interleave(steps).to(DEVICE)
    q = (torch.randn((rows, heads, dim), generator=gen) * 0.5).to(torch.bfloat16).to(DEVICE)
    no_sink = torch.full((rows, heads), -1e30, device=DEVICE)

    got = kernels.attention(q, None, None, no_sink, caches, indptr, torch.cat(pages), seen, window, dim ** -0.5, steps=steps)
    expected = torch.empty(q.shape, dtype=torch.float32, device=DEVICE)
    zero = torch.zeros((steps, heads, 1), device=DEVICE)
    for i, (own, n) in enumerate(zip(pages, lens)):
        mine = slice(i * steps, (i + 1) * steps)
        k, v = (cache[own.long(), 0].float() for cache in caches)
        expected[mine] = attention.relative_attention(q[mine], zero, no_sink[mine], k, v, seen[mine].long() - 1, 0, window)
    assert cosine(got, expected) > 0.99999


@pytest.mark.parametrize("rows", [5, 40])
@pytest.mark.parametrize("fp4", [True, False])
def test_decode_and_prefill_experts_agree(fp4, rows):
    """Decode's experts (the route kernel, a product a (row, expert) pair, or at 40 rows the pairs sorted by expert)
    against prefill's (the wide route kernel, the pairs sorted by expert) on the same packed NVFP4 / MXFP8 tensors."""
    w = layer_weights(3, fp4)
    moe = Moe(w, f"{c.PREFIX}.layers.3.mlp", DEVICE)
    x = torch.randn((rows, H), generator=torch.Generator().manual_seed(3)).to(torch.bfloat16).to(DEVICE)
    packed = moe(x)
    Moe.pair_calls = False
    try:
        dense = moe(x)
    finally:
        Moe.pair_calls = True
    assert cosine(packed, dense) > 0.9999 and dense.float().abs().mean() > 0.01


@pytest.mark.parametrize("fp4", [True, False])
def test_shared_experts_agree_on_both_paths(fp4):
    """Expert sharing at 24 rows (6 requests x 4), the rows alike and a budget under a row's 8 experts, so each row
    fills its unused slots with its top expert at weight 0: that expert holds 5 x 24 pairs. Decode's pair path, which
    leaves the filler pairs unwritten, against the sorted prefill path on the same budgeted routing."""
    w = layer_weights(3, fp4)
    moe = Moe(w, f"{c.PREFIX}.layers.3.mlp", DEVICE)
    moe.keep, moe.per_request, moe.budget = 2, 0, 4
    gen = torch.Generator().manual_seed(5)
    x = (torch.randn((1, H), generator=gen) + 0.05 * torch.randn((24, H), generator=gen)).to(torch.bfloat16).to(DEVICE)
    slots = torch.arange(1, 7, dtype=torch.int32, device=DEVICE)
    ids, weights = moe.share(x, slots, 4)
    assert int(torch.bincount(ids.flatten()).max()) > 24 and int((weights == 0).sum()) > 0
    packed = moe(x, slots, 4)
    Moe.pair_calls = False
    try:
        dense = moe(x, slots, 4)
    finally:
        Moe.pair_calls = True
    assert torch.isfinite(packed).all() and cosine(packed, dense) > 0.9999


def test_three_bit_experts_under_sharing():
    """HIBANA_W3_DECODE's experts under expert sharing in a padded decode call: 2 requests x 8 rows, the second a
    graph's padding (slot 0), and a budget under a row's 8 experts, so rows leave slots unfilled. Those must name no
    expert: as the row's top expert at weight 0 (route_budget's `repeat`) one expert held more pairs than the call's
    16 rows and the kernel's small-call path wrote past its tile (an illegal address in `fast`'s graph capture).
    Against `w3_moe.reference` over the filled slots."""
    from hibana.kernels import w3_moe
    w = layer_weights(3)
    p = f"{c.PREFIX}.layers.3.mlp.experts"
    raw = {name: [w[f"{p}.{name}_weight{s}"].to(DEVICE) for s in ("", "_scale", "_amax", "_outer_scale_denominator")]
           for name in ("w13", "w2")}
    scale2 = {name: (amax / den).float() for name, (_, _, amax, den) in raw.items()}
    three, _ = w3_moe.calibrate(raw["w13"][0], raw["w13"][1], scale2["w13"], raw["w2"][0], raw["w2"][1], scale2["w2"])
    moe = Moe(w, f"{c.PREFIX}.layers.3.mlp", DEVICE, three)
    moe.keep, moe.per_request, moe.budget = 2, 4, 6
    gen = torch.Generator().manual_seed(9)
    x = (torch.randn((1, H), generator=gen) + 0.3 * torch.randn((16, H), generator=gen)).to(torch.bfloat16).to(DEVICE)
    slots = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
    ids, weights = moe.share(x, slots, 8)
    filled = ids < c.NUM_EXPERTS
    assert not filled[8:].any() and not filled[:8].all()
    got = moe(x, slots, 8)
    torch.cuda.synchronize()
    expected = w3_moe.reference(three, x, torch.where(filled, ids, 0), weights * filled).float()
    assert float((got.float() - expected).norm() / expected.norm()) < 4e-3


@pytest.mark.parametrize("index, sets", [(7, 3), (7, 1), (11, 3), (11, 1)])
def test_nf12_projections_are_the_bf16_ones(index, sets):
    """HIBANA_INKLING_TRUNK=nf12: decode calls read the projections' lossless 12-bit copies (`kernels/nf12.py`) and
    give the BF16 matrices' outputs bit for bit, at every row count `gemv` takes: a visit's query, key and value in
    one launch (three inputs or one) and the output projection; the vocabulary head with a row of outliers, whose
    groups come from the side buffer. The same holds past `gemv`'s rows, where both run `qkv`."""
    from hibana.kernels import nf12
    from hibana.model.inkling.attention import Attention, project
    w = layer_weights(index)
    p = f"{c.PREFIX}.layers.{index}.attn"
    local = index in c.LOCAL_LAYERS
    plain, packed = Attention(w, p, local, DEVICE, "bf16"), Attention(w, p, local, DEVICE, "nf12")
    assert packed.qkv12.parts == tuple(lin.out_features for lin in (plain.query, plain.wk, plain.wv))
    assert packed.bytes < 0.76 * plain.bytes
    nq, nk = plain.query.out_features, plain.wk.out_features
    gen = torch.Generator().manual_seed(index + sets)
    head = (torch.randn((4096, H), generator=gen) * 0.02).to(torch.bfloat16)
    head[5] *= 2.0 ** 11  # outside the window: escaped groups
    head[-16:] = 0  # padding rows
    head = head.to(DEVICE)
    head12 = nf12.checked(head)
    for rows in range(1, kernels.GEMV_ROWS + 1):
        x = torch.randn((sets, rows, H), generator=gen).to(torch.bfloat16).to(DEVICE)
        one = x if sets == 3 else x[0]
        assert torch.equal(kernels.gemv(one, packed.qkv12).view(torch.int16), kernels.gemv(one, plain.qkv, nq, nq + nk).view(torch.int16))
        a = torch.randn((rows, plain.q_size), generator=gen).to(torch.bfloat16).to(DEVICE)
        assert torch.equal(project(packed.wo, a).view(torch.int16), project(plain.wo, a).view(torch.int16))
        assert torch.equal(kernels.gemv(x[0], head12).view(torch.int16), kernels.gemv(x[0], head).view(torch.int16))
    for rows in (kernels.GEMV_ROWS + 1, 16, kernels.QKV_ROWS, kernels.QKV_ROWS + 1):  # the last: cuBLAS on the BF16 matrix
        wide = torch.randn((rows, plain.q_size), generator=gen).to(torch.bfloat16).to(DEVICE)
        assert torch.equal(project(packed.wo, wide).view(torch.int16), project(plain.wo, wide).view(torch.int16))


@pytest.mark.parametrize("index, sets, rows", [(7, 3, 8), (11, 3, 4), (11, 1, 2), (7, 1, 40), (11, 3, 96)])  # 40, 96: FP8 k and v
def test_three_bit_attention_projections(index, sets, rows):
    """HIBANA_INKLING_TRUNK=w3's decode projections: the 3-bit q|k|v|gate copy split at its tiles, the FP8 side
    matrices (relative states and sinks; a full layer's taps), reassembled in `query`'s, `wk`'s and `wv`'s layouts.
    Against the dequantized copies in FP32 and the side matrices' own products: a wrong tile split or
    a misplaced segment (prep reads q, rel and sinks at fixed offsets, attention the gate) lands near cosine 0."""
    from hibana.kernels import w3
    from hibana.model.inkling.attention import W3_KV_ROWS, Attention, project
    w = layer_weights(index)
    p = f"{c.PREFIX}.layers.{index}.attn"
    get = lambda name: w[f"{p}.{name}"].to(DEVICE)  # noqa: E731
    qkvg = w3.pack(torch.cat([get(n) for n in ("wq_du.weight", "wk_dv.weight", "wv_dv.weight", "gate_attn.weight")]).float())
    o = w3.pack(get("wo_ud.weight").float())
    attn = Attention(w, p, index in c.LOCAL_LAYERS, DEVICE, "fp8", (qkvg, o))
    gen = torch.Generator().manual_seed(index + rows)
    x = torch.randn((sets, rows, H), generator=gen).to(torch.bfloat16).to(DEVICE)
    pq, pk, pv = attn._decode_w3(x)
    full = x.float() @ w3.dequantize(qkvg).T  # [sets, rows, 2q + 2kv]
    q, kv, r = attn.q_size, c.KV_SIZE, attn.r_size
    side = project(attn.side, x[0]).float()
    expect_q = torch.cat([full[0, :, :q], side[:, :r], full[0, :, q + 2 * kv:], side[:, r:]], -1)
    expect_k, expect_v = full[sets // 2, :, q:q + kv], full[-1, :, q + kv:q + 2 * kv]
    if rows > W3_KV_ROWS:  # the FP8 keys and values, taps included
        expect_k, expect_v = project(attn.wk, x[sets // 2]).float(), project(attn.wv, x[-1]).float()
    elif attn.taps is not None:
        expect_k = torch.cat([expect_k, project(attn.taps[0], x[sets // 2]).float()], -1)
        expect_v = torch.cat([expect_v, project(attn.taps[1], x[-1]).float()], -1)
    for got, expected in ((pq, expect_q), (pk, expect_k), (pv, expect_v)):
        assert got.shape == expected.shape
        assert cosine(got.float(), expected) > 0.999


def test_decode_continues_what_prefill_computes():
    """On the pinned checkpoint: tokens decoded through the engine (chunked prefill, conv windows and K/V carried in
    the pools, decode graphs) against one stand-alone prefill of prompt plus output. The pool keeps BF16 K/V as the
    stand-alone pass does. The two paths round differently and the experts' 4-bit inputs amplify that, most on the
    last rows (their minimum cosine moves from 0.973 to 0.997 with the prefill chunk alone), so the mean holds the
    paths to each other and the minimum only bounds the drift. It is blind to the hidden streams' convolution windows
    (a wrong state slot there scored 0.997): the visit test holds those exactly."""
    from hibana.benchmark_workloads import CODE_QUESTION, frozen_source
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams
    before = engine_config.current()
    engine_config.install(before.replace(kv_format="sim-bf16"))
    try:
        model = load()
        ex = Executor(model, num_pages=8192, num_slots=8, max_batch=2, log=None)
        ex.capture_graphs(log=None)
        ids = chat_ids(f"Here is inference-engine source:\n{frozen_source()[:6000]}\n{CODE_QUESTION}")  # past the 1,024-key window
        kept, sample = [], ex.sampler.sample
        ex.sampler.sample = lambda logits, *a, **k: (kept.append(logits[:1].double().cpu()), sample(logits, *a, **k))[1]
        req = ex.admit(ids, SamplingParams(max_new_tokens=12, temperature=0.0, ignore_eos=True))
        while req.prefill_pos < req.prefill_len:
            ex.prefill(req, max_tokens=512)
        while not req.finished:
            ex.decode_step([req])
        out = list(req.output_ids)
        ex.release(req)
        full = model.logits(model.prefill(torch.tensor(ids + out, device=DEVICE))["norm"]).double().cpu()
        decoded = torch.cat(kept)  # the prefill's last row, then a row per decode step
        rows = torch.nn.functional.cosine_similarity(decoded, full[len(ids) - 1:len(ids) - 1 + len(decoded)], dim=-1)
        assert rows.mean() > 0.99 and rows.min() > 0.95, rows
    finally:
        engine_config.install(before)


@pytest.mark.parametrize("proposer, depth", [("dspark", 3), ("dflash2", 7)])
def test_draft_rounds_emit_what_a_prefill_predicts(proposer, depth):
    """On the pinned checkpoint with its bundled DSpark drafter or the pinned DFlash2 draft: every token a speculative
    round emits (accepted drafts and the correction) is the argmax of a stand-alone prefill at its position, up to the
    model's rounding sensitivity, and the drafter earns its rounds. A verification that misread a draft row's
    convolution window or K/V, or committed the wrong window, or a draft fed the wrong taps, would emit other tokens."""
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams
    before = engine_config.current()
    engine_config.install(before.replace(spec="7", proposer=proposer, spec_depths=f"1:{depth},2:{depth}"))
    try:
        model = load()
        ex = Executor(model, num_pages=8192, num_slots=8, max_batch=2, log=None)
        ex.enable_spec(7, proposer=proposer, state_strategy="snapshots")
        ex.capture_graphs(log=None)
        prompts = [chat_ids("Write a short story about a lighthouse keeper who finds a message in a bottle."),
                   chat_ids("Write a Python function that merges overlapping intervals, then explain how it handles intervals that only touch.")]
        reqs = [ex.admit(ids, SamplingParams(max_new_tokens=48, temperature=0.0, ignore_eos=True)) for ids in prompts]
        for r in reqs:
            ex.prefill(r)
        while not all(r.finished for r in reqs):
            ex.decode_step([r for r in reqs if not r.finished])
        for ids, r in zip(prompts, reqs):
            out = list(r.output_ids)
            full = model.logits(model.prefill(torch.tensor(ids + out, device=DEVICE))["norm"]).argmax(-1).tolist()
            agree = sum(a == b for a, b in zip(out, full[len(ids) - 1:len(ids) - 1 + len(out)])) / len(out)
            assert agree > 0.8, agree
        for r in reqs:  # the drafter earns its rounds (DFlash2 at depth 7: 3.6 tokens a round on six greedy prompts)
            assert r.spec_emitted / r.spec_rounds > (2.5 if proposer == "dflash2" else 1.3), (r.spec_emitted, r.spec_rounds)
        for r in reqs:
            ex.release(r)
    finally:
        engine_config.install(before)


@pytest.mark.parametrize("on", [False, True], ids=["one-pool", "window-pool"])
@pytest.mark.parametrize("proposer", ["dspark", "dflash2"])
def test_ssd_resume_matches_a_resume_from_memory(tmp_path, proposer, on):
    """On the pinned checkpoint with a drafter: a prefix the SSD tier stored and restored gives back what memory held
    (each visit's K/V, its convolution windows, DSpark's context rows or DFlash2's feature window) and resumes at the
    same point to the same tokens, bit for bit, as a resume from the GPU prefix cache; DFlash2 resumes drafting
    from the window it kept with the prefix in both. With the window pool (`window_pool`) the sliding visits' K/V of
    the window before the resume point come back from the tail."""
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams
    before = engine_config.current()
    engine_config.install(before.replace(spec="7", proposer=proposer, spec_depths="1:3", ssd=True, ssd_dir=str(tmp_path), ssd_gib=2.0,
                                         ssd_block_tokens=64))
    try:
        model = load()
        with window_pool(model, on):
            ex = Executor(model, num_pages=8192, num_slots=8, max_batch=1, log=None)
        assert (ex.kv_pool.sliding is not None) == on
        ex.enable_spec(7, proposer=proposer, state_strategy="snapshots")
        ex.capture_graphs(log=None)
        ex.enable_ssd_tier()
        tier = ex.cache.ssd
        assert tier is not None
        tier.min_tokens = tier.min_hit = 1
        # a follow-up: the prefix up to the last message's start is what a later request resumes from (the server's
        # `message_boundary`), long enough for a few 64-token blocks and a tail
        from hibana.tokenizer import SnapshotTokenizer
        tok = SnapshotTokenizer(checkpoint())
        head = ("<|message_system|><|content_text|>Thinking effort level: 0\nYou answer questions about lighthouses. A "
                "lighthouse lens is a Fresnel lens: concentric rings of glass prisms that bend the light of one lamp into a "
                "narrow horizontal beam, so the light reaches the horizon instead of the sky or the sea at the foot of the "
                "tower. The largest lenses stand taller than a person and weigh several tonnes. They turn on a bed of "
                "mercury or on rollers, driven by a clockwork weight that a keeper wound every few hours; the turning "
                "lens sweeps the beam around, and each station's pattern of flashes tells ships which light they see. "
                "Keepers trimmed the wicks, polished the brass and glass, and logged the weather through the night."
                "<|end_message|>")
        boundary = len(tok.encode(head))
        ids = tok.encode(head + "<|message_user|><|content_text|>Why does the lens turn, and what kept it turning?<|end_message|>")
        assert 64 < boundary < len(ids)

        def run():
            req = ex.admit(ids, SamplingParams(max_new_tokens=24, temperature=0.0, ignore_eos=True, message_boundary=boundary))
            ex.prefill(req)
            while not req.finished:
                ex.decode_step([req])
            ex.release(req)
            return req.prefix_len, list(req.output_ids)

        def held(n):
            m = ex.cache.match(ids[:n], touch=False)
            assert m.length == n
            rows, kvp = m.pages[:n].long(), ex.kv_pool
            tensors = {f"pool.{k}": t[m.snapshot.slot].clone() for k, t in ex.state_pool.aux.items()}
            tensors.update({f"paux.{k}": t.index_select(0, rows).clone() for k, t in kvp.page_aux.items()})
            tensors.update({f"kv.{lid}.{s}": pool.index_select(0, rows).clone()
                            for lid in kvp.layer_ids for s, pool in (("k", kvp.k[lid]), ("v", kvp.v[lid]))})
            if kvp.sliding is not None:  # the window before the resume point
                window = kvp.sliding.map_pages(m.pages[-c.SLIDING_WINDOW:]).long()
                tensors.update({f"win.{lid}.{s}": pool.index_select(0, window).clone() for lid in sorted(kvp.sliding.layers)
                                for s, pool in zip("kv", kvp.sliding.cache(lid))})
            return tensors

        run()
        memory = run()
        assert 64 <= memory[0] <= boundary, memory[0]
        stored = held(memory[0])
        assert any(k.startswith("pool.") for k in stored)
        assert proposer != "dspark" or any(k.startswith("paux.dspark") for k in stored)
        draft = ex.spec.proposer
        if proposer == "dflash2":  # the second run resumed from memory with the window kept at the prefix
            assert (draft.cache_hits, draft.cache_fallbacks) == (1, 0)
        tier.drain(ex.cache)
        ex.cache.evict(need_pages=ex.kv_pool.num_pages)
        assert ex.cache.match(ids, touch=False).length == 0
        assert ex.cache.restore(ids) == memory[0]
        restored = held(memory[0])
        assert [k for k in stored if not torch.equal(stored[k], restored[k])] == []
        assert run() == memory
        if proposer == "dflash2":  # and from the SSD tier with the window it stored
            assert (draft.cache_hits, draft.cache_fallbacks) == (2, 0)
        ex.state.check()
        tier.drain(ex.cache)
        ex.flush_cache()
    finally:
        engine_config.install(before)


@pytest.mark.parametrize("proposer", [None, "dflash2"])
def test_window_pool_serves_what_the_shared_pool_does(proposer):
    """On the pinned checkpoint: with the sliding-window visits' K/V in a pool of their own (`window_pool`) the
    engine serves bit for bit what it serves with one pool: two requests past the 1,024-key window, prefilled in
    chunks and decoded together (with DFlash2: verified rounds), then a follow-up that resumes from the first one's
    reply end in the prefix cache. Same logits, tokens and resume points; the pool's references hold every step."""
    from hibana.benchmark_workloads import CODE_QUESTION, frozen_source
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams
    before = engine_config.current()
    model = load()
    source = frozen_source()
    prompts = [chat_ids(f"Here is inference-engine source:\n{source}\n{CODE_QUESTION}"),
               chat_ids("Summarize what this code does, then list its bugs:\n" + "\n".join(source.splitlines()[::-1]))]
    assert all(len(ids) > c.SLIDING_WINDOW + 700 for ids in prompts)
    spec = {} if proposer is None else dict(spec="7", proposer=proposer, spec_depths="1:7,2:7")

    def serve(on: bool):
        engine_config.install(before.replace(**spec))
        with window_pool(model, on):
            ex = Executor(model, num_pages=16384, num_slots=12, max_batch=2, log=None)
        try:
            assert (ex.kv_pool.sliding is not None) == on
            pools = [ex.kv_pool] + ([ex.kv_pool.sliding] if on else [])
            assert all(t.dtype == torch.float8_e4m3fn for pool in pools for t in (*pool.k.values(), *pool.v.values()))  # FP8 K/V
            if proposer is not None:
                ex.enable_spec(7, proposer=proposer, state_strategy="snapshots")
            ex.capture_graphs(log=None)
            logits, sample = [], ex.sampler.sample
            ex.sampler.sample = lambda rows, *a, **k: (logits.append(rows.float().cpu()), sample(rows, *a, **k))[1]
            params = SamplingParams(max_new_tokens=160, temperature=0.0, ignore_eos=True)
            reqs = [ex.admit(ids, params) for ids in prompts]
            while not all(r.prefill_done for r in reqs):
                ex.prefill_batch([(r, min(700, r.prefill_len - r.prefill_pos)) for r in reqs if not r.prefill_done])
                ex.state.check()
            while not all(r.finished for r in reqs):
                ex.decode_step([r for r in reqs if not r.finished])
                ex.state.check()
            outs = [list(r.output_ids) for r in reqs]
            rounds = sum(r.spec_rounds for r in reqs)
            for r in reqs:
                ex.release(r)
            follow = ex.admit(prompts[0] + outs[0] + chat_ids("Now make it twice as fast."), dataclasses.replace(params, max_new_tokens=48))
            resumed = follow.prefix_len
            ex.prefill(follow)
            while not follow.finished:
                ex.decode_step([follow])
                ex.state.check()
            outs.append(list(follow.output_ids))
            ex.release(follow)
            ex.state.check()
            return outs, resumed, logits, rounds
        finally:
            ex.flush_cache()
            del ex
            gc.collect()
            torch.cuda.empty_cache()
            engine_config.install(before)

    shared, pooled = serve(False), serve(True)
    assert shared[1] > len(prompts[0]) and pooled[1] == shared[1], "the follow-up resumes at the first reply's end"
    assert pooled[0] == shared[0]
    assert pooled[2] and len(pooled[2]) == len(shared[2]) and all(torch.equal(a, b) for a, b in zip(pooled[2], shared[2]))
    assert pooled[3] == shared[3] and (proposer is None) == (pooled[3] == 0)
    print(f"\n{proposer}: {sum(map(len, pooled[0]))} tokens, {len(pooled[2])} logit rows, {pooled[3]} rounds, resumed at {pooled[1]}")


def test_a_row_alone_matches_it_beside_another(monkeypatch):
    """On the pinned checkpoint: a one-token prefill against the same token as the first row of a two-token one, which
    sees only itself. A core pass's message sources must be copies: a single row's slice of the block states is a view
    of the slot the pass rewrites, so a one-row call (a one-token chunk, decode at one request) would read the new."""
    from hibana.model.inkling import model as inkling_model
    model = load()
    ids = torch.tensor(chat_ids("Why does a lighthouse lens turn?")[:2], device=DEVICE)  # the template's first two
    mixed = []  # prefill.mix's first inputs: the block states or their views, and the passes' message sources (one slot)
    mix = inkling_model.prefill.mix
    monkeypatch.setattr(inkling_model.prefill, "mix", lambda states, *a, **k: mixed.append(states) or mix(states, *a, **k))
    alone = model.logits(model.prefill(ids[:1])["norm"])
    mixed = [s.values if isinstance(s, inkling_model.prefill.States) else s for s in mixed]
    states = mixed[-1].untyped_storage().data_ptr()  # the output's mix reads the block states
    sources = [s for s in mixed if s.shape[1] == 1]
    assert len(sources) == 2 * 12 and all(s.untyped_storage().data_ptr() != states for s in sources)
    beside = model.logits(model.prefill(ids)["norm"][:1])
    # The two calls take other GEMM paths (one row against two), which leaves a few 1e-3 that ULP-level kernel changes
    # move either way: 0.99901 with copies and 0.99787 reading the view on the Triton prefill gate, 0.99687 on the CUDA
    # gate (and 0.99813 / 0.99869 against the first row of eight). The bug's size depends on the token (other pairs and
    # visits do not separate it as well), so the storage check above is the regression test and this bounds the rest.
    assert cosine(alone, beside) > 0.996


def test_dspark_covers_the_served_context():
    """The drafter is built for the context the engine serves (HIBANA_MAX_CONTEXT), and an executor that serves more
    than it covers is refused at startup: a request past the drafter's positions would stop the engine."""
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    before = engine_config.current()
    engine_config.install(before.replace(spec="7", spec_depths="1:3", max_context=40960))
    try:
        model = load()
        assert model.draft.cos.shape[0] >= 40960 + model.draft.block
        ex = Executor(model, num_pages=4096, num_slots=4, max_batch=1, max_context=40960, log=None)
        ex.enable_spec(7, proposer="dspark", state_strategy="snapshots")
        del ex
        gc.collect()
        with pytest.raises(ValueError, match="DSpark drafter covers"):
            Executor(model, num_pages=4096, num_slots=4, max_batch=1, max_context=81920, log=None).enable_spec(
                7, proposer="dspark", state_strategy="snapshots")
    finally:
        engine_config.install(before)


def chat_ids(text: str) -> list[int]:
    from hibana.tokenizer import SnapshotTokenizer
    tok = SnapshotTokenizer(checkpoint())
    return tok.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" + text + "<|end_message|>")


@pytest.mark.parametrize("sets", [1, 3])
@pytest.mark.parametrize("rows", [5, 8, 9, 16, 17, 24])
def test_qkv_matches_the_projections_in_fp64(rows, sets):
    """`kernels.qkv` (decode's 5-24-row query, key and value on an E4M3 trunk) against the three projections in FP64
    from the same E4M3 weights and BF16 inputs, a full-attention layer's shapes (key and value with their taps' rows,
    1,056): every segment reads its own input set and its own scale, partial 8-row groups and output tiles included."""
    from hibana.kernels import inkling as kernels
    gen = torch.Generator().manual_seed(rows * 10 + sets)
    nq, nk = 6560, 1056
    sizes = (nq, nk, nk)
    w = (torch.randn((sum(sizes), H), generator=gen) * 16).to(torch.float8_e4m3fn).to(DEVICE)
    scales = torch.tensor([0.002, 0.003, 0.001], device=DEVICE)
    x = torch.randn((sets, rows, H), generator=gen).to(torch.bfloat16).to(DEVICE)
    got = kernels.qkv(x if sets == 3 else x[0], w, nq, nq + nk, scales)
    parts = w.double().split(sizes)
    want = torch.cat([x[min(i, sets - 1)].double() @ part.T * float(s) for i, (part, s) in enumerate(zip(parts, scales))], dim=1)
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 0.01  # BF16 output: 2^-8 relative a value
    assert cosine(got, want) > 0.99999


@pytest.mark.parametrize("rows, sets", [(5, 1), (8, 3), (16, 1), (17, 3), (24, 3)])
def test_qkv_reads_a_bf16_trunk(rows, sets):
    """`kernels.qkv` on BF16 matrices (`exact`'s trunk): the stacked query, key and value, each segment reading its own
    input set, and a single matrix as the output projection's (one segment, a partial last tile), against the
    projections in FP64 from the same BF16 weights and inputs. Their 12-bit copies (a scale a segment, outliers and
    padding rows escaped) give the same bits."""
    from hibana.kernels import inkling as kernels
    from hibana.kernels import nf12
    gen = torch.Generator().manual_seed(rows * 10 + sets)
    sizes = (6560, 1056, 1056)
    w = torch.randn((sum(sizes), H), generator=gen) * 0.02
    w[6560:] *= 8  # the keys and values at another magnitude: another scale in the copy
    w.view(-1)[torch.randint(0, w.numel(), (4096,), generator=gen)] *= 2.0 ** 10  # outside any window: escaped groups
    w[6540:6560] = 0  # padding rows
    w = w.to(torch.bfloat16).to(DEVICE)
    nq, nk = sizes[0], sizes[1]
    x = torch.randn((sets, rows, H), generator=gen).to(torch.bfloat16).to(DEVICE)
    got = kernels.qkv(x if sets == 3 else x[0], w, nq, nq + nk)
    want = torch.cat([x[min(i, sets - 1)].double() @ part.T for i, part in enumerate(w.double().split(sizes))], dim=1)
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 0.01  # BF16 output: 2^-8 relative a value
    assert cosine(got, want) > 0.99999
    assert torch.equal(kernels.qkv(x if sets == 3 else x[0], nf12.checked(w, sizes)).view(torch.int16), got.view(torch.int16))
    single = w[:2320].contiguous()  # 72 tiles and a half
    got, want = kernels.qkv(x[0], single), x[0].double() @ single.double().T
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 0.01
    assert cosine(got, want) > 0.99999
    assert torch.equal(kernels.qkv(x[0], nf12.checked(single)).view(torch.int16), got.view(torch.int16))
