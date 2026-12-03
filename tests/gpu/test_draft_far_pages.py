"""DFlash2 far pages (HIBANA_DRAFT_PAGES): the target's page ranking in every KV format, the page store's round trip
through the drive, and a round's pick, read-back and in-place read against keys rotated at the packed positions."""
import os
import types

import numpy as np
import pytest
import torch

from hibana.cache.kv_pool import KvPool
from hibana.kernels.kv_fp4 import nvfp4_round
from hibana.model.parallel_draft import frequencies, rotate
from hibana.proposers.draft_pages import DraftPages, PagedKV, chain
from hibana.proposers.parallel import PAGE, DraftState, ParallelProposer
from hibana.target import QWEN38

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CFG = {"head_dim": 128, "rope_parameters": {"rope_theta": 1e7, "rope_type": "default"}}
DEV = torch.device("cuda")


@torch.inference_mode()
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "nvfp4"])
def test_the_scan_matches_the_targets_softmax_per_page(fmt):
    """Each kept query attends the cached keys at or before its position; a page's mass is that softmax summed over its
    keys, heads and queries, the page the recent tokens start in counted up to them."""
    from hibana.kernels.draft_scan import page_mass
    t, layer = QWEN38, QWEN38.attention_layer_ids[8]
    heads, kv, d, nq = t.num_attention_heads, t.num_kv_heads, t.head_dim, 8
    g = torch.Generator(device=DEV).manual_seed(0)
    pool = KvPool(6000, DEV, target=t, layer_ids=[layer], nvfp4=fmt == "nvfp4", dtype=torch.bfloat16 if fmt == "bf16" else torch.float8_e4m3fn)
    ends, recent = [2600, 1031, 2048], 512  # one with an empty ring row and one whose cut is on a page boundary
    pages = (torch.randperm(5999, generator=g, device=DEV)[:sum(ends)].to(torch.int32) + 1).split(ends)  # scattered, as a pool's are
    keys = [torch.randn((n, kv, d), generator=g, device=DEV).bfloat16() for n in ends]
    for p, k in zip(pages, keys):
        pool.write(layer, p, k, k)
    queries = torch.randn((4, nq, heads, d), generator=g, device=DEV).bfloat16()
    qpos = [[n - 1 - (n - 1 - i) % nq for i in range(nq)] for n in ends]  # the last 8 positions, by ring row
    qpos[1][3] = -1
    meta = torch.tensor([[1, 2, 3], ends, [n - recent for n in ends], np.cumsum([0] + ends[:-1]).tolist()], device=DEV)
    stored = pool.cache(layer)[0]
    scales = pool.scales(layer)
    if scales is not None:
        scales = scales[0].view(torch.uint8).view(stored.shape[0], kv, -1)
    blocks = max(-(-n // PAGE) for n in ends)
    mass = page_mass(queries, meta, torch.tensor(qpos, device=DEV), torch.cat(pages), stored if fmt != "fp8" else stored.view(torch.uint8),
                     scales, fmt, blocks)
    for i, (n, k) in enumerate(zip(ends, keys)):
        k = {"bf16": k, "fp8": k.to(torch.float8_e4m3fn).to(torch.bfloat16), "nvfp4": nvfp4_round(k)}[fmt].float()
        cut, ref = n - recent, torch.zeros(n, device=DEV)
        for row, position in enumerate(qpos[i]):
            if position >= 0:
                q = queries[i + 1, row].float().view(kv, heads // kv, d)
                ref[:position + 1] += torch.einsum("hgd,nhd->hgn", q, k[:position + 1]).mul(d ** -0.5).softmax(-1).sum((0, 1))
        ref = torch.nn.functional.pad(ref[:cut], (0, -cut % PAGE)).view(-1, PAGE).sum(-1)
        torch.testing.assert_close(mass[i, :len(ref)], ref, rtol=2e-2, atol=1e-4)


def store(tmp_path, monkeypatch, blocks, records, shape=(2, 2, PAGE, 8, 128), identity="draft", rows=0):
    monkeypatch.setattr("hibana.proposers.draft_pages.memory_backed", lambda path: None)  # the test directory may be a tmpfs
    stride = 2 * int(np.prod(shape))
    return DraftPages(tmp_path, identity, shape, blocks * stride, records * stride, DEV, rows=rows)


def rows_of(pages_store, pages):
    """[pages, PAGE]: the pages' rows in the store's K/V."""
    return pages_store.block_rows(torch.tensor([p.block for p in pages], device=DEV))[:, None] + torch.arange(PAGE, device=DEV)


def read(pages_store, page):
    """A page's K/V in the pool, [layers, 2, PAGE, kv heads, head dim]."""
    rows = rows_of(pages_store, [page])[0]
    return torch.stack([torch.stack([k[rows, 0], v[rows, 0]]) for k, v in pages_store.caches])


def fill(pages_store, keys, g):
    """Complete one page a key, with random K/V, in a block taken as a request takes its own, and hand it to the store;
    returns (pages, the new ones' contents)."""
    pages, new = [], []
    for key in keys:
        block = pages_store.take()
        adopted = pages_store.adopt(key, block)
        if adopted is None:  # the pool has it
            pages_store.give(block)
            pages.append(pages_store.get(key))
            continue
        pages.append(adopted[0])
        new.append(adopted[0])
    data = torch.randn((len(new), *pages_store.shape), generator=g, device=DEV).bfloat16()
    if new:
        rows = rows_of(pages_store, new)
        for layer, (k, v) in enumerate(pages_store.caches):
            k[rows, 0], v[rows, 0] = data[:, layer, 0], data[:, layer, 1]
    pages_store.store(new)
    pages_store.unpin(new)  # a request keeps its recent pages pinned; these are behind every window
    return pages, data


@torch.inference_mode()
def test_pages_leave_the_pool_for_the_drive_and_come_back(tmp_path, monkeypatch):
    monkeypatch.setattr("hibana.proposers.draft_pages.STAGING", 1)
    s = store(tmp_path, monkeypatch, blocks=4, records=6)
    g = torch.Generator(device=DEV).manual_seed(1)
    keys, _ = chain("draft", list(range(8 * PAGE)))
    assert chain("draft", list(range(4 * PAGE, 8 * PAGE)), keys[3])[0] == keys[4:]  # the chain continues from a page's hash
    first, a = fill(s, keys[:2], g)
    assert fill(s, keys[:2], g)[0] == first and s.shared == 2  # a prefix computed again is stored once
    more, a2 = fill(s, keys[2:4], g)
    first, a = first + more, torch.cat([a, a2])
    assert s.hold(first[:1]) and not s.hold(first)  # picks leave the staging block unpinned
    second, b = fill(s, keys[4:6], g)  # the pool is full: two unpinned pages give up their blocks once written
    assert first[0].block >= 0 and sum(p.block < 0 for p in first) == 2 and s.pool_evictions == 2
    gone = [p for p in first if p.block < 0]
    assert not s.ready(gone) and s.hold(gone)
    while not s.ready(gone):
        s.poll(wait=True)
    for page in gone:  # read back from the drive, bit for bit
        assert torch.equal(read(s, page), a[first.index(page)])
    assert torch.equal(read(s, first[0]), a[0])
    s.unpin(first[:1])
    third, _ = fill(s, keys[6:8], g)  # the drive is full: its least recently used unpinned pages are gone for good
    assert s.ssd_evictions == 2 and sum(p.dead for p in first + second) == 2 and not any(p.dead for p in gone)
    assert not s.hold([p for p in first + second if p.dead][:1]) and all(p is not None for p in third)
    kept = {p.key: read(s, p) for p in gone}
    live = {p.key for p in first + second + third if not p.dead}
    s.close()

    s = store(tmp_path, monkeypatch, blocks=4, records=6)  # a restart: the journal names the pages that were stored
    assert s.restored == len(live) == 6 and set(s.pages) == live and not s.free_records
    back = [s.get(key) for key in kept]
    assert s.hold(back)
    while not s.ready(back):
        s.poll(wait=True)
    assert all(torch.equal(read(s, p), kept[p.key]) for p in back)
    fd = os.open(s.dir / "pages.bin", os.O_WRONLY)
    try:
        os.pwrite(fd, b"\1" * 4096, back[0].record * s.stride)  # bytes that never landed
    finally:
        os.close(fd)
    s.unpin(back)
    fill(s, chain("draft", list(range(12 * PAGE)))[0][8:], g)  # four new pages take every block, the damaged page's too
    assert s.hold(back[:1])
    while back[0].loading:
        s.poll(wait=True)
    assert back[0].dead and s.errors == 1  # the CRC caught it: a miss, never wrong K/V
    s.close()
    s = store(tmp_path, monkeypatch, blocks=4, records=6, identity="another draft")  # not this draft's pages
    assert s.restored == 0 and len(s.free_records) == 6
    s.close()


def proposer(tmp_path, monkeypatch, batch=2, window=2048, recent=512, k=7, kv_heads=8):
    from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
    p = object.__new__(ParallelProposer)
    p.model = types.SimpleNamespace(kv_heads=kv_heads, heads=16, head_dim=128, layers=2)
    p.window, p.k, p.pages, p.wait = window, k, True, True
    p.budget, p.recent, p.nq = window - 1, recent, 8
    p.pick_pages, p.context, p.cache_identity, p.free_slots = -(-(window - 1 - recent) // PAGE), types.SimpleNamespace(device=DEV), "draft", []
    # too few blocks for both requests' whole contexts: the oldest pages leave the pool once written
    p.store = store(tmp_path, monkeypatch, blocks=112, records=4096, rows=PagedKV.head_rows(batch, k))
    p.kv, p.caches = PagedKV(p.store, batch, k, window, recent, DEV), p.store.caches
    p.planner = AttentionPlanner(AttentionGeometry(16, kv_heads, 128, window_left=window - 1,
                                                   rope_theta=CFG["rope_parameters"]["rope_theta"]))
    return p, torch.Generator(device=DEV).manual_seed(0)


@torch.inference_mode()
def test_a_round_reads_the_picked_pages_before_the_recent_tokens(tmp_path, monkeypatch):
    """A request past the budget reads its best pages (stored ones only, best first until the next would not fit, the
    last one cut at the recent tokens) in place from the pool, then its recent tokens from its own blocks, and lets its
    older pages go: the attention over those rows, rotating the keys itself, is the attention over the same keys rotated
    at the packed positions. A request within the budget reads its window."""
    p, g = proposer(tmp_path, monkeypatch)
    ends = [6000, 1500]
    reqs = [types.SimpleNamespace(prompt_ids=list(range(i, i + n)), output_ids=[], committed_len=n) for i, n in enumerate(ends)]
    states, truth = [], []  # truth: each request's K/V of layer 1 by position, the keys without RoPE
    for i, (req, n) in enumerate(zip(reqs, ends)):
        state = req.proposer_state = p.kv.active[i + 1] = DraftState(i + 1, qpos=[n - 1] * 8)
        kv = torch.randn((2, n, 8, 128), generator=g, device=DEV).bfloat16()
        for start in range(0, n, 8 * PAGE):  # as a prefill writes it: a few pages, then the whole ones go to the store
            end = min(start + 8 * PAGE, n)
            p.kv.ensure(state, start, end)
            rows = torch.from_numpy(p.kv.rows(state, start, end)).to(DEV)
            for keys, values in p.caches:
                keys[rows, 0], values[rows, 0] = kv[0, start:end], kv[1, start:end]
            state.end = end
            p._seal(req, state)
            p.kv.trim(state)
        states.append(state)
        truth.append(kv)
    while p.store.inflight or p.store.unsynced:
        p.store.poll(wait=True)
    assert all(len(state.blocks) <= p.kv.own_pages for state in states) and all(page is not None for page in states[0].stored)
    mass = torch.rand(-(-6000 // PAGE), generator=g, device=DEV).cpu().numpy()
    mass[7] = mass[3]  # a tie: the earlier page first
    mass[0] = 3.  # the oldest page, which left the pool: read back
    mass[(ends[0] - p.recent) // PAGE] = 2.  # the page the recent tokens start in: read up to them
    p._select = lambda picking: [p._pick(state, mass) for _, state in picking]
    histories = p._page_histories(reqs, 5)
    assert p.store.pool_evictions > 0 and p.store.reads > 0 and (p.page_drafts, p.window_drafts) == (1, 0)

    cut = ends[0] - p.recent
    n = -(-cut // PAGE)
    sizes = [PAGE] * (n - 1) + [cut - (n - 1) * PAGE]
    order = sorted(range(n), key=lambda page: (-mass[page], page))
    chosen, room = [], p.budget - p.recent
    for page in order:
        if sizes[page] > room:
            break
        chosen.append(page)
        room -= sizes[page]
    chosen.sort()
    numbers, read, held = states[0].held
    assert numbers.tolist() == chosen and read.tolist() == [sizes[page] for page in chosen] and {0, n - 1} <= set(chosen)
    total = sum(read)
    far = np.concatenate([p.store.block_rows(page.block) + np.arange(size) for page, size in zip(held, read)])
    want = np.concatenate([far, p.kv.rows(states[0], cut, ends[0]), p.kv.drafted(1, 5)])
    assert histories[0].tolist() == want.tolist() and total + p.recent <= p.budget
    assert len(states[0].blocks) <= p.kv.recent_pages  # with a pick it keeps its recent pages only
    assert states[1].held is None  # within the budget: its window, here its whole context
    assert histories[1].tolist() == np.concatenate([p.kv.rows(states[1], 0, ends[1]), p.kv.drafted(2, 5)]).tolist()

    keys, values = p.caches[1]
    position = np.concatenate([page * PAGE + np.arange(size) for page, size in zip(chosen, read)] + [np.arange(cut, ends[0])])
    context = histories[0][:-5]
    assert torch.equal(keys[context, 0], truth[0][0, position]) and torch.equal(values[context, 0], truth[0][1, position])

    import flashinfer
    from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
    s, rows = 5, histories[0]
    cos, sin = frequencies(CFG, len(rows), DEV)
    index = torch.arange(len(rows), device=DEV)
    q = torch.randn((s, 16, 128), generator=g, device=DEV).bfloat16()
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(64 << 20, dtype=torch.uint8, device=DEV), "NHD")
    p._plan(wrapper, [rows], 1, s)
    got = wrapper.run(q, (keys, values)).float()
    rotated = rotate(keys[rows, 0].contiguous(), index, cos, sin)[:, None].contiguous()  # at their index: the packed positions
    plain = AttentionPlanner(AttentionGeometry(16, 8, 128, window_left=p.window - 1))
    plain.paged_prefill(wrapper, torch.tensor([0, s], dtype=torch.int32), torch.tensor([0, len(rows)], dtype=torch.int32),
                        index.to(torch.int32), torch.ones(1, dtype=torch.int32), causal=False, guard=False)
    ref = wrapper.run(rotate(q, index[-s:], cos, sin), (rotated, values[rows].contiguous())).float()
    # the reference rounds its rotation to BF16 (as the draft's own does), the attention kernel rotates in FP32
    assert torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0) > 0.9999
    gone = next(page for page in range(n) if page not in chosen)  # it leaves the drive and is stored again under its key
    old = states[0].stored[gone]
    p.store._drop(old)
    fill(p.store, [old.key], g)
    p._pick(states[0], mass)
    assert states[0].stored[gone] is not old and states[0].have[gone]  # the request can pick it again
    p.release(reqs[0]), p.release(reqs[1])
    assert not p.store.pinned and not p.store.owned  # a release leaves nothing held
    # wide-window drafts (window >= 4096) need a rowmap ring wider than 64 pages so active pages do not alias
    wide = PagedKV(p.store, 1, 7, 4096, 512, DEV)
    assert wide.map > wide.own_pages
    # prefetch clips a remembered pick to the resumed request's cut and rejects picks exceeding the current budget
    p.picks = {1: ([0, 2, 10], [PAGE, PAGE, PAGE]), 2: (list(range(30)), [PAGE] * 30)}
    short_req = types.SimpleNamespace(prompt_ids=list(range(6000)), output_ids=[], prefill_len=640 + p.recent + 10,
                                      proposer_state=None, match=types.SimpleNamespace(snapshot=types.SimpleNamespace(auxiliary={p.cache_identity: 1})))
    p.prefetch(short_req)
    assert short_req.proposer_state.wanted[0].tolist() == [0, 2, 10] and short_req.proposer_state.wanted[1].tolist() == [PAGE, PAGE, 10]
    p.release(short_req)
    over_req = types.SimpleNamespace(prompt_ids=list(range(6000)), output_ids=[], prefill_len=6000,
                                     proposer_state=None, match=types.SimpleNamespace(snapshot=types.SimpleNamespace(auxiliary={p.cache_identity: 2})))
    p.prefetch(over_req)
    assert over_req.proposer_state is None
    assert not p.store.pinned and not p.store.owned
    p.store.close()


@torch.inference_mode()
def test_selecting_verify_graph_exposes_queries_written_before_signal():
    """VerifyGraphs._sparse_body signals from the pick layer before copying out["features"] into st["features"]:
    VerifyGraphs.run must return the selecting graph's own queries buffer so pick_during_verify reads the current
    round's queries rather than the previous round's."""
    from hibana.engine.contracts import FeatureRequest
    from hibana.engine.spec_graphs import VerifyGraphs

    class Model:
        def forward(self, tokens, ctx):
            q = (tokens.to(torch.bfloat16) + 1.0).view(-1, 1)
            # capture-time identity check: the queries buffer written here is what the pick layer signals on
            return {"norm": q.clone(), "features": {"queries": q}}

        def logits(self, norm):
            return torch.zeros((norm.shape[0], 4), dtype=torch.bfloat16, device=norm.device)

    class Extras:
        variants = ("dense", "selecting")
        def buffers(self, n): return None
        def selecting(self, *args): return None
        def fill(self, *args, **kwargs): pass

    ex = types.SimpleNamespace(
        max_context=16, max_batch=1, device=DEV, mrope=False, extras=Extras(), model=Model(),
        kv_pool=types.SimpleNamespace(nvfp4=False, pad_pages=lambda n: torch.zeros(n, dtype=torch.int32, device=DEV)),
        state_pool=None, target=types.SimpleNamespace(num_attention_heads=1),
        attention=types.SimpleNamespace(paged_prefill=lambda *a, **kw: None),
    )
    spec = types.SimpleNamespace(
        ex=ex, device=DEV, k=1, inter_ssm=None, replay=None, conv_windows=None, aux_windows={},
        proposer=types.SimpleNamespace(requirements=types.SimpleNamespace(features=FeatureRequest(queries=0))),
    )
    vg = VerifyGraphs(spec, depth=1, sizes=(1,))
    vg.capture()
    st = vg._st[1]
    assert st["selecting_queries"] is not None and st["selecting_queries"].data_ptr() != st["features"]["queries"].data_ptr()
    toks = torch.tensor([5, 6], dtype=torch.int64, device=DEV)
    pos = torch.tensor([0, 1], dtype=torch.int64, device=DEV)
    pages = torch.zeros(2, dtype=torch.int32, device=DEV)
    slots = torch.zeros(1, dtype=torch.int32, device=DEV)
    kv = [torch.zeros(3, dtype=torch.int32, device=DEV)]
    _, _, _, layers, _ = vg.run(toks, pos, pages, slots, kv, variant="selecting")
    assert layers["queries"].data_ptr() == st["selecting_queries"].data_ptr()
    assert layers["queries"].flatten().tolist() == [6.0, 7.0]


@torch.inference_mode()
def test_served_requests_draft_on_target_picked_pages(qwen38, tmp_path, monkeypatch):
    """On the 27B, with captured graphs: requests past the draft's budget draft on the pages its target picked (the
    verification graphs return the queries and signal the pick layer, the pages go through the store), a request resumed
    from the prefix cache finds the history an earlier one stored, a release leaves nothing pinned, and requests
    decoded without drafts keep a bounded number of pages."""
    import gc
    from hibana import config
    from hibana.engine import config as engine_config
    from hibana.engine.executor import Executor
    from hibana.engine.prompts import PARAGRAPH
    from hibana.engine.sampler import SamplingParams
    from hibana.tokenizer import SnapshotTokenizer
    monkeypatch.setattr("hibana.proposers.draft_pages.memory_backed", lambda path: None)
    tape = SnapshotTokenizer(config.snapshot_dir()).encode(PARAGRAPH * 64)
    prompts = [[100 + i] + tape[:5000 + 700 * i] for i in range(2)]
    gc.collect()
    torch.cuda.empty_cache()
    with engine_config.using(engine_config.current().replace(draft_pages=True, draft_pages_wait=True, ssd_dir=str(tmp_path))):
        ex = Executor(qwen38, num_pages=35000, num_slots=12)
        ex.enable_spec(7, proposer='dflash2', state_strategy='reconstruct', draft_precision='fp8')
        ex.capture_graphs()
        p = ex.spec.proposer
        for resumed in (False, True):
            before = p.page_drafts
            reqs = ex.generate_batch([(ids, SamplingParams(max_new_tokens=48, ignore_eos=True)) for ids in prompts])
            assert all(len(r.output_ids) == 48 and r.spec_rounds > 0 and bool(r.prefix_len) == resumed for r in reqs)
            assert p.page_drafts - before >= sum(r.spec_rounds for r in reqs) - 2 and not p.store.pinned and not p.store.owned
        stats = p.store.stats()
        # the first pass stored every whole page of both prompts; the second found its windows' pages stored
        assert stats['sealed'] >= sum(len(ids) // PAGE for ids in prompts) and stats['shared'] > 0
        assert stats['errors'] == stats['unstored'] == 0 and p.window_drafts <= 2 and len(p.free_slots) == 4
        assert p.early_picks > 0 and not p.early_missed  # the later picks were made during the verification forwards
        # decoded without drafts (a depth table's 0 bucket), each token's row still goes through the page pool: a request
        # keeps its window of pages however long the reply
        own, ensure = [], p.kv.ensure
        monkeypatch.setattr(p.kv, "ensure", lambda state, start, end: (
            ensure(state, start, end), own.append(len(state.blocks) if end - start == 1 else 0))[0])  # the decoded tokens' only
        monkeypatch.setattr(ex.spec.depth_policy, "choose", lambda requests: 0)
        reqs = ex.generate_batch([(ids, SamplingParams(max_new_tokens=200, ignore_eos=True)) for ids in prompts])
        assert all(len(r.output_ids) == 200 and r.spec_rounds == 0 for r in reqs)
        assert 0 < max(own) <= p.kv.own_pages and not p.store.pinned and not p.store.owned
        # device-resident acceptance (`AcceptGraphs` + `feedback_device`) with far pages and early picks
        monkeypatch.setattr(ex.spec.depth_policy, "choose", lambda requests: 7)
        ex.spec.device_accept = True
        before_da = p.page_drafts
        reqs = ex.generate_batch([(ids, SamplingParams(max_new_tokens=48, ignore_eos=True)) for ids in prompts])
        assert all(len(r.output_ids) == 48 and r.spec_rounds > 0 for r in reqs)
        assert p.page_drafts - before_da >= sum(r.spec_rounds for r in reqs) - 2 and not p.store.pinned and not p.store.owned
        ex.flush_cache()
        p.store.close()
