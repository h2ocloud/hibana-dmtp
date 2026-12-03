"""Locks through the real Executor, StateManager, RadixCache, Scheduler and MtpProposer (the stub models of
`test_resume_under_slot_pressure`).

A request has one lock at a time (`req.lock`, a `radix.TreeLock`): taken at its matched node at admission, moved by
`StateManager.checkpoint` after each prefill chunk the drafter has ingested to the deepest snapshot that chunk placed (a
chunk end, then the prompt's last chunk end), and ended at release, retraction or a failed admission. Each move locks the
new node before it unlocks the old one. A running request owns no private snapshot between steps, and the tree holds at
most one of its spare chunk ends: the next checkpoint frees the one before.
"""
import dataclasses
import random

import pytest

from hibana.cache.kv_pool import KvPool
from hibana.cache.request_state import StateManager
from hibana.engine.sampler import SamplingParams
from hibana.target import FLASHNEXT
from tests.unit.test_resume_under_slot_pressure import (CPU, CountingCache, HostKvPool, conversation, depth, draw, harness,
                                                        locked, run_turn)

PARAMS = SamplingParams(max_new_tokens=24, ignore_eos=True)


def last_chunk_end(n, start):
    """Where the forward [start, n) that ends a prompt snapshots: its last 64-token grid point before n (0: none)."""
    s = start + (n - 1 - start) // 64 * 64
    return s if s > start else 0


def first_turn(h, seed, n=650):
    return run_turn(h, draw(random.Random(seed), n)).request


def spare_snapshots(cache):
    return sorted(n.depth for n in cache._walk(l1_only=True) if n.snapshot is not None and n.snapshot.spare)


def test_one_lock_per_request_through_admission_every_chunk_decode_retraction_and_release():
    h = harness(slots=24, max_batch=4)
    cache = h.ex.cache
    first = first_turn(h, "one-lock")
    assert not cache.locks() and spare_snapshots(cache) == [721]  # its reply end
    prompt = first.prompt_ids + draw(random.Random("one-lock-2"), 5000)  # resumes at the first prompt's last chunk end
    req = h.ex.admit(prompt, PARAMS)
    assert req.prefix_len == 640 and req.lock.node is req.match.node and locked(cache, [req]) == 1
    n, depths = req.prefill_len, []
    while not req.prefill_done:
        h.ex.prefill(req, max_tokens=2048)
        depths.append(depth(req))
        assert locked(cache, [req]) == 1 and req.lock.node.state_lock_ref == 1 and not req.private
        own = [depths[-1]] if req.lock.node.snapshot.spare else []
        assert spare_snapshots(cache) == sorted(own + [721]), "one spare chunk end of its own: its lock's"
        h.ex.state.check()
    # every chunk moved the lock: its chunk end (2688, 4736), then the last chunk end in the last forward
    assert depths == [2688, 4736, last_chunk_end(n, 4736)] and not req.private
    assert cache.node_at(prompt[:2688]).snapshot is None, "the earlier spare chunk end went at the next checkpoint"
    for _ in range(3):
        h.ex.decode_step([req])
        assert locked(cache, [req]) == 1 and depth(req) == depths[-1]
    h.ex.retract(req)  # the scheduler's retraction under memory pressure
    assert req.lock is None and not cache.locks()
    h.ex.admit(req.prompt_ids, req.params, req)  # the replay resumes at its own last chunk end
    assert req.prefix_len == depths[-1] and depth(req) == depths[-1] and locked(cache, [req]) == 1
    while not req.prefill_done:
        h.ex.prefill(req)
        assert locked(cache, [req]) == 1
    while not req.finished:
        h.ex.decode_step([req])
    h.ex.release(req)
    assert not cache.locks() and all(n.lock_ref == 0 for n in cache._walk())
    h.ex.state.check()


def test_batched_prefill_keeps_one_lock_per_request():
    h = harness(slots=24, max_batch=4)
    cache = h.ex.cache
    first = first_turn(h, "batched")
    a = h.ex.admit(first.prompt_ids + draw(random.Random("a"), 3000), PARAMS)  # resumes: locks the matched node
    b = h.ex.admit(draw(random.Random("b"), 3000), PARAMS)  # resumes nowhere: no lock until its first checkpoint
    assert (a.lock.node is a.match.node, b.lock) == (True, None) and locked(cache, [a, b]) == 1
    while not (a.prefill_done and b.prefill_done):
        h.ex.prefill_batch([(r, min(1024, r.prefill_len - r.prefill_pos)) for r in (a, b) if not r.prefill_done])
        assert locked(cache, [a, b]) == sum(r.lock is not None for r in (a, b)) and not a.private and not b.private
        h.ex.state.check()
    # 1,024-token chunks: a's last starts at 2688 and b's at 2048, and each places its prompt's last chunk end
    assert locked(cache, [a, b]) == 2 and (depth(a), depth(b)) == (last_chunk_end(3650, 2688), last_chunk_end(3000, 2048))
    for r in (a, b):
        h.ex.release(r)
    assert not cache.locks()


@pytest.mark.parametrize("others", [0, 2], ids=["solo", "batched"])
def test_the_lock_never_moves_before_the_first_ingest(others):
    """With the drafter on, the request's lock leaves its matched node only after the drafter read that node at the
    first prefill chunk, alone or in a batched prefill (unrelated prompts prefilled alongside)."""
    h = harness(slots=16, max_batch=4)
    events = []  # (request, event, lock depth)
    ingest, checkpoint = h.proposer.ingest_prefill, h.ex.state.checkpoint

    def recording_ingest(req, new_ids, start, result):
        if not req.output_ids:  # prefill (its first token is sampled after the last chunk's ingest), not decode
            events.append((req, "ingest", depth(req) or 0))
        return ingest(req, new_ids, start, result)

    def recording_checkpoint(req, up_to):
        before = depth(req)
        checkpoint(req, up_to)
        if depth(req) != before:
            events.append((req, "move", depth(req)))
    h.proposer.ingest_prefill = recording_ingest
    h.ex.state.checkpoint = recording_checkpoint
    prompts = [draw(random.Random("order"), 650)]
    for t in range(1, 5):  # every other turn adds more than a chunk (8,192 tokens alone, 4,096 batched)
        prompts.append(prompts[-1] + draw(random.Random(t), 70 + 9000 * (t % 2)))
    turns = [run_turn(h, p, others=others) for p in prompts]
    requests = list(dict.fromkeys(r for r, _, _ in events))
    assert len(requests) == len(turns) * (1 + others)  # each turn and its unrelated prompts
    for req in requests:
        mine = [e for _, e, _ in ((r, e, at) for r, e, at in events if r is req)]
        first = next(at for r, e, at in events if r is req)
        # the first ingest reads the matched node while the request's lock is still there; every move comes after it
        # (each prompt adds more than a grid past its match, so its first forward places a snapshot)
        assert mine[0] == "ingest" and first == req.prefix_len and "move" in mine, mine
    for turn in turns[1:]:
        assert turn.drafter == "hit" and turn.locked_at_ingest
    assert any(len([1 for r, e, _ in events if r is t.request and e == "move"]) > 1 for t in turns)  # chunked


def test_a_chunked_prompt_moves_its_lock_per_chunk_and_keeps_one_spare_chunk_end():
    h = harness(slots=32, max_batch=4)
    cache = h.ex.cache
    prompt = draw(random.Random("chunks"), 9000)
    req = h.ex.admit(prompt, PARAMS)
    seen = []
    while not req.prefill_done:
        h.ex.prefill(req, max_tokens=2048)
        seen.append(depth(req))
        assert len(spare_snapshots(cache)) <= 1
        if len(seen) == 2:  # retracted mid-prefill: the retry resumes at its spare chunk end, no longer spare then
            h.ex.retract(req)
            h.ex.admit(req.prompt_ids, req.params, req)
            assert req.prefix_len == 4096 and not req.lock.node.snapshot.spare
    assert seen == [2048, 4096, 6144, 8192, last_chunk_end(9000, 8192)]
    assert [p for p in seen[:-1] if cache.node_at(prompt[:p]).snapshot is not None] == [4096], \
        "only the chunk end it resumed from (not spare after the resume) outlives the next checkpoint"
    assert not req.lock.node.snapshot.spare and not req.private and locked(cache, [req]) == 1
    h.ex.release(req)
    assert not cache.locks()


def agent_conversation(seed, turns=8, header=650, user=50, rerender=30, reply=70, tools=(300, 150, 500, 200)):
    """An agent's prompts as its chat template renders them again each turn, with the chat API's message boundary
    (the start of the prompt's last message): turn t keeps turn t-1's prompt but its last `rerender` tokens (the
    generation prompt, rendered again with the recorded reply), then the reply and a tool result, its last message. The
    first turn's last message is its user message. The server's own output (all TOKEN) is never part of the next
    prompt. Returns (prompt, message boundary) per turn."""
    rng = random.Random(seed)
    out = [(draw(rng, header), header - user)]
    for t in range(1, turns):
        prev = out[-1][0][:-rerender] + draw(rng, rerender + reply)
        out.append((prev + draw(rng, tools[(t - 1) % len(tools)]), len(prev)))
    return out


def test_each_agent_turn_resumes_at_the_previous_turns_message_boundary_or_last_chunk_end_under_slot_pressure():
    """Turn k+1 shares turn k's prompt only up to 30 tokens before its end, so turn k's reply end cannot serve it, nor
    its last chunk end when that falls in the last 30 tokens: it resumes at the deepest of turn k's two not-spare
    snapshots it keeps, its message boundary (the start of its last message, from the chat API, on its forward's grid)
    or its last chunk end. Slot pressure keeps both (it takes the spare reply ends first), and the turn drafts from
    the one it resumes at."""
    h = harness(slots=8, max_batch=4)
    cache = h.ex.cache
    turns, placed = [], []
    for prompt, boundary in agent_conversation("agent"):
        turns.append(run_turn(h, prompt, boundary=boundary))
        start, n = turns[-1].resume, len(prompt)  # one forward from its match: the solo chunk holds the new tokens
        placed.append((start + (boundary - start) // 64 * 64, start + (n - 1 - start) // 64 * 64, n - 30))
    assert cache.taken > 0, "precondition: slot pressure took snapshots"
    expected = [max(p for p in (at_boundary, last) if p <= kept) for at_boundary, last, kept in placed]
    assert [t.resume for t in turns[1:]] == expected[:-1]
    assert any(last > kept for _, last, kept in placed[:-1]), "precondition: some turn needed its message boundary"
    assert all(t.drafter == "hit" and t.kept and t.drafted and t.state_exact for t in turns[1:])
    assert (h.proposer.cache_hits, h.proposer.cache_fallbacks) == (len(turns) - 1, 0)
    assert not cache.locks()


# ---- the sliding pool (`KvPool.sliding`): a running request holds the window pages of its own last `window` tokens,
# a snapshot in the tree those of the `window` tokens before it, and nothing else holds one
WINDOW = 300


class WindowHostPool(HostKvPool):
    """`HostKvPool` with a sliding pool (its allocator alone: the stubs keep no K/V); counts the window pages moved."""

    def __init__(self, num_pages, on_free, window_pages):
        target = dataclasses.replace(FLASHNEXT, window_layer_ids=(0,), sliding_window=WINDOW)
        KvPool.__init__(self, num_pages, CPU, layer_ids=[], target=target, window_pages=window_pages)
        self.on_free = on_free
        self.moves = 0
        retain = self.sliding.retain

        def counted(pages, donor=None):
            moved = retain(pages, donor)
            self.moves += len(moved)
            return moved
        self.sliding.retain = counted


def windowed(slots, max_batch, window_pages):
    """The harness with a window pool, its holders checked after every decode step too (prefill steps check already)."""
    h = harness(slots=slots, max_batch=max_batch)
    ex = h.ex
    ex.kv_pool = WindowHostPool(ex.kv_pool.num_pages, h.head.freed, window_pages)
    ex.state = StateManager(ex.kv_pool, ex.state_pool, CountingCache(ex.kv_pool, ex.state_pool, CPU))
    h.proposer.radix = ex.cache
    step = ex.decode_step

    def checked(reqs):
        out = step(reqs)
        ex.state.check()
        return out
    ex.decode_step = checked
    return h


def window_turns(h, seed, n=6):
    return [run_turn(h, prompt, out=400) for prompt in conversation(seed, turns=n, reply=500, tools=(1500, 300, 2500))]


def test_window_pool_resumes_where_the_shared_pool_does():
    plain = [t.resume for t in window_turns(harness(slots=24, max_batch=4), "conv")]
    h = windowed(slots=24, max_batch=4, window_pages=24 * WINDOW + 8192)
    assert [t.resume for t in window_turns(h, "conv")] == plain and any(plain[1:])
    sliding = h.ex.kv_pool.sliding
    assert sliding.free_count == sliding.num_pages - 1 - len(set(h.ex.cache.window_holders()))  # the tree's alone
    h.ex.flush_cache()
    h.ex.state.check()
    assert sliding.free_count == sliding.num_pages - 1


def test_a_branching_point_takes_the_requests_window_pages():
    """B shares A's first 2,000 tokens, where A left no snapshot: B prefills them again, snapshots at the branching
    point, and its copies of the window before it become the tree's; C then resumes there."""
    h = windowed(slots=24, max_batch=4, window_pages=24 * WINDOW + 8192)
    rng = random.Random("branch")
    a = draw(rng, 3000)
    run_turn(h, a)
    assert run_turn(h, a[:2000] + draw(rng, 900)).resume == 0 and h.ex.kv_pool.moves >= WINDOW - 64
    assert 2000 - 64 < run_turn(h, a[:2000] + draw(rng, 400)).resume <= 2000
    h.ex.state.check()


def test_window_pressure_takes_unlocked_snapshots():
    h = windowed(slots=24, max_batch=4, window_pages=8192 + 2 * WINDOW + 64 + 1)  # one solo chunk, a lock and a window
    rng = random.Random("pressure")
    prompts = [draw(rng, 7000) for _ in range(8)]  # fresh prompts: each prefills one 7,000-token chunk
    for prompt in prompts:
        run_turn(h, prompt)
    assert h.ex.cache.evicted["window", True] + h.ex.cache.evicted["window", False] > 0
    assert run_turn(h, prompts[-1] + draw(rng, 100)).resume > 6900  # the last one's snapshots stayed
    h.ex.state.check()


def test_window_pages_through_batched_prefill_a_failed_forward_and_retraction():
    """Four requests share a prefix and prefill in batched chunks; a forward that fails gives back the window pages
    its chunks took on every row; one request is retracted mid-decode and resumes at its last checkpoint."""
    h = windowed(slots=32, max_batch=4, window_pages=32 * WINDOW + 8192)
    ex = h.ex
    params = SamplingParams(max_new_tokens=350, ignore_eos=True)
    rng = random.Random("retract")
    shared = draw(rng, 2500)
    run_turn(h, shared + draw(rng, 50))
    reqs = [ex.admit(shared + draw(rng, 700 + 300 * i), params) for i in range(4)]
    assert all(r.prefix_len > 2000 for r in reqs)
    forward = ex.model.forward
    ex.model.forward = lambda *a, **k: (_ for _ in ()).throw(MemoryError("a failed forward"))
    with pytest.raises(MemoryError):
        ex.prefill_batch([(r, 512) for r in reqs])
    ex.model.forward = forward
    ex.state.check()
    while not all(r.prefill_done for r in reqs):
        ex.prefill_batch([(r, min(512, r.prefill_len - r.prefill_pos)) for r in reqs if not r.prefill_done])
    for _ in range(5):
        ex.decode_step(reqs)
    victim = reqs[1]
    ex.retract(victim)
    ex.state.check()
    ex.admit(victim.prompt_ids, victim.params, victim)
    assert victim.prefix_len > 2000
    while not victim.prefill_done:
        ex.prefill(victim, max_tokens=512)
    while not all(r.finished for r in reqs):
        ex.decode_step([r for r in reqs if not r.finished])
    for r in reqs:
        assert r.output_ids[-1] == 7
        ex.release(r)
    ex.state.check()


def test_a_window_page_released_or_freed_out_of_turn_is_an_error():
    """Every holder lets go explicitly: freeing a full page that still holds a window page, releasing one without a
    window page or binding one twice fails at once instead of leaking or skipping."""
    pool = WindowHostPool(64, lambda pages: None, window_pages=16)
    _, pages = pool.alloc_with_ids(3)
    pool.sliding.alloc(pages)
    with pytest.raises(AssertionError, match="freed while it holds"):
        pool.free_ids(pages[:1])
    with pytest.raises(AssertionError, match="has one"):
        pool.sliding.alloc(pages[:1])
    pool.sliding.unref(pages)
    with pytest.raises(AssertionError, match="without a window page"):
        pool.sliding.unref(pages[:1])
    pool.free_ids(pages)
    assert pool.sliding.free_count == 15
