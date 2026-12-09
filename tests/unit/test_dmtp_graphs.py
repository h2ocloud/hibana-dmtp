# SPDX-License-Identifier: Apache-2.0
"""The DMTP block graph path (`proposers/dmtp_graphs.py`) on the CPU: static buffers, bucket padding, FlashInfer's plans and
the paged attention over the drafter's caches, against the reference block forward.

FlashInfer and CUDA graphs need a GPU (`tests/gpu/test_dmtp_graphs.py` checks the real ones against the same reference);
here a stand-in wrapper implements the semantics the code relies on: page size 1, non-causal, `window_left` measured from
a query's own index in the request's key rows (its position within the kv sequence, queries being the last rows), and a
capture that runs the body once and replays it by calling it again. What this catches: wrong cache rows, ring wrap,
the window's off-by-one, the block's own rows, padded requests touching real ones, a plan that does not fit its buffers."""
import math
from types import SimpleNamespace

import pytest
import torch

from hibana.engine.contracts import ProposerContext
from hibana.model import dmtp_draft as dd
from hibana.proposers.dmtp import DmtpProposer
from hibana.proposers.dmtp_graphs import DmtpGraphs
from tests.unit.test_dmtp_draft import H, VOCAB, Target, tiny_config, tiny_weights
from tests.unit.test_dmtp_proposer import CPU, Head, RecordingDmtp, expected_output, harness, prompts  # noqa: F401
from hibana.engine.sampler import SamplingParams

MAX_BATCH = 4


class RefWrapper:
    """BatchPrefillWithPagedKVCacheWrapper's behaviour for the way DMTP uses it, in torch."""

    def __init__(self, workspace, buffers):
        self.buffers = buffers

    def plan(self, qo_indptr, kv_indptr, kv_indices, last_page_len, heads, kv_heads, head_dim, page_size, **kw):
        assert page_size == 1 and kw["causal"] is False and (last_page_len == 1).all()
        assert len(qo_indptr) == len(self.buffers["qo_indptr"]) and len(kv_indptr) == len(self.buffers["kv_indptr"])
        assert int(kv_indptr[-1]) == len(kv_indices) <= len(self.buffers["kv_indices"]), "the plan does not fit its buffers"
        assert (torch.diff(qo_indptr) == dd.BLOCK).all() and (torch.diff(kv_indptr) >= dd.BLOCK).all()
        self.qo, self.kv, self.idx = qo_indptr.long().clone(), kv_indptr.long().clone(), kv_indices.long().clone()
        self.heads, self.kv_heads, self.scale = heads, kv_heads, kw["sm_scale"]
        self.window_left = kw.get("window_left", -1)

    def run(self, q, cache):
        keys, values = cache[0][:, 0], cache[1][:, 0]
        out = torch.empty_like(q)
        for r in range(len(self.qo) - 1):
            rows = q[self.qo[r]:self.qo[r + 1]].float()
            idx = self.idx[self.kv[r]:self.kv[r + 1]]
            n, s = len(idx), len(rows)
            k = keys[idx].float().repeat_interleave(self.heads // self.kv_heads, dim=1)
            v = values[idx].float().repeat_interleave(self.heads // self.kv_heads, dim=1)
            keep = torch.ones(s, n, dtype=torch.bool)
            if self.window_left >= 0:  # key index >= the query's index in the kv sequence - window_left
                query_at = torch.arange(s) + (n - s)
                keep &= torch.arange(n)[None] >= query_at[:, None] - self.window_left
            scores = torch.einsum("shd,nhd->hsn", rows, k) * self.scale
            scores = scores.masked_fill(~keep[None], float("-inf"))
            out[self.qo[r]:self.qo[r + 1]] = torch.einsum("hsn,nhd->shd", torch.softmax(scores, dim=-1), v).to(q.dtype)
        return out


def immediate(pool, body, warmup=None, rounds=2):
    """graph_set.capture without a GPU: the body runs once (allocating the outputs), a replay runs it again."""
    body()
    return SimpleNamespace(replay=body)


def graphs_for(proposer, sizes=None):
    g = DmtpGraphs(proposer, sizes=sizes, wrapper_factory=RefWrapper, capture=immediate, workspace=torch.empty(1, dtype=torch.uint8))
    g.capture()
    return g


def tiny_proposer(window=9, cache_dtype=torch.float32, max_context=512, seed=0):
    cfg = tiny_config(window)
    model = dd.DmtpDraftModel(cfg, tiny_weights(cfg, seed), Target(), max_context=max_context)
    head = Head(2000)
    return DmtpProposer(model, head, ProposerContext(CPU, MAX_BATCH, max_context), k=7, cache_dtype=cache_dtype)


def fill(proposer, lengths, seed=3):
    """Requests with random committed target features, written into the proposer's caches the way an accepted batch is."""
    g = torch.Generator().manual_seed(seed)
    requests, states = [], []
    model = proposer.model
    for n in lengths:
        req = SimpleNamespace(proposer_state=None, committed_len=n, pages=(torch.randperm(1900, generator=g)[:n] + 3).to(torch.int32))
        state = proposer._state(req)
        taps = {i: torch.randn(n, H, generator=g) for i in model.features}
        hidden = model.project_features(taps, torch.randn(n, H, generator=g))
        proposer._write(req, state, 0, hidden)
        requests.append(req)
        states.append(state)
    return requests, states


def inputs_for(proposer, lengths, seed=9):
    g = torch.Generator().manual_seed(seed)
    anchors, t1 = (torch.randint(0, 40, (len(lengths),), generator=g) for _ in range(2))
    ids = proposer.model.block_ids(anchors, t1)
    positions = torch.tensor(lengths)[:, None] + torch.arange(dd.BLOCK)
    return ids, positions, torch.randn(len(lengths), H, generator=g)


def reference(proposer, requests, states, ids, positions, h_mtp):
    block = proposer.model.forward(ids, positions, h_mtp, proposer._context(requests, states, positions))
    return proposer.model.selector(block[:, 1:1 + dd.TAIL], ids[:, 1])


@pytest.mark.parametrize("lengths", [[1], [3, 9], [20, 5, 1], [14, 6, 7, 33]])
def test_the_paged_block_matches_the_reference_for_every_padding(lengths):
    proposer = tiny_proposer()
    requests, states = fill(proposer, lengths)
    ids, positions, h_mtp = inputs_for(proposer, lengths)
    want_candidates, want_scores = reference(proposer, requests, states, ids, positions, h_mtp)
    graphs = graphs_for(proposer)
    assert len(lengths) in graphs.sizes or max(graphs.sizes) > len(lengths)
    candidates, scores = graphs.run(ids, positions, h_mtp, *proposer._paged_rows(requests, states))
    assert candidates.shape == want_candidates.shape and scores.shape == want_scores.shape
    assert (candidates == want_candidates).all()
    torch.testing.assert_close(scores, want_scores, rtol=1e-4, atol=1e-4)


def test_padded_requests_do_not_change_the_real_ones_and_replays_repeat():
    proposer = tiny_proposer()
    lengths = [14, 6, 7]  # three requests: a bucket of four pads one
    requests, states = fill(proposer, lengths)
    ids, positions, h_mtp = inputs_for(proposer, lengths)
    rows = proposer._paged_rows(requests, states)
    padded = graphs_for(proposer, sizes=(4,)).run(ids, positions, h_mtp, *rows)
    first = tuple(t.clone() for t in padded)
    exact = graphs_for(proposer, sizes=(3,)).run(ids, positions, h_mtp, *rows)
    again = graphs_for(proposer, sizes=(4,)).run(ids, positions, h_mtp, *rows)
    for a, b, c in zip(first, exact, again):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a, c, rtol=1e-5, atol=1e-5)


def test_the_window_is_query_relative_in_the_paged_path():
    """A ring that has wrapped (context >> window) and the 2049-key boundary: the paged sliding layers see exactly the keys
    the reference's `q_pos - p <= window` keeps, for every one of the block's eight queries."""
    for window in (7, 8, 9, 13):
        proposer = tiny_proposer(window=window)
        lengths = [window, window + 1, 3 * window + 2]
        requests, states = fill(proposer, lengths, seed=window)
        ids, positions, h_mtp = inputs_for(proposer, lengths)
        want = reference(proposer, requests, states, ids, positions, h_mtp)
        got = graphs_for(proposer).run(ids, positions, h_mtp, *proposer._paged_rows(requests, states))
        torch.testing.assert_close(got[1], want[1], rtol=1e-4, atol=1e-4)


def test_the_histories_are_in_position_order_ring_first_and_block_rows_last():
    proposer = tiny_proposer()
    requests, states = fill(proposer, [20, 4])
    histories, rows = proposer._paged_rows(requests, states)
    for r, (req, state) in enumerate(zip(requests, states)):
        end, base = state.end, state.slot * proposer.pitch
        sliding = histories["sliding"][r].tolist()
        w = proposer.window
        assert sliding[:-dd.BLOCK] == [base + p % w for p in range(max(0, end - w), end)]  # the last `window`, oldest first
        assert sliding[-dd.BLOCK:] == [base + w + j for j in range(dd.BLOCK)]
        full = histories["full"][r].tolist()
        assert full[:-dd.BLOCK] == req.pages.tolist() and len(full) == end + dd.BLOCK
        assert full[-dd.BLOCK:] == [proposer.pool_rows + state.slot * dd.BLOCK + j for j in range(dd.BLOCK)]
        assert rows["sliding"][r * 8:(r + 1) * 8].tolist() == sliding[-dd.BLOCK:]
        assert rows["full"][r * 8:(r + 1) * 8].tolist() == full[-dd.BLOCK:]


def test_scratch_rows_are_distinct_apart_from_every_slot_and_inside_the_caches():
    proposer = tiny_proposer()
    pad = proposer.pad_rows(MAX_BATCH)
    slot_rows = {k: set() for k in pad}
    for slot in range(1, MAX_BATCH + 1):
        slot_rows["sliding"] |= set(range(slot * proposer.pitch, (slot + 1) * proposer.pitch))
        slot_rows["full"] |= set(range(proposer.pool_rows + slot * dd.BLOCK, proposer.pool_rows + (slot + 1) * dd.BLOCK))
    for kind, rows in pad.items():
        values = rows.tolist()
        assert len(set(values)) == len(values) == MAX_BATCH * dd.BLOCK, "two padded requests would write one row"
        assert not set(values) & slot_rows[kind]
        layer = proposer.sliding[0] if kind == "sliding" else proposer.full[0]
        assert max(values) < proposer.caches[layer][0].shape[0]
    with pytest.raises(ValueError):
        proposer.pad_rows(MAX_BATCH + 1)


def test_a_depth_below_seven_and_depth_one_through_the_graph_path_match_the_eager_path():
    for depth in (1, 3, 7):
        proposer = tiny_proposer()
        lengths = [9, 4]
        requests, states = fill(proposer, lengths)
        for req in requests:
            req.output_ids = [5]
            req.context_len = req.committed_len + 1
        ids, positions, h_mtp = inputs_for(proposer, lengths)
        proposer.mtp = SimpleNamespace(first_step=lambda reqs, pages, inp, graphs=False: (h_mtp, ids[:, 1]), requirements=proposer.mtp.requirements)
        proposer.head = SimpleNamespace(head_input=lambda x: x)
        inputs = SimpleNamespace(tokens=ids[:, 0], positions=positions[:, 0])
        eager = proposer.propose(requests, None, inputs, graphs=False, depth=depth).tokens
        proposer.graphs = graphs_for(proposer)
        paged = proposer.propose(requests, None, inputs, graphs=True, depth=depth).tokens
        assert paged.shape == (2, depth) and (paged == eager).all()


@pytest.mark.parametrize("k", [7, 4])
@pytest.mark.parametrize("concurrent", [1, 4])
def test_serving_through_the_graph_path_leaves_the_output_exactly_the_continuation(k, concurrent):
    class GraphDmtp(RecordingDmtp):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.graphs = graphs_for(self)  # the stub MTP head has no graphs: its first step stays eager

        def propose(self, requests, pages, inputs, **kw):
            return super().propose(requests, pages, inputs, **{**kw, "graphs": True})

    h = harness(k=k, proposer_class=GraphDmtp, window=9)
    RecordingDmtp.checked = 0
    reqs = [h.sched.submit(p, SamplingParams(max_new_tokens=120, ignore_eos=True)) for p in prompts("graphs", concurrent, (9, 17, 40))]
    h.sched.run_until_idle()
    for req in reqs:
        assert req.output_ids == expected_output(req.prompt_ids, 120), "the graph path changed the greedy output"
        assert req.spec_rounds > 0
    counts = h.proposer.counts
    assert counts and max(counts) <= k + 1
    assert RecordingDmtp.checked >= sum(len(r.prompt_ids) + 119 for r in reqs)
    assert sorted(h.proposer.free_slots) == list(range(1, MAX_BATCH + 1))
