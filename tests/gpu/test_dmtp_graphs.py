# SPDX-License-Identifier: Apache-2.0
"""DMTP's block graphs on the GPU: FlashInfer's paged prefill over the drafter's caches against the reference attention, and a
captured graph against the same kernels run without capture. Uses the published checkpoint (`DMTP_WEIGHTS`, else the test
cache's snapshot) with a stand-in target (random embedding rows and vocabulary head): the drafter only reads those.

The attention is compared op for op, on random bf16 queries and K/V: the whole block is not compared with a float32 reference
here, because with random inputs the block is chaotic (tools/dmtp_l1_parity.py: rounding the inputs to bf16 moves its output
by 0.7-1.0), which says nothing about a kernel."""
import os
from pathlib import Path

import pytest
import torch

from hibana.engine.contracts import ProposerContext
from hibana.model import dmtp_draft as dd
from hibana.proposers.dmtp import DmtpProposer
from hibana.proposers.dmtp_graphs import KINDS, DmtpGraphs
from tests.unit.test_dmtp_proposer import Head

CUDA = torch.device("cuda")
MAX_BATCH, MAX_CONTEXT = 4, 8192


def _snapshot():
    if os.environ.get("DMTP_WEIGHTS"):
        return Path(os.environ["DMTP_WEIGHTS"])
    cache = os.environ.get("HIBANA_HF_CACHE")
    found = sorted(Path(cache).glob("hub/models--Piggy12--Qwen4-35B-A3B-dmtp/snapshots/*")) if cache else []
    return found[0] if found else None


SNAPSHOT = _snapshot()
pytestmark = pytest.mark.skipif(SNAPSHOT is None or not (SNAPSHOT / "model.safetensors").is_file(),
                                reason="the published DMTP checkpoint is not in the cache (DMTP_WEIGHTS or HIBANA_HF_CACHE)")


class Target:
    device = CUDA

    def __init__(self, hidden=2048, rows=8192, mask=248280):
        g = torch.Generator(device=CUDA).manual_seed(3)
        self.embed = torch.empty(mask + 8, hidden, dtype=torch.bfloat16, device=CUDA)
        for lo, hi in ((0, rows), (mask, mask + 8)):
            self.embed[lo:hi] = (torch.randn(hi - lo, hidden, generator=g, device=CUDA) * 0.02).bfloat16()
        self.head = (torch.randn(rows, hidden, generator=g, device=CUDA) * 0.05).bfloat16()

    def head_logits(self, x):
        return x @ self.head.T


@pytest.fixture(scope="module")
def proposer():
    model = dd.DmtpDraftModel.load(SNAPSHOT, Target(), MAX_CONTEXT, device=CUDA)
    head = Head(MAX_CONTEXT + 64)
    head.draft_head = model.draft_head
    p = DmtpProposer(model, head, ProposerContext(CUDA, MAX_BATCH, MAX_CONTEXT), k=7)
    return p


def make_requests(proposer, lengths, seed=1):
    """Requests whose context K/V are random bf16 rows (every layer), at the ring rows and the target page ids."""
    g = torch.Generator(device=CUDA).manual_seed(seed)
    requests, states = [], []
    for n in lengths:
        pages = (torch.randperm(MAX_CONTEXT, generator=g, device=CUDA)[:n] + 1).to(torch.int32)
        req = type("Req", (), {})()
        req.proposer_state, req.committed_len, req.pages = None, n, pages
        state = proposer._state(req)
        positions = torch.arange(n, device=CUDA)
        ring = state.slot * proposer.pitch + positions % proposer.window
        keep = positions >= n - proposer.window
        for layer, (keys, values) in proposer.caches.items():
            k = torch.randn(n, proposer.model.kv_heads, proposer.model.head_dim, generator=g, device=CUDA).bfloat16()
            v = torch.randn(n, proposer.model.kv_heads, proposer.model.head_dim, generator=g, device=CUDA).bfloat16()
            if layer in proposer.sliding:
                keys[ring[keep]], values[ring[keep]] = k[keep], v[keep]
            else:
                keys[pages.long()], values[pages.long()] = k, v
        state.end = n
        requests.append(req)
        states.append(state)
    return requests, states


def release(proposer, requests):
    for req in requests:
        proposer.free_slots.append(req.proposer_state.slot)


@pytest.mark.parametrize("lengths", [[1, 100, 2047, 2048], [2049, 3000, 5000, 8000]])
def test_flashinfer_attention_matches_the_reference_around_the_window(proposer, lengths):
    model, dc = proposer.model, proposer.model.dc
    requests, states = make_requests(proposer, lengths)
    graphs = DmtpGraphs(proposer, sizes=(len(lengths),))
    b = len(lengths)
    st = graphs._static(b)
    histories, rows = proposer._paged_rows(requests, states)
    for kind in KINDS:
        st["rows"][kind].copy_(rows[kind])
    graphs._plan(st, histories)
    g = torch.Generator(device=CUDA).manual_seed(5)
    positions = torch.tensor(lengths, device=CUDA)[:, None] + torch.arange(dd.BLOCK, device=CUDA)
    ctx = proposer._context(requests, states, positions)  # gathered before the block's rows are written
    for layer in (0, 3, 4):  # sliding, sliding, full
        q = torch.randn(b * 8, dc.heads, model.head_dim, generator=g, device=CUDA).bfloat16()
        k = torch.randn(b * 8, model.kv_heads, model.head_dim, generator=g, device=CUDA).bfloat16()
        v = torch.randn(b * 8, model.kv_heads, model.head_dim, generator=g, device=CUDA).bfloat16()
        got = graphs.attend(st, layer, q, k, v).float()
        for r in range(b):
            rows_r = slice(r * 8, (r + 1) * 8)
            kc, vc, pc = ctx[r][layer]
            want = dd.attend(q[rows_r], kc, vc, pc, k[rows_r], v[rows_r], positions[r], None if dc.full(layer) else dc.window)
            torch.testing.assert_close(got[r].reshape(8, dc.heads, model.head_dim), want.float(), rtol=3e-2, atol=3e-2,
                                       msg=lambda m: f"layer {layer} request {r} (context {lengths[r]}): {m}")
    release(proposer, requests)


def test_a_captured_block_graph_replays_what_the_same_kernels_compute_uncaptured(proposer):
    lengths = [37, 2500, 6000]  # three requests: a bucket of four pads one
    requests, states = make_requests(proposer, lengths, seed=2)
    graphs = DmtpGraphs(proposer, sizes=(4,))
    graphs.capture()
    g = torch.Generator(device=CUDA).manual_seed(9)
    anchors, t1 = (torch.randint(0, 8192, (len(lengths),), generator=g, device=CUDA) for _ in range(2))
    ids = proposer.model.block_ids(anchors, t1)
    positions = torch.tensor(lengths, device=CUDA)[:, None] + torch.arange(dd.BLOCK, device=CUDA)
    h_mtp = torch.randn(len(lengths), proposer.model.hidden, generator=g, device=CUDA).bfloat16()
    histories, rows = proposer._paged_rows(requests, states)
    candidates, scores = graphs.run(ids, positions, h_mtp, histories, rows)
    replayed = candidates.clone(), scores.clone()
    # the same body without capture, over the same static buffers (planned again by `run`'s inputs already in place)
    st = graphs.static[4]
    candidates2, scores2 = graphs._block(st)
    torch.cuda.synchronize()
    assert (replayed[0] == candidates2[:3]).all()
    torch.testing.assert_close(replayed[1], scores2[:3], rtol=0, atol=0)
    # and a second replay with new inputs is a function of them alone
    again = graphs.run(ids, positions, h_mtp, histories, rows)
    assert (again[0] == replayed[0]).all()
    torch.testing.assert_close(again[1], replayed[1], rtol=0, atol=0)
    release(proposer, requests)
