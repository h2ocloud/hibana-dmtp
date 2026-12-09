# SPDX-License-Identifier: Apache-2.0
"""DMTP through Hibana's own Scheduler, Executor, StateManager, RadixCache, StatePool, KvPool allocator, SpecDecoder and
MtpProposer / DmtpProposer; only the models are stubs.

The target is an exact recurrence per state slot, s = (31 s + token) mod 97; the row of a token is (s after it, position),
and the target's next token is f(s, position): the output is a deterministic function of the prompt, so any drafter,
whatever it drafts, must leave exactly that output (the L1 identity test). The MTP head's input is (token, the row that
predicted it): it computes the state after the token, so its draft T1 is the true next token, but wrong at positions
divisible by 5 (a rejected T1). The block drafter's weights are random and its block forward runs for real; what the
oracle replaces is the candidate selector, which proposes the true continuation up to an injected error slot, so rounds
accept every count from 1 to 8. After each request the drafter's stored context K/V are compared with the reference
(features of every committed position -> `context_kv`), for the sliding ring and the full-attention pool."""
import random
from types import SimpleNamespace

import pytest
import torch

from hibana.cache.kv_pool import KvPool
from hibana.cache.request_state import StateManager
from hibana.cache.radix import RadixCache
from hibana.cache.state_pool import StatePool
from hibana.engine.contracts import ProposerContext
from hibana.engine.executor import Executor
from hibana.engine.sampler import Sampler, SamplingParams
from hibana.engine.scheduler import Scheduler, SchedulerConfig
from hibana.model import dmtp_draft as dd
from hibana.proposers.draft_head import TargetHead
from hibana.proposers.dmtp import DmtpProposer, DmtpState
from hibana.target import FLASHNEXT
from tests.unit.test_dmtp_draft import H, MASK, VOCAB, Target as DraftTarget, tiny_config, tiny_weights
from tests.unit.test_resume_under_slot_pressure import STATE, HostKvPool

CPU = torch.device("cpu")
LAYERS = (0, 3, 6, 9)  # the tiny drafter's feature taps
FEATURE_SIZE = H


def f(s, pos):
    return 1 + (s * 13 + pos * 7) % 100  # the target's next token after a row (s, pos)


def step(s, token):
    return (s * 31 + token) % 97


def recurrence(ids, s=0):
    for t in ids:
        s = step(s, t)
    return s


def true_continuation(seq, n):
    s, pos, out = recurrence(seq), len(seq) - 1, []
    for _ in range(n):
        t = f(s, pos)
        out.append(t)
        s, pos = step(s, t), pos + 1
    return out


def expected_output(prompt, n):
    return true_continuation(prompt, n)


def row_features(kind, s, pos):
    """A deterministic feature row [H] of the target's row (s, pos) at tap `kind` (a layer index, or -1 for the final mixer)."""
    base = torch.arange(H, dtype=torch.float32)
    return torch.sin(base * (kind + 3) * 0.37 + s * 0.11 + pos * 0.013)


def norm_row(s, pos):
    row = torch.zeros(H)
    row[0], row[1] = float(s), float(pos)
    return row


class StubTarget:
    """The executor's model: the recurrence per slot (as tests/unit/test_resume_under_slot_pressure.Target), plus the rows
    a drafter asks for: `norm` carries (s, position); `features` each requested layer's row."""

    def __init__(self, pool):
        self.pool = pool

    def state(self, slot):
        return int(self.pool.ssm_all[0, slot].reshape(-1)[0].item())

    def set_state(self, slot, s):
        self.pool.ssm_all[0, slot] = s
        self.pool.conv_all[0, slot] = s

    def forward(self, ids, ctx):
        ids, positions = ids.tolist(), ctx.positions.tolist()
        if ctx.mode == "decode":
            groups = [(i, i + 1, slot) for i, slot in enumerate(ctx.slots.tolist())]
        elif ctx.cu_seqlens is not None:
            cu = ctx.cu_seqlens.tolist()
            groups = [(cu[i], cu[i + 1], slot) for i, slot in enumerate(ctx.seq_slots.tolist())]
        else:
            groups = [(0, len(ids), ctx.slot)]
        snapshots = {}
        if ctx.mode == "prefill":
            seqs = ctx.checkpoint_seqs or [0] * len(ctx.checkpoint_positions)
            snapshots = {(g, p): slot for g, p, slot in zip(seqs, ctx.checkpoint_positions, ctx.checkpoint_slots)}
        rows = []
        for g, (lo, hi, slot) in enumerate(groups):
            s = self.state(slot)
            for i in range(lo, hi):
                s = step(s, ids[i])
                if ctx.mode == "verify":
                    ctx.inter_ssm[0][g, i - lo] = s
                    ctx.verify_conv_windows[0][g, i - lo] = s
                elif (snap := snapshots.get((g, positions[i] + 1))) is not None:
                    self.set_state(snap, s)
                rows.append((s, positions[i]))
            if ctx.mode != "verify":
                self.set_state(slot, s)
        out = {"norm": torch.stack([norm_row(s, p) for s, p in rows])}
        wanted = getattr(ctx.feature_request, "layers", ())
        if wanted:
            out["features"] = {lid: torch.stack([row_features(lid, s, p) for s, p in rows]) for lid in wanted}
        return out

    @staticmethod
    def logits(hidden):
        out = torch.zeros((len(hidden), 128))
        for i, row in enumerate(hidden):
            out[i, f(int(row[0]), int(row[1]))] = 10
        return out

    mixer = SimpleNamespace(mix=lambda norm: (torch.stack([row_features(-1, int(r[0]), int(r[1])) for r in norm]), None))


class Head:
    """The MTP layer: its output is the state after its input token; its T1 is the true next token except where the row's
    position is divisible by 5. KV writes are not checked here (tests/unit/test_resume_under_slot_pressure.py does)."""
    bytes = 0
    target = FLASHNEXT

    def __init__(self, pages):
        self.kv = SimpleNamespace(num_pages=pages, padding_rows=0, padding_pages=torch.zeros(0, dtype=torch.int32))
        self.draft_head = TargetHead(head_logits)

    def write_kv(self, tokens, hidden, positions, pages):
        pass

    def forward(self, tokens, hidden, positions, pages, qo_lens, kv_pages):
        out = torch.zeros_like(hidden)
        for i, (t, h) in enumerate(zip(tokens.tolist(), hidden)):
            out[i, 0], out[i, 1] = float(step(int(h[0]), t)), float(h[1]) + 1
        return out

    @staticmethod
    def head_input(hidden):
        return hidden


def head_logits(hidden):
    out = torch.zeros((len(hidden), 128))
    for i, row in enumerate(hidden):
        s, pos = int(row[0]), int(row[1])
        out[i, (f(s, pos) % 100) + 1 if pos % 5 == 0 else f(s, pos)] = 10
    return out


class OracleDraft(dd.DmtpDraftModel):
    """The real block forward; the selector proposes the true continuation of each request up to an injected error slot."""
    requests = ()
    rng = random.Random(1)
    errors = None

    def selector(self, rows, t1):
        b, k = rows.shape[0], self.dc.top_k  # a graph's bucket can pad the batch past the requests
        candidates = torch.zeros((b, dd.TAIL, k), dtype=torch.int64)
        errors = []
        for r, req in enumerate(self.requests):
            seq = req.prompt_ids + req.output_ids
            truth = true_continuation(seq, 1 + dd.TAIL)[1:]
            error = self.rng.randrange(0, dd.TAIL + 1)  # slots < error are right; error == TAIL: all right
            errors.append(error)
            for j in range(dd.TAIL):
                wrong = 1 + (truth[j] % 100)  # a token the target does not emit here
                candidates[r, j] = torch.arange(k) + 20
                candidates[r, j, 0] = wrong if j == error else truth[j]
                candidates[r, j, 1] = truth[j] if j == error else wrong
        self.errors = errors
        scores = torch.zeros((b, dd.TAIL, k, k))
        scores[..., 0] = 1.0  # candidate 0 wins whatever the predecessor
        return candidates, scores


class RecordingDmtp(DmtpProposer):
    checked = 0

    def propose(self, requests, pages, inputs, **kw):
        self.model.requests = requests
        return super().propose(requests, pages, inputs, **kw)

    def _write_many(self, requests, states, starts, hiddens):
        self.page_log = getattr(self, "page_log", {})
        for req in requests:
            self.page_log[id(req)] = req.pages.clone()  # released before the drafter's release
        return super()._write_many(requests, states, starts, hiddens)

    def accepted_batch(self, requests, emitted, features):
        self.counts = getattr(self, "counts", [])
        self.counts += [len(e) for e in emitted]
        return super().accepted_batch(requests, emitted, features)

    def release(self, req):
        state = req.proposer_state
        if isinstance(state, DmtpState) and state.valid and req.committed_len:
            self.check(req, state)
        super().release(req)

    def check(self, req, state):
        """The stored context K/V of every committed row against the reference computed from the target's rows."""
        seq = (req.prompt_ids + req.output_ids)[:state.end]
        assert state.end == req.committed_len == len(seq)
        s, rows = 0, []
        for p, t in enumerate(seq):
            s = step(s, t)
            rows.append((s, p))
        features = {lid: torch.stack([row_features(lid, s, p) for s, p in rows]) for lid in self.model.features}
        norm = torch.stack([row_features(-1, s, p) for s, p in rows])
        hidden = self.model.project_features(features, norm)
        kv = self.model.context_kv(hidden, torch.arange(state.end))
        low = max(0, state.end - self.window)
        for layer, (k, v) in enumerate(kv):
            if layer in self.sliding:
                at = state.slot * self.pitch + torch.arange(low, state.end) % self.window
                got = (self.caches[layer][0][at], self.caches[layer][1][at])
                want = (k[low:], v[low:])
            else:
                at = self.page_log[id(req)][:state.end].long()
                got = (self.caches[layer][0][at], self.caches[layer][1][at])
                want = (k, v)
            for a, b in zip(got, want):
                torch.testing.assert_close(a.float(), b, rtol=2e-2, atol=2e-2)
        RecordingDmtp.checked += state.end


class DraftSide(DraftTarget):
    """The drafter's view of the target: embeddings, vocabulary head and the final hyper-connection mixer."""
    mixer = StubTarget.mixer

    def __init__(self):
        super().__init__()
        self.embed = torch.randn(5200, H, generator=torch.Generator().manual_seed(2)) * 0.5  # prompts draw ids below 5000

    def head_logits(self, x):
        return head_logits(x)


def make_draft(window=6):
    cfg = tiny_config(window=window)
    cfg["dflash_config"]["target_layer_ids"] = [*LAYERS, 11]
    return OracleDraft(cfg, tiny_weights(cfg, seed=4), DraftSide(), max_context=4096)


def harness(slots=12, max_batch=4, pages=20_000, k=7, proposer_class=None, window=6):
    head = Head(pages)
    ex = Executor.__new__(Executor)
    ex.target, ex.device, ex.max_context, ex.max_batch = FLASHNEXT, CPU, 4096, max_batch
    ex.kv_pool = HostKvPool(pages, lambda ids: None)
    ex.state_pool = StatePool(slots, CPU, target=STATE)
    ex.state = StateManager(ex.kv_pool, ex.state_pool, RadixCache(ex.kv_pool, ex.state_pool, CPU))
    ex.sampler = Sampler(CPU)
    ex.spec, ex.graphs, ex.use_graphs = None, None, False
    ex._paged_prefill = ex._decode_wrapper = SimpleNamespace(plan=lambda *a, **kw: None)
    ex.model = StubTarget(ex.state_pool)
    proposer = (proposer_class or RecordingDmtp)(make_draft(window), head, ProposerContext(CPU, max_batch, ex.max_context), k=k)
    ex.set_proposer(proposer)
    sched = Scheduler(ex, SchedulerConfig(max_running=max_batch, chunk_size=4096, prefill_budget=4096, solo_chunk_size=8192))
    return SimpleNamespace(ex=ex, proposer=proposer, sched=sched)


def prompts(seed, n, lengths):
    rng = random.Random(seed)
    return [[rng.randrange(101, 5000) for _ in range(rng.choice(lengths))] for _ in range(n)]


@pytest.mark.parametrize("k", [7, 4, 1])
@pytest.mark.parametrize("concurrent", [1, 4])
def test_output_is_identical_to_the_exact_continuation_and_the_context_store_is_exact(k, concurrent):
    h = harness(k=k)
    RecordingDmtp.checked = 0
    reqs = [h.sched.submit(p, SamplingParams(max_new_tokens=150, ignore_eos=True)) for p in prompts("dmtp", concurrent, (9, 17, 40))]
    h.sched.run_until_idle()
    for req in reqs:
        assert req.output_ids == expected_output(req.prompt_ids, 150), "a drafter changed the greedy output"
        assert req.spec_rounds > 0, "the request was never drafted"
    counts = getattr(h.proposer, "counts", [])
    assert counts and max(counts) <= k + 1
    if k == 7 and concurrent == 4:
        assert set(range(1, 9)) <= set(counts), f"every accepted count 1..8 should occur: {sorted(set(counts))}"
    assert RecordingDmtp.checked >= sum(len(r.prompt_ids) + 149 for r in reqs)
    assert not h.ex.state.requests and not h.sched.running
    assert sorted(h.proposer.free_slots) == list(range(1, h.proposer.context.max_batch + 1)), "a draft slot leaked"


def test_a_prompt_resumed_from_the_prefix_cache_is_not_drafted_and_its_output_is_unchanged():
    h = harness()
    prompt = prompts("resume", 1, (700,))[0]
    first = h.sched.submit(prompt, SamplingParams(max_new_tokens=20, ignore_eos=True))
    h.sched.run_until_idle()
    assert first.output_ids == expected_output(prompt, 20) and first.spec_rounds > 0
    # the same conversation continues: its prefix is cached, so the drafter has no features for it and does not draft
    follow = prompt + first.output_ids[:-1] + list(range(123, 163))
    second = h.sched.submit(follow, SamplingParams(max_new_tokens=20, ignore_eos=True))
    h.sched.run_until_idle()
    assert second.prefix_len > 0, "precondition: the prompt resumed from the cache"
    assert second.output_ids == expected_output(follow, 20)
    assert h.proposer.cache_fallbacks == 1 and second.spec_rounds == 0
    assert sorted(h.proposer.free_slots) == list(range(1, h.proposer.context.max_batch + 1))
