"""The DFlash2 adapter with bounded context KV and feature restoration.

Target pages and recurrent state remain owned by StateManager. This adapter
owns a fixed-size draft ring per active request. Cached projected features
are bound to recurrent-slot lifetime when installed in a cached executor.
Radix entries contain identity-keyed handles only.

With HIBANA_DRAFT_PAGES a request past the draft's window drafts on the 64-token pages its target attends to most and
its latest tokens (`_page_histories`). The draft's K/V then lives in one paged pool instead of the rings
(proposers/draft_pages.py, `PagedKV`): a request's newest tokens in blocks of its own, the picked pages read back from
the SSD, which holds every page, and each draft reads the rows its request lists. The keys are kept without RoPE, the attention
rotating each at the position it reads it at, so a page is read in place wherever a pick puts it.
"""
import struct
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from hibana.target import DEFAULT_TARGET
from hibana.engine.contracts import Capabilities, FeatureRequest, ProposerRequirements
from hibana.engine.rejection import Proposal, sample_lattice


class FeatureCache:
    """Independent LRU reference for standalone adapters and benchmark controls."""
    def __init__(self, capacity):
        self.capacity, self.bytes, self.serial = capacity, 0, 0
        self.entries = OrderedDict()

    def put(self, start, end, features, *, slot=None):
        size = features.numel() * features.element_size()
        if size > self.capacity:
            return None
        while self.entries and self.bytes + size > self.capacity:
            _, (_, _, old) = self.entries.popitem(last=False)
            self.bytes -= old.numel() * old.element_size()
        self.serial += 1
        self.entries[self.serial] = (start, end, features.clone())
        self.bytes += size
        return self.serial

    def get(self, handle):
        value = self.entries.get(handle)
        if value is not None:
            self.entries.move_to_end(handle)
        return value


class CheckpointFeatureCache(FeatureCache):
    """Feature handles share the lifetime of their target recurrent slot.

    No independent eviction: each usable slot can retain one window. Freeing
    or recycling the target slot invalidates its handle, including duplicate
    radix insertion, cancellation, snapshot eviction and flush.
    """
    def __init__(self, pool, window_bytes):
        super().__init__((pool.num_slots - 1) * window_bytes)
        self.pool, self.window_bytes, self.slots = pool, window_bytes, {}
        pool.on_free.append(self.drop_slot)

    def drop_slot(self, slot):
        handle = self.slots.pop(slot, None)
        value = self.entries.pop(handle, None)
        if value is not None:
            self.bytes -= value[2].numel() * value[2].element_size()

    def put(self, start, end, features, *, slot=None):
        if not self.pool.is_allocated(slot):
            raise ValueError('features require an owned recurrent slot')
        size = features.numel() * features.element_size()
        if size > self.window_bytes:
            raise ValueError('checkpoint features exceed the reserved window')
        value = features.clone()
        self.drop_slot(slot)
        self.serial += 1
        self.entries[self.serial] = (start, end, value)
        self.slots[slot] = self.serial
        self.bytes += size
        assert self.bytes <= self.capacity
        return self.serial


PAGE = 64  # tokens a far page (kernels.draft_scan.BLOCK, proposers.draft_pages.PAGE)


@dataclass
class DraftState:
    slot: int
    end: int = 0
    valid: bool = True
    pending: int | None = None
    # far pages (HIBANA_DRAFT_PAGES)
    low: int = 0  # the request's draft K/V starts at position `low` (a resumed request: its restored window's)
    blocks: dict = field(default_factory=dict)  # page number -> the pool block with the request's own K/V of it (its newest pages)
    kept: dict = field(default_factory=dict)  # those of `blocks` the store adopted: page number -> the Page, pinned for the request
    stored: list = field(default_factory=list)  # each whole page of the context so far: its draft_pages.Page, or None if not stored
    chain: bytes | None = None  # the page hash after `stored`
    have: np.ndarray | None = None  # which of `stored` can be read, as of `epoch` of the store
    epoch: int = -1
    qpos: list = field(default_factory=list)  # the position of the target query in each row of the slot's query ring (-1: none)
    held: tuple | None = None  # the pick the drafts read: (page numbers, tokens read of each, Pages), pinned in the pool
    wanted: tuple | None = None  # the next pick while its pages are read back, pinned too
    picked: int = -1  # the context length the last pick was made at (none since: the target has not run)
    early: bool = False  # this round's pick was already made during its verification forward
    pick_at: float = 0.0  # when that pick was made; `missing`: its pages that had to be read back
    verified_at: float = 0.0  # when the forward it was made in had finished (its rows were accepted)
    missing: list = field(default_factory=list)


def _tokens(req, start, end):
    """The context's token ids at start .. end - 1 (committed: the prompt, then the reply so far)."""
    n = len(req.prompt_ids)
    return req.prompt_ids[start:end] if end <= n else list(req.prompt_ids[start:n]) + req.output_ids[max(start - n, 0):end - n]


def _clip_pick(numbers, sizes, cut):
    """Trim a remembered pick's (page numbers, tokens read) to positions strictly before `cut`."""
    out_n, out_s = [], []
    for num, size in zip(numbers, sizes):
        keep = min(int(size), cut - int(num) * PAGE)
        if keep > 0:
            out_n.append(int(num))
            out_s.append(keep)
    return out_n, out_s


def full_layers(target):
    """The target's attention layers that read the whole context (Inkling: visits; its other layers are local)."""
    if target.family == 'inkling':
        from hibana.model.inkling import config as c
        return [visit for visit, (layer, _) in enumerate(c.VISITS) if layer not in c.LOCAL_LAYERS]
    return list(target.attention_layer_ids)


PAGE_TARGETS = ('qwen38', 'flashnext', 'inkling')  # targets that return their attention queries (FeatureRequest.queries)


def far_pages_unusable(draft_cfg, target, ssd_dir, cuda):
    """Why far pages cannot serve this draft and target, or None. HIBANA_DRAFT_PAGES unset turns them on where this is
    None and on one Spark (not run on two); HIBANA_DRAFT_PAGES=1 raises it."""
    layers = draft_cfg.get('layer_types') or []
    if not layers or any(t != 'sliding_attention' for t in layers):
        return 'a draft whose every layer is sliding-window attention'
    if (draft_cfg.get('rope_parameters') or {}).get('rope_type', 'default') != 'default':
        return 'a draft with default RoPE'  # the attention rotates the keys itself, at the plain RoPE frequencies (YaRN rescales them)
    if not cuda:
        return 'the GPU kernels'
    if target.family not in PAGE_TARGETS:
        return 'a target that returns its attention queries (FeatureRequest.queries): the 27B, Flash-Next or Inkling'
    from hibana.cache.ssd_store import memory_backed
    if (fs := memory_backed(ssd_dir)) is not None:
        return f'HIBANA_SSD_DIR on the NVMe ({ssd_dir} is on {fs})'
    return None


def far_pages(cfg, draft_cfg, target, cuda):
    """Whether this draft reads far pages: HIBANA_DRAFT_PAGES=1 or 0, or unset, where they apply on one Spark."""
    from hibana.distributed import get_tp_info
    if cfg.draft_pages is False:
        return False
    missing = far_pages_unusable(draft_cfg, target, cfg.ssd_dir, cuda)
    if cfg.draft_pages and missing:
        raise ValueError(f'HIBANA_DRAFT_PAGES needs {missing}')
    return missing is None and (bool(cfg.draft_pages) or get_tp_info().size == 1)


class ParallelProposer:
    final_norm = False  # the draft also reads the target's final norm rows (set from the model)
    pages = False  # HIBANA_DRAFT_PAGES: past its window a draft reads the pages the target attends to most
    store = kv_pool = None
    picks = None  # feature-window handle of a snapshot -> the pick of the request that left it: a resume reads it ahead
    page_drafts = window_drafts = 0  # drafts past the budget that read picked pages / still the window
    page_seconds = scan_seconds = 0.0  # the engine thread in `_page_histories`, and of that waiting for the scans
    early = False  # HIBANA_DRAFT_PICK_EARLY: picks are made during the verification forward
    early_picks = early_missed = 0  # picks made during a verification forward; forwards whose signal did not come
    early_seconds = 0.0  # the engine thread waiting for the pick layer and its scan, inside the forward's time
    early_timing = None  # per pick made during a forward: its phases (`pick_during_verify`, `_early_outcome`)
    early_hidden = early_late = early_with_reads = 0

    def __init__(self, model, context, k, name):
        import flashinfer
        from hibana.engine.config import current
        if not 1 <= k <= getattr(model, 'max_depth', 15):
            raise ValueError('draft depth exceeds the checkpoint trained block size')
        self.model, self.context, self.k, self.name = model, context, k, name
        self.final_norm = getattr(model, 'final_norm', False)
        self.feedback_graphs = None
        self._feedback_enabled = False
        self.window = model.window
        served = getattr(model.target, 'target', DEFAULT_TARGET)  # the draft's target model carries the serving target
        cfg = current()
        self.pages = far_pages(cfg, getattr(model, 'cfg', {}), served, context.device.type == 'cuda')
        if self.pages:
            self._configure_pages(cfg, served)
        # A slot is its history ring, then the noise rows of the deepest block (the anchor, which is the last committed
        # token, and k draft positions; a round at depth d writes and reads only the first d + 1).
        self.pitch = self.window + k + 1
        self.free_slots = list(range(context.max_batch, 0, -1))
        self.cache_identity = (served.model_revision, *served.draft_pin(name), model.features, 'projected-bf16-kv-v1', self.window,
                               getattr(model, 'source', None))
        device = context.device
        shape = ((context.max_batch + 1) * self.pitch, 1, model.kv_heads, model.head_dim)
        if self.pages:  # no rings: the drafted blocks' rows, then the page pool, in one (keys, values) pair a layer
            from hibana.proposers.draft_pages import STAGING, DraftPages, PagedKV, pool_pages
            page, own = (model.layers, 2, PAGE, model.kv_heads, model.head_dim), self.window // PAGE + 2
            size = 2 * int(np.prod(page))  # a page's bytes
            pool = int(cfg.draft_pool_gib * 2**30) or pool_pages(context.max_batch, own, self.pick_pages) * size
            if cfg.draft_pool_gib and pool // size < context.max_batch * own + self.pick_pages + STAGING:
                raise ValueError(f'HIBANA_DRAFT_POOL_GIB={cfg.draft_pool_gib} holds {pool // size} pages: {context.max_batch} '
                                 f'requests need {own} each of their own, a pick of {self.pick_pages} and {STAGING} more')
            try:
                self.store = DraftPages(cfg.ssd_dir, (self.cache_identity, 'keys-without-rope'), page, pool,
                                        int(cfg.draft_ssd_gib * 2**30), device, rows=PagedKV.head_rows(context.max_batch, k))
            except OSError as exc:
                if cfg.draft_pages:
                    raise
                warnings.warn(f'DFlash2 far pages off: {exc}')  # unset HIBANA_DRAFT_PAGES: the window, as before
                self.pages = self.early = False
        if self.pages:
            self.kv = PagedKV(self.store, context.max_batch, k, self.window, self.recent, device)
            self.caches = self.store.caches
        else:
            self.caches = [(torch.empty(shape, dtype=torch.bfloat16, device=device), torch.empty(shape, dtype=torch.bfloat16, device=device))
                           for _ in range(model.layers)]
        self.features = torch.empty((context.max_batch + 1, self.window, model.hidden), dtype=torch.bfloat16, device=device)
        self.feature_cache = FeatureCache(context.max_batch * self.window * model.hidden * 2)
        # FlashInfer's split-KV scratch for the draft's attention grows with the drafted rows: 161 MB at 64 requests x 7
        # rows over the feature window
        self.workspace = torch.empty(128 * 2**20 * max(1, -(-context.max_batch // 32)), dtype=torch.uint8, device=device)
        if self.pages:
            self.picks = OrderedDict()
            if self.early:
                self._arm_signal(served, device)
                from hibana.proposers.draft_pages import Timing
                self.early_timing = {name: Timing() for name in
                                     ('stamp_wait', 'scan', 'pick', 'forward_left', 'reads_done_after_pick')}
            self.tq = torch.zeros((context.max_batch + 1, self.nq, served.num_attention_heads, served.head_dim),
                                  dtype=torch.bfloat16, device=device)  # each slot's last target queries, a ring by position
        self.requirements = ProposerRequirements(name, FeatureRequest(final_norm=self.final_norm, layers=model.features,
                                                                      queries=self.pick_layer if self.pages else None),
                                                persistent_bytes=self.bytes, greedy_only=False, max_depth=getattr(model, 'max_depth', 15),
                                                capabilities=Capabilities(device_feedback=True, checkpoint_cache=True,
                                                                          stored_payload=True, short_drafts=True, scored_drafts=True))
        self.attention = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, 'NHD')
        from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
        self.planner = AttentionPlanner(AttentionGeometry(
            model.heads, model.kv_heads, model.head_dim, window_left=self.window - 1,
            rope_theta=model.cfg['rope_parameters']['rope_theta'] if self.pages else None))
        self.graphs = None
        self.cache_hits = self.cache_fallbacks = 0
        # the pinned draft's acceptance calibration (qwen38_config.DRAFT_CALIBRATION); the raw top probability for a
        # checkpoint served with --draft
        self.calibration = (1.0, 0.0, 0.0, 0.0)
        self.score_drafts = False  # set by a depth policy that reads `Proposal.acceptance` (engine/depth.RowBudget with packed graphs)

    def _configure_pages(self, cfg, served):
        self.budget, self.recent, self.nq = cfg.draft_budget or self.window - 1, cfg.draft_recent, cfg.draft_queries
        if not PAGE <= self.recent < self.budget <= self.window - 1:
            raise ValueError(f"HIBANA_DRAFT_BUDGET={self.budget} must hold HIBANA_DRAFT_RECENT={self.recent} (at least {PAGE}) and "
                             f"fit the draft's {self.window}-token window less one")
        self.pick_pages = -(-(self.budget - self.recent) // PAGE)  # the most a pick holds (its last one may be cut)
        full = full_layers(served)
        self.pick_layer = full[len(full) // 2] if cfg.draft_pick_layer < 0 else cfg.draft_pick_layer
        if self.pick_layer not in full:
            raise ValueError(f'HIBANA_DRAFT_PICK_LAYER must name a full-attention layer of the target: {full}')
        from hibana.distributed import get_tp_info
        # tensor-parallel ranks must draft alike: none may draft on while another's pages are still being read
        self.wait = cfg.draft_pages_wait or get_tp_info().size > 1
        # picking during the forward: on one rank (the ranks' scores are summed after the forward)
        self.early = cfg.draft_pick_early and get_tp_info().size == 1

    def bind_kv_pool(self, kv_pool):
        """The target's KV pool: far pages are ranked against its keys at `pick_layer`."""
        if kv_pool.page_size != 1:
            raise ValueError('HIBANA_DRAFT_PAGES needs a KV pool of one token a page')
        self.kv_pool = kv_pool
        self.key_format = 'nvfp4' if kv_pool.nvfp4 else 'bf16' if kv_pool.dtype == torch.bfloat16 else 'fp8'

    def bind_checkpoint_cache(self, pool):
        if self.feature_cache.entries:
            raise ValueError('bind checkpoint retention before serving requests')
        self.feature_cache = CheckpointFeatureCache(pool, self.window * self.model.hidden * 2)
        self.requirements = replace(self.requirements, persistent_bytes=self.bytes)

    @property
    def bytes(self):
        tensors = [self.features, *(t for pair in ([] if self.pages else self.caches) for t in pair)]  # the store holds them
        feedback_bytes = self.feedback_graphs.bytes if self.feedback_graphs is not None else 0
        pages = self.store.bytes + self.tq.numel() * 2 if self.pages else 0
        return (self.model.bytes + sum(t.numel() * t.element_size() for t in tensors)
                + self.feature_cache.capacity + self.workspace.numel() + feedback_bytes + pages)

    def _project(self, layers, norm):
        """The draft's context rows from the target's tapped rows (and its final norm, for a draft that taps it)."""
        return self.model.project_features(layers, norm) if self.final_norm else self.model.project_features(layers)

    def _state(self, req):
        if req.proposer_state is None:
            if not self.free_slots:
                raise RuntimeError('draft request capacity exceeded')
            req.proposer_state = DraftState(self.free_slots.pop(), qpos=[-1] * self.nq if self.pages else [])
            if self.pages:
                self.kv.active[req.proposer_state.slot] = req.proposer_state
        if not isinstance(req.proposer_state, DraftState):
            raise TypeError('foreign proposer state')
        return req.proposer_state

    def _unrotated(self, positions):
        """The positions the draft rotates its keys and queries at: with far pages none (position 0 is the identity),
        the attention rotates them where it reads them."""
        return torch.zeros_like(positions) if self.pages else positions

    def _write(self, state, start, hidden):
        if start != state.end:
            state.low = start  # what precedes `start` was never written for this request
        positions = torch.arange(start, start + len(hidden), device=self.context.device)
        ring = positions % self.window
        self.features[state.slot, ring] = hidden
        if self.pages:
            self.kv.ensure(state, start, start + len(hidden))
            rows = torch.from_numpy(self.kv.rows(state, start, start + len(hidden))).to(self.context.device)
        else:
            rows = state.slot * self.pitch + ring
        self.model.context_kv(hidden, self._unrotated(positions), self.caches, rows)
        state.end = start + len(hidden)

    def _save(self, req, snap):
        """Keep the feature window ending at `snap`'s position for it (a handle in `snap.auxiliary`, bound to its slot,
        so the window moves and dies with the slot): one of this prefill forward's snapshots (the request's private
        ones), or at release the reply end (the request's own slot)."""
        state = self._state(req)
        if snap is None or not state.valid or not req.cache_enabled or state.end != snap.position:
            return
        position = snap.position
        start = max(0, position - self.window)
        # A window already saved for this span and slot keeps its handle, so a
        # duplicate does not evict another snapshot's features.
        handle = snap.auxiliary.get(self.cache_identity)
        cached = self.feature_cache.get(handle)
        same_slot = (not isinstance(self.feature_cache, CheckpointFeatureCache)
                     or self.feature_cache.slots.get(snap.slot) == handle)
        if cached is not None and cached[:2] == (start, position) and same_slot:
            return
        ring = torch.arange(start, position, device=self.context.device) % self.window
        handle = self.feature_cache.put(start, position, self.features[state.slot, ring], slot=snap.slot)
        if handle is not None:
            snap.auxiliary[self.cache_identity] = handle
            pick = state.wanted or state.held
            if pick is not None:  # far pages: what a request resuming here reads ahead (`prefetch`)
                self._remember(handle, pick[0].tolist(), pick[1].tolist())
        else:
            snap.auxiliary.pop(self.cache_identity, None)

    def ingest_prefill(self, req, ids, start, result):
        state = self._state(req)
        if start and state.end == 0:
            # The snapshot the request resumed from: its lock keeps it (and its window) until this chunk is ingested.
            handle = req.match.snapshot.auxiliary.get(self.cache_identity) if req.match is not None else None
            cached = self.feature_cache.get(handle)
            if cached is not None and cached[1] == start:
                self._write(state, cached[0], cached[2])
                self.cache_hits += 1
            else:
                state.valid = False
                self.cache_fallbacks += 1
        end = start + len(ids)
        # Split at snapshot boundaries before the ring overwrites their history.
        bounds = sorted({p for p in req.private if start < p < end} | {end})
        projected = self._project(result['features'], result.get('norm'))
        offset = start
        for limit in bounds:
            # A long first prefill can exceed a sliding window. Only its last
            # window is needed at this boundary; absolute RoPE positions stay.
            left = max(offset, limit - self.window)
            if self.pages:  # every row's K/V, a few pages at a time: each piece's whole pages go to the store, and those
                left = offset   # behind the window give their blocks back, before the next piece takes its own
                while limit - left > 8 * PAGE:
                    self._write(state, left, projected[left - start:left + 8 * PAGE - start])
                    self._seal(req, state)
                    self.kv.trim(state)
                    left += 8 * PAGE
            self._write(state, left, projected[left - start:limit - start])
            if self.pages:
                self._seal(req, state)
                self.kv.trim(state)
                if limit == end and 'queries' in result['features']:
                    state.early = False
                    self._keep(state, result['features']['queries'], end)
                    if end == req.prefill_len and end > self.budget and state.valid:
                        # the prompt's last forward: pick now, so the pages are read back while the first token is
                        # sampled, and the snapshots here name them for a request that resumes from them
                        self.store.poll()
                        self._settle(state)
                        self._select([(req, state)])
                        if (pick := state.wanted or state.held) is not None:
                            for p in bounds:
                                if self.budget < p < end and p in req.private:
                                    handle = req.private[p].auxiliary.get(self.cache_identity)
                                    if handle is not None and handle not in self.picks:
                                        nums, szs = _clip_pick(pick[0], pick[1], p - self.recent)
                                        if nums:
                                            self._remember(handle, nums, szs)
            if limit in req.private:
                self._save(req, req.private[limit])
            offset = limit

    def start(self, req, token):
        state = self._state(req)
        state.pending = token

    def ready(self, req):
        state = req.proposer_state
        return isinstance(state, DraftState) and state.valid and state.pending is not None

    def auxiliary_codec(self):
        """Export/import of this adapter's cache auxiliary (a feature-cache
        handle) for the SSD tier: the projected feature window travels with
        the stored prefix so a restored request keeps speculating."""
        def export(handle):
            value = self.feature_cache.get(handle)  # (start, end, features on the device); the tier copies the tensor
            if value is None:
                return None
            pick = self.picks.get(handle) if self.pages else None  # far pages: the pick travels with the prefix
            return (value[0], value[1], value[2]) if pick is None else (value[0], value[1], list(pick), value[2])

        def import_(payload, *, slot=None):
            start, end, *pick, features = payload  # features is a view into the tier's staging buffer; put() clones it
            handle = self.feature_cache.put(start, end, features, slot=slot)
            if pick and self.pages and handle is not None:
                self._remember(handle, *pick[0])
            return handle

        return self.cache_identity, export, import_

    def _plan(self, wrapper, histories, batch, s):
        lengths = [len(p) for p in histories]
        indptr = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
        self.planner.paged_prefill(wrapper, torch.arange(0, (batch + 1) * s, s, dtype=torch.int32), indptr,
                                   torch.cat(histories).to(torch.int32), torch.ones(batch, dtype=torch.int32), causal=False, guard=False)

    def propose(self, requests, pages, inputs, *, graphs, depth=None):
        """[batch, d] drafts from one block of the anchor and d masked positions (depth: the round's verify depth, else k)."""
        self._feedback_enabled = graphs
        batch, s, device = len(requests), (self.k if depth is None else depth) + 1, self.context.device
        tokens = torch.full((batch, s), self.model.mask_token, device=device, dtype=torch.int64)
        tokens[:, 0] = inputs.tokens
        positions = self._unrotated((inputs.positions[:, None] + torch.arange(s, device=device)).reshape(-1))
        write, histories = [], []
        for req in requests:
            state = self._state(req)
            if state.end != req.committed_len or not state.valid:
                raise ValueError('draft context is incomplete')
            if self.pages:
                continue
            base = state.slot * self.pitch
            noise = torch.arange(base + self.window, base + self.window + s, device=device)
            history = torch.arange(max(0, state.end - self.window), state.end, device=device) % self.window + base
            write.append(noise)
            histories.append(torch.cat([history, noise]))
        if self.pages:
            histories = self._page_histories(requests, s)
            write = [history[-s:] for history in histories]
        anchor_features = None
        if getattr(self.model, 'uses_context_anchor', False):
            states = [self._state(req) for req in requests]
            anchor_features = self.features[[state.slot for state in states], [(state.end - 1) % self.window for state in states]]
        if graphs and self.graphs is not None:
            extra = {'anchor_features': anchor_features} if anchor_features is not None else {}
            hidden, candidates, scores = self.graphs.run(tokens, positions, torch.cat(write), histories, **extra)
        else:
            self._plan(self.attention, histories, batch, s)
            hidden = self.model.forward(tokens, positions, torch.cat(write), self.caches, self.attention)[:, 1:]
            candidates, scores = self.select(hidden, inputs.tokens, anchor_features)
        sampled = any(not r.params.greedy for r in requests)
        if not sampled:
            from hibana.kernels.draft_selection import greedy_lattice
            tokens = greedy_lattice(candidates, scores)
            return Proposal(tokens, acceptance=self.acceptance(candidates, scores, tokens) if self.score_drafts else None)
        # One batched walk of the lattice for every row (rejection.sample_lattice): each step draws from the
        # request's law over the candidates that follow its previous choice, with the request's own generator.
        if candidates.is_cuda:  # one fused kernel; Philox draws at each request's (seed, round offset)
            from hibana.engine import sampling_rng
            from hibana.kernels.draft_selection import sampled_lattice
            w = candidates.shape[-1]
            params = sampling_rng.rows("lattice-params", [[max(r.params.temperature, 1e-6), r.params.top_k if 0 < r.params.top_k < w else 0,
                                                           r.params.top_p, float(r.params.greedy)] for r in requests], torch.float32, device)
            rng = sampling_rng.rows("lattice-rng", [[r.rng_seed, o] for r, o in zip(requests, sampling_rng.offsets(requests, sampling_rng.DRAFT))],
                                    torch.int64, device)
            tokens_s, laws = sampled_lattice(candidates, scores, params, rng)
        else:
            tokens_s, laws = sample_lattice(candidates, scores, [r.params for r in requests], [r.generator for r in requests])
        return Proposal(tokens_s, laws, candidates)  # sampled rounds verify one depth for all: no scores

    # ---- far pages: the target picks them, the page store holds them (proposers/draft_pages.py) ----
    def _seal(self, req, state):
        """Hand the store the pages the request completed since the last call, as far as their tokens are known (a
        round's accepted tokens join the reply after their rows were committed): it adopts their blocks where they
        are, and a writer thread stores them. A page the request does not hold whole (a resumed request's history, or
        one the pool has from an earlier request) is looked up: stored, or not there."""
        from hibana.proposers.draft_pages import chain
        first = len(state.stored)
        whole = min(state.end, len(req.prompt_ids) + len(req.output_ids)) // PAGE
        if whole <= first or not state.valid:
            return
        keys, state.chain = chain(self.cache_identity, _tokens(req, first * PAGE, whole * PAGE), state.chain)
        state.stored += self.kv.adopt(state, first, keys)

    def _arm_signal(self, served, device):
        """Picking during verification: the forward writes the round's stamp into host-visible memory as soon as the
        pick layer's queries and K/V exist (a copy inside the captured graph), and the scan then runs on a second stream
        beside the forward's remaining layers."""
        from hibana.cache.ssd import Staging
        self.side = torch.cuda.Stream(device)
        self.stamp = Staging(4096, device)
        self.stamp_seen = self.stamp.base[:8].view(torch.int64)
        self.stamp_next = torch.zeros(1, dtype=torch.int64, device=device)
        self.round_id = 0
        target = self.model.target
        if served.family == 'inkling':
            from hibana.model.inkling import config as c
            attention = target.layers[c.VISITS[self.pick_layer][0]].attn
        else:
            attention = next(layer.mixer for layer in target.layers if layer.index == self.pick_layer)
        attention.signal = lambda: self.stamp_seen.copy_(self.stamp_next)

    def pick_during_verify(self, requests, kv_pages, features, steps, on_wait=None):
        """Called right after a verification forward is launched (HIBANA_DRAFT_PICK_EARLY). Waits for the pick layer's
        stamp, then on the second stream scores the kept queries and the pending token's (row 0 of each request's
        rows: the one row sure to be committed) and picks, so pages that are not in the pool are read back while the
        forward's later layers run: the next draft finds them there. The pick after the forward is then skipped; it
        still serves the first pick of a request (the prompt's last prefill forward) and a forward whose signal is
        missed."""
        if not self.early or not features or 'queries' not in features:
            return
        picking = [(i, req.proposer_state) for i, req in enumerate(requests)
                   if isinstance(req.proposer_state, DraftState) and req.proposer_state.valid and req.proposer_state.end >= self.budget]
        if not picking:
            return
        from hibana.kernels.draft_scan import page_mass
        started, device = time.perf_counter(), self.context.device
        if on_wait is not None:  # the round's first wait for the GPU: the engine hands over the streamed tokens it holds
            on_wait()
        while struct.unpack_from('<q', self.stamp.view, 0)[0] != self.round_id:
            if time.perf_counter() - started > 0.5:
                if not self.early_missed:
                    warnings.warn('the pick layer did not signal within 0.5 s: this round picks after the forward '
                                  '(stats: draft_pages.early_missed)')
                self.early_missed += 1
                return
            time.sleep(0.0001)
        stamped = time.perf_counter()
        ends = [state.end + 1 for _, state in picking]  # the pending token is at position state.end
        for _, state in picking:
            state.qpos[state.end % self.nq] = state.end
        with torch.cuda.stream(self.side):
            rows = torch.tensor([i * steps for i, _ in picking], device=device)
            slots = torch.tensor([state.slot for _, state in picking], device=device)
            ring = torch.tensor([state.end % self.nq for _, state in picking], device=device)
            self.tq[slots, ring] = features['queries'].view(-1, *self.tq.shape[2:])[rows]
            meta = torch.tensor([[state.slot for _, state in picking], ends, [end - self.recent for end in ends],
                                 np.cumsum([0] + ends[:-1]).tolist(), *zip(*(state.qpos for _, state in picking))], device=device)
            pages = torch.cat([kv_pages[i][:end] for (i, _), end in zip(picking, ends)]).contiguous()
            mass = page_mass(self.tq, meta[:4], meta[4:].T.contiguous(), pages, *self._keys(), self.key_format,
                             max(-(-end // PAGE) for end in ends)).cpu().numpy()
        scanned = time.perf_counter()
        self.store.poll()
        for ((_, state), row), end in zip(zip(picking, mass), ends):
            self._settle(state)
            self._pick(state, row, end)
            state.early = True
            state.pick_at = time.perf_counter()
            state.missing = [page for page in state.wanted[2] if page.loading] if state.wanted is not None else []
        self.early_picks += len(picking)
        self.early_seconds += time.perf_counter() - started
        t = self.early_timing
        t['stamp_wait'].append(stamped - started)
        t['scan'].append(scanned - stamped)
        t['pick'].append(time.perf_counter() - scanned)

    def _early_outcome(self, state):
        """At the next draft: how the pick made during the last forward went. How long the forward still ran after the
        pick, and for a pick that had pages to read back, when the last landed and whether that was before the forward
        ended (the read was hidden behind it) or not even by now (late: this draft keeps the previous pick)."""
        if not state.pick_at:
            return
        t = self.early_timing
        t['forward_left'].append(state.verified_at - state.pick_at)
        if state.missing:
            self.early_with_reads += 1
            if any(page.loading or page.dead for page in state.missing):
                self.early_late += 1
            else:
                landed = max(page.landed for page in state.missing)
                t['reads_done_after_pick'].append(landed - state.pick_at)
                self.early_hidden += landed <= state.verified_at
        state.pick_at, state.missing = 0.0, []

    def page_profile(self):
        """For the server's statistics, with picks during the forward: their phases and how their reads went."""
        if self.early_timing is None:
            return {}
        return {'early_ms': {name: timing.summary() for name, timing in self.early_timing.items()},
                'early_picks_with_reads': self.early_with_reads, 'early_reads_hidden_behind_forward': self.early_hidden,
                'early_reads_late_for_next_draft': self.early_late}

    def _remember(self, handle, numbers, sizes):
        self.picks[handle] = (numbers, sizes)
        self.picks.move_to_end(handle)
        while len(self.picks) > 4096:  # handles of snapshots long gone
            self.picks.popitem(last=False)

    def prefetch(self, req):
        """A request admitted onto a cached prefix: start reading back the pages the request that left that prefix
        last drafted on, so they are in the pool before this one's first draft (the target's own pick replaces them
        as soon as it has run)."""
        from hibana.distributed import all_reduce_min
        from hibana.proposers.draft_pages import chain
        match = getattr(req, 'match', None)
        snapshot = getattr(match, 'snapshot', None)
        pick = self.picks.get(snapshot.auxiliary.get(self.cache_identity)) if snapshot is not None else None
        numbers, sizes = _clip_pick(*pick, req.prefill_len - self.recent) if pick and pick[0] else ([], [])
        if not numbers or sum(sizes) > self.budget - self.recent or (req.proposer_state is None and not self.free_slots):
            return
        keys, _ = chain(self.cache_identity, _tokens(req, 0, (numbers[-1] + 1) * PAGE))
        pages = [self.store.get(keys[number]) for number in numbers] if len(keys) > numbers[-1] else []
        state = self._state(req)
        ok = bool(pages) and state.wanted is None and all(page is not None for page in pages)
        if not all_reduce_min(int(ok))[0]:
            return
        if any(page.block < 0 for page in pages):  # a read lands in a block its last owner's queued kernels may still write
            torch.cuda.current_stream(self.context.device).synchronize()
        held = self.store.hold(pages, self.kv.spare(len(self.free_slots)))
        if all_reduce_min(int(held))[0]:
            state.wanted = (np.array(numbers), np.array(sizes), pages)
        elif held:
            self.store.unpin(pages)

    def _keep(self, state, queries, end):
        """Keep the target's queries [n, heads x head_dim] of the committed positions end - n .. end - 1: the last
        HIBANA_DRAFT_QUERIES of a request rank its pages."""
        n = min(len(queries), self.nq)
        positions = range(end - n, end)
        self.tq[state.slot, [p % self.nq for p in positions]] = queries[len(queries) - n:].view(n, *self.tq.shape[2:])
        for p in positions:
            state.qpos[p % self.nq] = p

    def _keys(self):
        """The target's cached keys at the pick layer as the scan reads them, and their scales (NVFP4) or None."""
        keys = self.kv_pool.cache(self.pick_layer)[0]
        scales = self.kv_pool.scales(self.pick_layer)
        if scales is not None:
            scales = scales[0].view(torch.uint8).view(keys.shape[0], keys.shape[2], -1)
        return keys.view(torch.uint8) if self.key_format == 'fp8' else keys, scales

    def _refresh_have(self, state):
        if state.epoch != self.store.epoch or len(state.have) != len(state.stored):
            state.have = np.array([page is not None and not page.dead for page in state.stored], dtype=bool)
            for i in np.flatnonzero(~state.have):  # a page that left the drive may be stored again under its key
                page = state.stored[i]
                if page is not None and (again := self.store.pages.get(page.key)) is not None:
                    state.stored[i], state.have[i] = again, True
            state.epoch = self.store.epoch

    def _select(self, picking):
        """One scan of the target's keys for every (request, state) of `picking`: each kept query's attention over the
        keys at or before it, summed per 64-token page (kernels.draft_scan.page_mass), then each request's pick."""
        from hibana.distributed import all_reduce, get_tp_info
        from hibana.kernels.draft_scan import page_mass
        device = self.context.device
        ends = [state.end for _, state in picking]
        blocks = max(-(-end // PAGE) for end in ends)
        meta = torch.tensor([[state.slot for _, state in picking], ends, [end - self.recent for end in ends],
                             np.cumsum([0] + ends[:-1]).tolist(), *zip(*(state.qpos for _, state in picking))],
                            dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        pages = torch.cat([req.pages[:end] for (req, _), end in zip(picking, ends)]) if len(picking) > 1 else picking[0][0].pages[:ends[0]]
        mass = page_mass(self.tq, meta[:4], meta[4:].T.contiguous(), pages.contiguous(), *self._keys(), self.key_format, blocks)
        # tensor-parallel ranks each scored their own heads: the sum, so every rank picks the same pages
        mass = all_reduce(mass).cpu().numpy()
        agreed = None
        if get_tp_info().size > 1:  # every rank must hold a page for it to be pickable
            import torch.distributed as dist
            have_m = np.zeros((len(picking), blocks), dtype=np.int32)
            for i, (_, state) in enumerate(picking):
                self._refresh_have(state)
                n = min(len(state.have), blocks)
                have_m[i, :n] = state.have[:n]
            have_t = torch.from_numpy(have_m).to(device)
            dist.all_reduce(have_t, op=dist.ReduceOp.MIN)
            agreed = have_t.cpu().numpy().astype(bool)
        for i, ((_, state), row) in enumerate(zip(picking, mass)):
            self._pick(state, row, have=None if agreed is None else agreed[i])
            state.picked = state.end

    def _pick(self, state, mass, end=None, have=None):
        """Rank the pages before the request's recent tokens by the target's attention on them (ties by input order) and
        take them best first until the next one would exceed the budget; the last page is cut where the recent tokens
        start. Pages that are not stored cannot be picked. The pick is read once its pages are in the pool."""
        from hibana.distributed import all_reduce_min
        cut = (state.end if end is None else end) - self.recent
        n = -(-cut // PAGE)
        self._refresh_have(state)
        avail = state.have[:n] if have is None else (state.have[:n] & have[:n])
        order = np.argsort(-np.where(avail, mass[:n], -np.inf), kind='stable')
        sizes = np.full(n, PAGE)
        sizes[-1] = cut - (n - 1) * PAGE
        fits = avail[order] & (np.cumsum(sizes[order]) <= self.budget - self.recent)
        numbers = np.sort(order[:n if fits.all() else fits.argmin()])
        pick = (numbers, sizes[numbers], [state.stored[i] for i in numbers])
        if state.wanted is not None:
            self.store.unpin(state.wanted[2])
            state.wanted = None
        held = bool(len(numbers)) and self.store.hold(pick[2], self.kv.spare(len(self.free_slots)))
        if all_reduce_min(int(held))[0]:  # else nothing to read, or no room in a rank's pool: keep what drafts read now
            state.wanted = pick
        elif held:
            self.store.unpin(pick[2])

    def _settle(self, state):
        """Move the request to its next pick once the pool holds its pages (waiting for them with
        HIBANA_DRAFT_PAGES_WAIT), and drop a pick that lost a page."""
        from hibana.distributed import all_reduce_min, get_tp_info
        store, tp = self.store, get_tp_info().size > 1
        if state.wanted is not None:
            pages = state.wanted[2]
            while self.wait and not store.ready(pages) and (store.inflight or store.unsynced):
                store.poll(wait=True)
            ok = store.ready(pages)
            if tp:
                ok = bool(all_reduce_min(int(ok))[0])
            if ok:
                if state.held is not None:
                    store.unpin(state.held[2])
                state.held, state.wanted = state.wanted, None
            elif tp or any(page.dead for page in pages):
                store.unpin(pages)
                state.wanted = None
        if state.held is not None:
            ok = store.ready(state.held[2])
            if tp:
                ok = bool(all_reduce_min(int(ok))[0])
            if not ok:
                store.unpin(state.held[2])
                state.held = None

    def _page_histories(self, requests, s):
        """Every request's draft history: the K/V rows its block attends, then its s noise rows. Up to the budget that
        is the window of its newest tokens. Past it, the pages the target picked, in input order and read in place from
        the page pool, then the request's recent tokens; the window still, until a first pick's pages are in the pool
        (then the request lets the older pages of its own go). The attention rotates a key at its index in these rows,
        so the pages sit at the positions right before the recent tokens and each keeps its inner distances. Built on
        the host and uploaded at once."""
        device, states = self.context.device, [req.proposer_state for req in requests]
        started = time.perf_counter()
        for req, state in zip(requests, states):
            self._seal(req, state)
        self.store.poll()
        for state in states:  # a pick whose pages arrived since the last round is read from now on, before it is replaced
            if self.early:
                self._early_outcome(state)
            self._settle(state)
        picking = [(req, state) for req, state in zip(requests, states)
                   if state.end > self.budget and max(state.qpos) >= 0 and state.picked != state.end and not state.early]
        for state in states:
            state.early = False
        if self.early:  # the stamp the coming verification forward writes at its pick layer
            self.round_id += 1
            self.stamp_next.fill_(self.round_id)
        if picking:
            scan = time.perf_counter()
            self._select(picking)
            self.scan_seconds += time.perf_counter() - scan
        rows = []
        for state in states:
            self._settle(state)
            self.kv.trim(state)
            self.kv.ensure(state, state.end, state.end + self.k + 1)  # where the coming round's tokens are written
            if state.held is None:
                # a request that lost its pick has only its recent tokens left, and grows a window again
                history = self.kv.rows(state, max(state.low, state.end - self.window, min(state.blocks) * PAGE), state.end)
                self.window_drafts += state.end > self.budget
            else:
                _, sizes, pages = state.held
                token = np.concatenate([np.arange(size) for size in sizes])  # within its page
                far = self.store.block_rows(np.repeat([page.block for page in pages], sizes)) + token
                history = np.concatenate([far, self.kv.rows(state, state.end - self.recent, state.end)])
                self.page_drafts += 1
            rows.append(np.concatenate([history, self.kv.drafted(state.slot, s)]))
        lengths = [len(r) for r in rows]
        flat = torch.from_numpy(np.concatenate(rows).astype(np.int64)).pin_memory().to(device, non_blocking=True)
        self.page_seconds += time.perf_counter() - started
        return list(flat.split(lengths))

    def acceptance(self, candidates, scores, tokens):
        """Each drafted position's calibrated probability of acceptance once the positions before it were accepted
        (`Proposal.acceptance`, FP32 [B, k]): sigmoid(w . features), `self.calibration` the pinned draft's w."""
        w = self.calibration
        logit, gap, position = self.acceptance_features(candidates, scores, tokens)
        return torch.sigmoid(w[0] * logit + w[1] * gap + w[2] * position + w[3])

    @staticmethod
    def acceptance_features(candidates, scores, tokens):
        """The calibration's features per drafted position (FP32 [B, k] each): the logit of the top probability of the
        lattice row the drafts before position j select, its top-1 minus top-2 log-probability, and j / 15. The row
        depends on y_{j-1}, never on y_j (tools/fit_draft_calibration.py fits the weights)."""
        batch, steps, width = candidates.shape
        ranks = (candidates == tokens[..., None]).to(torch.int8).argmax(-1)
        previous = torch.cat([torch.zeros_like(ranks[:, :1]), ranks[:, :-1]], dim=1)
        rows = scores.float().log_softmax(-1).gather(2, previous[:, :, None, None].expand(batch, steps, 1, width))[:, :, 0]
        top = rows.topk(2, dim=-1).values
        logp = top[..., 0].clamp(max=-1e-6)
        position = (torch.arange(steps, device=scores.device, dtype=torch.float32) / 15).expand(batch, steps)
        return logp - torch.log(-torch.expm1(logp)), top[..., 0] - top[..., 1], position

    def select(self, hidden, anchor, anchor_features=None):
        if getattr(self.model, 'uses_context_anchor', False):
            return self.model.selector(hidden, anchor, anchor_features)
        return self.model.selector(hidden, anchor)

    def accepted_batch(self, requests, emitted, features):
        """Project committed rows together, then scatter into private rings.

        The target has already committed all rows. Temporary work is bounded
        by max_batch * (k + 1), independent of context/cache capacity. Single
        requests use exact-count graphs when available; interior checkpoints
        retain the sequential oracle.
        """
        if not 1 <= len(requests) <= self.context.max_batch or len(requests) != len(emitted):
            raise ValueError('invalid accepted batch')
        counts = [len(tokens) for tokens in emitted]
        starts = [req.committed_len - count for req, count in zip(requests, counts)]
        states = [req.proposer_state for req in requests]
        if (any(not 1 <= n <= self.k + 1 for n in counts)
                or any(not isinstance(s, DraftState) or not s.valid or s.end != start or start < 0
                       for s, start in zip(states, starts))
                or len({s.slot for s in states}) != len(states)):
            raise ValueError('accepted rows do not follow private draft prefixes')
        if self.final_norm and (features.norm is None or features.norm.shape[1] < max(counts)):
            raise ValueError('accepted features do not cover the committed rows')
        if features.layers is None or any(features.layers[lid].ndim != 3 or features.layers[lid].shape[0] != len(requests)
                                         or features.layers[lid].shape[1] < max(counts) for lid in self.model.features):
            raise ValueError('accepted features do not cover the committed rows')
        if self.pages:
            now = time.perf_counter()
            for row, (req, state, count) in enumerate(zip(requests, states, counts)):
                self._keep(state, features.layers['queries'][row, :count], req.committed_len)
                state.verified_at = now
        if len(requests) == 1 or any(count > self.window or any(start < p < req.committed_len for p in req.private)
                                     for req, start, count in zip(requests, starts, counts)):
            for row, (req, tokens) in enumerate(zip(requests, emitted)):
                self._accepted(req, tokens, features, row)
            return
        layers = {lid: torch.cat([features.layers[lid][row, :count] for row, count in enumerate(counts)])
                  for lid in self.model.features}
        norm = torch.cat([features.norm[row, :count] for row, count in enumerate(counts)]) if self.final_norm else None
        hidden = self._project(layers, norm)
        # One asynchronous upload; no GPU scalar extraction or per-row wait.
        metadata = [[pos, state.slot * self.window + pos % self.window,
                     state.slot * self.pitch + pos % self.window]
                    for state, start, count in zip(states, starts, counts) for pos in range(start, start + count)]
        metadata = torch.tensor(metadata, dtype=torch.int64, pin_memory=self.context.device.type == 'cuda')
        if self.pages:
            for state, start, count in zip(states, starts, counts):
                self.kv.ensure(state, start, start + count)
            metadata[:, 2] = torch.from_numpy(np.concatenate([self.kv.rows(state, start, start + count)
                                                             for state, start, count in zip(states, starts, counts)]))
        positions, rows, pages = metadata.to(self.context.device, non_blocking=True).unbind(1)
        self.features.view(-1, self.features.shape[-1])[rows] = hidden
        self.model.context_kv(hidden, self._unrotated(positions), self.caches, pages)
        for req, state, tokens in zip(requests, states, emitted):
            state.end = req.committed_len
            if state.end in req.private:
                self._save(req, req.private[state.end])
            state.pending = None if req.finished else tokens[-1]

    # ---- device-resident acceptance (engine/accept_graphs.py) ----
    def accepted_prepare(self, requests):
        """Validate the batch before a captured feedback pass whose counts the device decides.

        Returns (starts, ring slots) per request: the committed prefix length
        each request's emitted rows continue from and its private draft ring.
        """
        if not 1 <= len(requests) <= self.context.max_batch:
            raise ValueError('invalid accepted batch')
        states = [req.proposer_state for req in requests]
        if (any(not isinstance(s, DraftState) or not s.valid or s.end != req.committed_len or s.end < 0
                for s, req in zip(states, requests))
                or len({s.slot for s in states}) != len(states)
                or any(any(req.committed_len < p < req.committed_len + self.k + 1 for p in req.private) for req in requests)):
            raise ValueError('accepted rows do not follow private draft prefixes')
        return [req.committed_len for req in requests], [s.slot for s in states]

    def feedback_device(self, features, starts, ring_slots, counts, steps, *, norm=None, tokens=None, pages=None):
        """Project every verify row and scatter the first counts[i] of each request into its ring
        (the verify block's norm rows, tokens and pages are for sequential drafts; unused here).

        Static shapes for graph capture: features {lid: [b*steps, H]} verify
        outputs, starts/ring_slots/counts [b] int64 on the device. Rows past a
        request's count (and rows of padded requests, ring slot 0) are written
        to the dummy ring slot 0, whose contents only padded draft rows read.
        """
        batch = starts.shape[0]
        hidden = self._project({lid: features[lid][:batch * steps] for lid in self.model.features},
                               norm.reshape(-1, norm.shape[-1])[:batch * steps] if self.final_norm else None)
        offsets = torch.arange(steps, device=starts.device)
        positions = starts[:, None] + offsets[None, :]
        valid = offsets[None, :] < counts[:, None]
        slot = torch.where(valid, ring_slots[:, None], torch.zeros_like(ring_slots)[:, None])
        ring = positions % self.window
        rows = (slot * self.window + ring).reshape(-1)
        if self.pages:  # each position's row of the request's own block for its page (`PagedKV.ensure` ran before the round)
            pages = self.kv.device_rows(slot, positions).reshape(-1)
        else:
            pages = (slot * self.pitch + ring).reshape(-1)
        self.features.view(-1, self.features.shape[-1])[rows] = hidden
        self.model.context_kv(hidden, self._unrotated(positions.reshape(-1)), self.caches, pages)
        if self.pages:  # each request's last committed rows' target queries into its ring (`_keep`, on the device)
            last = valid & (offsets[None, :] >= counts[:, None] - self.nq)
            ring = torch.where(last, ring_slots[:, None], torch.zeros_like(ring_slots)[:, None]) * self.nq + positions % self.nq
            self.tq.view(-1, *self.tq.shape[2:])[ring.reshape(-1)] = features['queries'][:batch * steps].view(-1, *self.tq.shape[2:])

    def accepted_publish(self, requests, emitted):
        """Advance the private draft prefixes after the device feedback pass landed."""
        for req, tokens in zip(requests, emitted):
            state = req.proposer_state
            if not isinstance(state, DraftState) or not 1 <= len(tokens) <= self.k + 1 or state.end + len(tokens) != req.committed_len:
                raise ValueError('accepted rows do not follow private draft prefixes')
            state.end = req.committed_len
            if self.pages:
                state.verified_at = time.perf_counter()
                for position in range(state.end - min(len(tokens), self.nq), state.end):
                    state.qpos[position % self.nq] = position
            if state.end in req.private:
                self._save(req, req.private[state.end])
            state.pending = None if req.finished else tokens[-1]

    def _accepted(self, req, emitted, features, row):
        count = len(emitted)
        start = req.committed_len - count
        if (self.feedback_graphs is not None and self._feedback_enabled and count in self.feedback_graphs.graphs
                and not any(start < point < req.committed_len for point in req.private)):
            if self.pages:
                self.kv.ensure(req.proposer_state, start, start + count)
            self.feedback_graphs.run(req, emitted, features, row)
            return
        self.ingest_prefill(req, emitted, req.committed_len - count,
                            {'features': {lid: features.layers[lid][row, :count] for lid in self.model.features},
                             'norm': features.norm[row, :count] if self.final_norm else None})
        self._state(req).pending = None if req.finished else emitted[-1]

    def prepare_release(self, req, snapshot):
        if isinstance(req.proposer_state, DraftState) and req.cacheable and req.reservation is None:
            # StateManager inserts the request's own slot as the reply end (`snapshot`): its window goes with it.
            self._save(req, snapshot)

    def release(self, req):
        if isinstance(req.proposer_state, DraftState):
            if self.pages:  # the reply's last pages stay stored for a request that resumes from it
                state = req.proposer_state
                self._seal(req, state)
                for pick in (state.held, state.wanted):
                    if pick is not None:
                        self.store.unpin(pick[2])
                self.kv.release(state)
            self.free_slots.append(req.proposer_state.slot)
        req.proposer_state = None

    def capture_graphs(self, log=None, depths=None):
        """depths: {depth: batch buckets}, the verify graphs' pairs (SpecDecoder.capture_graphs), else k at every bucket."""
        from hibana.engine.graphs import capture_sizes
        from hibana.proposers.parallel_graphs import ParallelGraphs
        from hibana.proposers.parallel_feedback import FeedbackGraphs
        self.graphs = ParallelGraphs(self, depths or {self.k: capture_sizes(self.context.max_batch)})
        self.graphs.capture(log=log)
        self.feedback_graphs = FeedbackGraphs(self)
        self.feedback_graphs.capture(log=log)
