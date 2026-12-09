# SPDX-License-Identifier: Apache-2.0
"""DMTP: the target's native MTP head drafts T1, a DFlash-style block drafter drafts T2..T7 (`HIBANA_PROPOSER=dmtp`).

Per round, greedy (arXiv 2611.37561, "DMTP"; the publisher's Qwen4 contract is in model/dmtp_draft.py):
  1. one MTP step from the pending token: the head's input `h_mtp` and T1 = argmax of the target head on it;
  2. one block `[A, T1, M+1..M+6]` through the drafter (T1's embedding carries a low-rank residual of `h_mtp`), its
     attention reading the target's features as context K/V; rows 1..6 score T2..T7 through the candidate selector;
  3. the verifier checks `[A, T1..T7]` as for any proposer (nothing about verification is DMTP's);
  4. after acceptance both halves advance over the committed rows: the MTP head's KV (MtpProposer) and the drafter's
     context K/V (here), from the same verified features.

The first version is greedy-only: a sampled request decodes without drafts, as `greedy_only` says, and a request
resumed from a cached prefix is not drafted (its context features were never stored): both lose speed, never correctness.

Context K/V, one cache a layer, one token a row (FlashInfer pages of one token): layers 0-3 attend a 2048-token window,
kept in one ring a request slot, with the slot's eight block rows after it; the full-attention layer reads every
committed row, kept at the page id of its position (the drafter's pool is indexed like the target's KV pool, so it grows
and is freed with the request's own KV), with the block rows of every slot after the pool. Without graphs a round runs
the reference attention over gathered rows (`DmtpDraftModel.forward`); with them one graph a batch bucket runs the paged
one (`dmtp_graphs.py`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hibana.engine.contracts import Capabilities, ProposerContext, ProposerRequirements, FeatureRequest
from hibana.engine.rejection import Proposal
from hibana.model.dmtp_draft import BLOCK, MAX_DEPTH, TAIL, DmtpDraftModel, greedy_walk
from hibana.proposers.mtp import MtpProposer, MtpState


@dataclass
class DmtpState(MtpState):
    slot: int = 0
    end: int = 0  # the committed rows whose context K/V are stored: 0 .. end - 1
    valid: bool = True


class DmtpProposer:
    final_norm = True

    def __init__(self, model: DmtpDraftModel, head, context: ProposerContext, k: int = MAX_DEPTH, *, cache_dtype=torch.bfloat16):
        if not 1 <= k <= MAX_DEPTH:
            raise ValueError(f"DMTP drafts at most {MAX_DEPTH} tokens (T1 and six more): the block is {BLOCK} rows")
        self.model, self.head, self.context, self.k = model, head, context, k
        self.mtp = MtpProposer(head, context, k=k)  # its feedback takes up to k + 1 committed rows
        self.window, self.layers, device = model.window, model.layers, context.device
        self.full = [i for i in range(model.layers) if model.dc.full(i)]
        self.sliding = [i for i in range(model.layers) if not model.dc.full(i)]
        shape = lambda rows: (rows, model.kv_heads, model.head_dim)  # noqa: E731
        # a sliding layer's cache: slots 1 .. max_batch (slot 0 unused), each its ring of `window` rows then its block's
        # rows, and after them a block of scratch rows for every padded request of a graph replay
        self.pitch = self.window + BLOCK
        self.scratch = (context.max_batch + 1) * self.pitch
        # the full layer's: the target's page ids, then a block of rows for every slot and for every padded request
        self.pool_rows = head.kv.num_pages + head.kv.padding_rows
        sizes = {i: self.scratch + context.max_batch * BLOCK for i in self.sliding}
        sizes |= {i: self.pool_rows + (2 * context.max_batch + 1) * BLOCK for i in self.full}
        self.cache_dtype = cache_dtype  # bfloat16 as served; the tests widen it to compare with the reference exactly
        self.caches = {i: (torch.zeros(shape(sizes[i]), dtype=cache_dtype, device=device),
                           torch.zeros(shape(sizes[i]), dtype=cache_dtype, device=device)) for i in range(model.layers)}
        self.free_slots = list(range(context.max_batch, 0, -1))
        self.graphs = None
        self.cache_hits = self.cache_fallbacks = 0
        target = getattr(head, "target", None)
        self.cache_identity = (getattr(target, "model_revision", None), "dmtp", model.features, "projected-bf16-kv-v1", model.source)
        self.requirements = ProposerRequirements("dmtp", FeatureRequest(final_norm=True, layers=model.features), persistent_bytes=self.bytes,
                                                 greedy_only=True, max_depth=MAX_DEPTH, capabilities=Capabilities(short_drafts=True))

    @property
    def bytes(self) -> int:
        tensors = [t for pair in self.caches.values() for t in pair]
        graphs = self.graphs.bytes if self.graphs is not None else 0
        return self.model.bytes + self.mtp.requirements.persistent_bytes + sum(t.numel() * t.element_size() for t in tensors) + graphs

    # ---- state ------------------------------------------------------------------------------------------------------
    def _state(self, req) -> DmtpState:
        if req.proposer_state is None:
            if not self.free_slots:
                raise RuntimeError("draft request capacity exceeded")
            req.proposer_state = DmtpState(slot=self.free_slots.pop())
        if not isinstance(req.proposer_state, DmtpState):
            raise TypeError("request belongs to another proposer")
        return req.proposer_state

    def ready(self, req) -> bool:
        state = req.proposer_state
        return isinstance(state, DmtpState) and state.valid and self.mtp.ready(req)

    def start(self, req, token):
        self.mtp.start(req, token)

    # ---- the context -------------------------------------------------------------------------------------------------
    def _project(self, features: dict, norm: torch.Tensor) -> torch.Tensor:
        """The target's tapped rows and its final hyper stream -> the drafter's context rows [N, hidden]: the last tap is the
        final hyper-connection mixer's output (the stream `logits()` reads), computed here from `norm`."""
        return self.model.project_features(features, self.model.target.mixer.mix(norm)[0])

    def _write(self, req, state, start: int, hidden: torch.Tensor) -> None:
        self._write_many([req], [state], [start], [hidden])

    def _write_many(self, requests, states, starts, hiddens) -> None:
        """Context K/V of each request's committed rows start .. start + len(hidden) - 1, all requests in one pass (the
        projections and the scatter run once, not once a request): the ring keeps the last `window` of a chunk, the full
        layer's pool every row, at the page of its position."""
        device = self.context.device
        hidden = hiddens[0] if len(hiddens) == 1 else torch.cat(hiddens)
        positions, ring, keep = [], [], []
        for state, start, h in zip(states, starts, hiddens):
            at = np.arange(start, start + len(h), dtype=np.int64)
            positions.append(at)
            ring.append(state.slot * self.pitch + at % self.window)
            keep.append(at >= at[-1] + 1 - self.window)  # a longer chunk than the window overwrites its own start
        host = torch.from_numpy(np.stack([np.concatenate(positions), np.concatenate(ring), np.concatenate(keep)]))
        host = host.pin_memory() if device.type == "cuda" else host
        positions, ring, keep = host.to(device, non_blocking=True).unbind(0)
        keep = keep.bool()
        pages = torch.cat([req.pages[start:start + len(h)].long().to(device) for req, start, h in zip(requests, starts, hiddens)])
        kv = self.model.context_kv(hidden, positions)
        for layer, (k, v) in enumerate(kv):
            k, v = k.to(self.cache_dtype), v.to(self.cache_dtype)
            if layer in self.sliding:
                self.caches[layer][0][ring[keep]], self.caches[layer][1][ring[keep]] = k[keep], v[keep]
            else:
                self.caches[layer][0][pages], self.caches[layer][1][pages] = k, v
        for state, start, h in zip(states, starts, hiddens):
            state.end = start + len(h)

    def ingest_prefill(self, req, ids, start, result):
        state = self._state(req)
        self.mtp.ingest_prefill(req, ids, start, result)
        if start and state.end == 0 and state.valid:
            state.valid = False  # resumed from a cached prefix: its features were not kept (no checkpoint cache yet)
            self.cache_fallbacks += 1
        if not state.valid:
            return
        if state.end != start:
            raise ValueError("draft context does not follow the prefill chunk")
        self._write(req, state, start, self._project(result["features"], result["norm"]))

    def accepted_batch(self, requests, emitted, features):
        if not 1 <= len(requests) <= self.context.max_batch or len(requests) != len(emitted):
            raise ValueError("invalid accepted batch")
        counts = [len(tokens) for tokens in emitted]
        starts = [req.committed_len - count for req, count in zip(requests, counts)]
        states = [req.proposer_state for req in requests]
        if (any(not 1 <= n <= self.k + 1 for n in counts) or any(not isinstance(s, DmtpState) for s in states)
                or any(s.valid and s.end != start for s, start in zip(states, starts))):
            raise ValueError("accepted rows do not follow private draft prefixes")
        if (features.norm is None or features.norm.shape[1] < max(counts) or features.layers is None
                or any(features.layers[lid].ndim != 3 or features.layers[lid].shape[0] != len(requests)
                       or features.layers[lid].shape[1] < max(counts) for lid in self.model.features)):
            raise ValueError("accepted features do not cover the committed rows")
        self.mtp.accepted_batch(requests, emitted, features)
        live = [(row, req, state, count, start) for row, (req, state, count, start) in enumerate(zip(requests, states, counts, starts)) if state.valid]
        if live:
            taps = {lid: torch.cat([features.layers[lid][row, :count] for row, _, _, count, _ in live]) for lid in self.model.features}
            hidden = self._project(taps, torch.cat([features.norm[row, :count] for row, _, _, count, _ in live]))
            self._write_many([r for _, r, _, _, _ in live], [s for _, _, s, _, _ in live], [st for _, _, _, _, st in live],
                             list(hidden.split([count for _, _, _, count, _ in live])))

    # ---- drafting ----------------------------------------------------------------------------------------------------
    def pad_rows(self, n: int) -> dict:
        """Scratch rows for the block K/V of n padded graph requests: eight each, distinct (two requests writing one row
        would race), and apart from every slot's own rows."""
        if not 0 <= n <= self.context.max_batch:
            raise ValueError(f"{n} padded requests exceed the proposer's batch")
        j = torch.arange(BLOCK * n, dtype=torch.int64, device=self.context.device)
        return {"sliding": self.scratch + j, "full": self.pool_rows + (self.context.max_batch + 1) * BLOCK + j}

    def _paged_rows(self, requests, states):
        """What the graph's attention reads and writes: per request the cache rows of its sliding history (the last
        `window` committed rows of its ring, then its block's rows) and of its full history (the committed rows' pages,
        then its block's rows), and the block rows of all requests, [b * 8] a kind. Built on the host, uploaded once."""
        device, window = self.context.device, self.window
        sliding, noise_full = [], []
        for req, state in zip(requests, states):
            end = state.end
            if end != req.committed_len or not state.valid:
                raise ValueError("draft context is incomplete")
            base = state.slot * self.pitch
            ring = np.arange(max(0, end - window), end, dtype=np.int64) % window + base
            sliding.append(np.concatenate([ring, base + window + np.arange(BLOCK, dtype=np.int64)]))
            noise_full.append(self.pool_rows + state.slot * BLOCK + np.arange(BLOCK, dtype=np.int64))
        host = np.concatenate([*sliding, *noise_full])
        flat = torch.from_numpy(host).pin_memory().to(device, non_blocking=True) if device.type == "cuda" else torch.from_numpy(host)
        parts = list(flat.split([len(s) for s in sliding] + [BLOCK] * len(requests)))
        sliding_rows, noise_rows = parts[:len(requests)], parts[len(requests):]
        full = [torch.cat([req.pages[:state.end].to(device=device, dtype=torch.int64), noise])
                for req, state, noise in zip(requests, states, noise_rows)]
        rows = {"sliding": torch.cat([s[-BLOCK:] for s in sliding_rows]), "full": torch.cat(noise_rows)}
        return {"sliding": sliding_rows, "full": full}, rows

    def _context(self, requests, states, positions):
        """Per request and layer: the committed rows the block attends, (keys, values, positions)."""
        device, out = self.context.device, []
        for req, state in zip(requests, states):
            end = state.end
            if end != req.committed_len or not state.valid:
                raise ValueError("draft context is incomplete")
            low = max(0, end - self.window)
            ring_pos = torch.arange(low, end, device=device)
            ring_rows = state.slot * self.pitch + ring_pos % self.window
            all_pos = torch.arange(0, end, device=device)
            pages = req.pages[:end].long().to(device)
            layers = []
            for layer in range(self.layers):
                if layer in self.sliding:
                    layers.append((self.caches[layer][0][ring_rows], self.caches[layer][1][ring_rows], ring_pos))
                else:
                    layers.append((self.caches[layer][0][pages], self.caches[layer][1][pages], all_pos))
            out.append(layers)
        return out

    def propose(self, requests, pages, inputs, *, graphs=False, depth=None):
        """[batch, d] drafts: T1 from one MTP step, T2..Td from the block's rows 1..d-1 (d at most seven)."""
        d = self.k if depth is None else depth
        if not 1 <= d <= self.k:
            raise ValueError("draft depth outside the proposer's range")
        states = [self._state(req) for req in requests]
        use_graphs = graphs and self.graphs is not None
        hidden, t1 = self.mtp.first_step(requests, pages, inputs, graphs=use_graphs)
        if d == 1:
            return Proposal(t1[:, None])
        h_mtp = self.head.head_input(hidden)
        ids = self.model.block_ids(inputs.tokens, t1)
        positions = inputs.positions[:, None] + torch.arange(BLOCK, device=ids.device)
        if use_graphs:
            histories, rows = self._paged_rows(requests, states)
            candidates, scores = self.graphs.run(ids, positions, h_mtp, histories, rows)
        else:
            block = self.model.forward(ids, positions, h_mtp, self._context(requests, states, positions))
            candidates, scores = self.model.selector(block[:, 1:1 + TAIL], t1)
        if candidates.is_cuda:
            from hibana.kernels.draft_selection import greedy_lattice
            tail = greedy_lattice(candidates, scores)
        else:
            tail = greedy_walk(candidates, scores)
        return Proposal(torch.cat([t1[:, None], tail], dim=1)[:, :d])

    # ---- lifecycle ---------------------------------------------------------------------------------------------------
    def prepare_release(self, req, snapshot):
        self.mtp.prepare_release(req, snapshot)

    def release(self, req):
        if isinstance(req.proposer_state, DmtpState):
            self.free_slots.append(req.proposer_state.slot)
        self.mtp.release(req)

    def capture_graphs(self, log=None, depths=None):
        """The MTP step's graphs (as `HIBANA_PROPOSER=mtp`), then one block graph a batch bucket: the block is eight rows
        at every depth, so `depths` (the verify graphs' pairs, for a shallower round) needs nothing more."""
        from hibana.proposers.dmtp_graphs import DmtpGraphs
        self.mtp.capture_graphs(log=log)
        self.graphs = DmtpGraphs(self)
        self.graphs.capture(log=log)
