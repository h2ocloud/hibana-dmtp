# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs of the DMTP block drafter: one graph per batch bucket, whatever the depth (the block is always eight rows).

A graph holds the whole block: the embedding and T1 conditioner, five hyper-connection layers, the candidate selector.
Its attention runs through FlashInfer's paged prefill over the drafter's K/V caches, one token a page:

  * layers 0-3 (sliding): a request's history is the last `window` committed rows of its ring, then its eight block rows;
    `window_left = window` makes each of the eight queries read keys within 2048 positions of its own, as the reference does;
  * layer 4 (full): the committed rows are the target's own page ids (the drafter's pool is indexed like the target's KV
    pool), then the block's eight rows.

The block's own K/V are written into each layer's cache at the rows the host hands in (the request slot's noise rows)
inside the graph, before the layer's attention reads them; the context rows were written when the target's rows were
committed, outside the graph. FlashInfer plans on the host between replays, into the wrappers' fixed buffers, as the MTP
draft graphs do (`mtp_graphs.DraftGraphs`).
"""
from __future__ import annotations

import torch

from hibana.engine import graph_set
from hibana.engine.graphs import capture_sizes, check_context_capacity
from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner, host_indptr
from hibana.model.dmtp_draft import BLOCK, TAIL

KINDS = ("sliding", "full")


class DmtpGraphs:
    def __init__(self, proposer, *, sizes=None, wrapper_factory=None, capture=None, pool=None, workspace=None):
        self.proposer = proposer
        model = proposer.model
        if proposer.window < BLOCK - 1:  # FlashInfer's window is measured over every key row, the block's own included
            raise ValueError(f"a window of {proposer.window} would cut the block's own rows: the paged attention needs {BLOCK - 1}")
        self.device = proposer.context.device
        self.sizes = tuple(sizes) if sizes else capture_sizes(proposer.context.max_batch)
        self.capacity = {"sliding": proposer.window + BLOCK, "full": proposer.context.max_context + BLOCK}
        cuda = self.device.type == "cuda"
        self._pool = pool if pool is not None else (torch.cuda.graph_pool_handle() if cuda else None)
        # FlashInfer's split-KV scratch, shared by every wrapper (the graphs replay one at a time)
        self._ws = workspace if workspace is not None else torch.empty(
            128 * 2**20 * max(1, -(-proposer.context.max_batch // 32)), dtype=torch.uint8, device=self.device)
        if wrapper_factory is None:
            from hibana.engine.spec_graphs import _prefill_wrapper as wrapper_factory
        self._wrapper, self._capture = wrapper_factory, capture or graph_set.capture
        geometry = dict(q_heads=proposer.model.dc.heads, kv_heads=model.kv_heads, head_dim=model.head_dim)
        self.planners = {"sliding": AttentionPlanner(AttentionGeometry(**geometry, window_left=proposer.window)),
                         "full": AttentionPlanner(AttentionGeometry(**geometry))}
        self.static: dict[int, dict] = {}
        self.graphs: dict[int, object] = {}

    @property
    def bytes(self) -> int:
        tensors = [t for st in self.static.values() for t in (st["ids"], st["positions"], st["h_mtp"], *st["rows"].values(),
                                                              *(v for kind in KINDS for k, v in st[kind].items() if torch.is_tensor(v)))]
        return self._ws.numel() + sum(t.numel() * t.element_size() for t in tensors)

    def _static(self, b: int) -> dict:
        d = self.device
        st = {"ids": torch.zeros((b, BLOCK), dtype=torch.int64, device=d),
              "positions": torch.zeros(b * BLOCK, dtype=torch.int64, device=d),
              "h_mtp": torch.zeros((b, self.proposer.model.hidden), dtype=self.proposer.model.dtype, device=d),
              "rows": {kind: torch.zeros(b * BLOCK, dtype=torch.int64, device=d) for kind in KINDS}}
        for kind in KINDS:  # one wrapper a kind of layer: a graph keeps the plan (and kernel) it was captured with
            buffers = {"qo_indptr": torch.arange(0, (b + 1) * BLOCK, BLOCK, dtype=torch.int32, device=d),
                       "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
                       "kv_indices": torch.zeros(b * self.capacity[kind], dtype=torch.int32, device=d),
                       "last_page_len": torch.ones(b, dtype=torch.int32, device=d)}
            buffers["wrapper"] = self._wrapper(self._ws, buffers)
            st[kind] = buffers
        return st

    def _plan(self, st: dict, histories: dict) -> None:
        """Plan both wrappers over each request's rows (its history, the block's rows last)."""
        b = len(histories["sliding"])
        qo = torch.arange(0, (b + 1) * BLOCK, BLOCK, dtype=torch.int32)  # host: plan() reads these without a sync
        for kind in KINDS:
            rows = histories[kind]
            check_context_capacity([len(r) for r in rows], self.capacity[kind])
            self.planners[kind].paged_prefill(st[kind]["wrapper"], qo, host_indptr([len(r) for r in rows]),
                                              torch.cat(rows).to(torch.int32), torch.ones(b, dtype=torch.int32),
                                              causal=False, guard=False)

    def attend(self, st: dict, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """One layer's attention for a bucket's planned wrappers: the block's K/V into the layer's cache at the rows of
        `st["rows"]`, then the paged prefill over each request's history. [b * 8, heads, d] -> [b, 8, heads * d]."""
        kind = "full" if self.proposer.model.dc.full(layer) else "sliding"
        keys, values = self.proposer.caches[layer]
        rows = st["rows"][kind]
        keys[rows], values[rows] = k.to(keys.dtype), v.to(values.dtype)
        out = st[kind]["wrapper"].run(q, (keys.unsqueeze(1), values.unsqueeze(1)))
        return out.reshape(st["ids"].shape[0], BLOCK, -1)

    def _block(self, st: dict):
        """The graph's body: the block through the paged attention, then the selector on rows 1..6."""
        model = self.proposer.model
        block = model.run_block(st["ids"], st["positions"], st["h_mtp"], lambda layer, q, k, v: self.attend(st, layer, q, k, v))
        return model.selector(block[:, 1:1 + TAIL], st["ids"][:, 1])

    def capture(self, log=None) -> None:
        for b in self.sizes:
            st = self._static(b)
            filler = self.proposer.pad_rows(b)  # every row a padded request: its own block rows only, a valid plan to capture
            for kind in KINDS:
                st["rows"][kind].copy_(filler[kind])
            self._plan(st, {kind: list(filler[kind].split(BLOCK)) for kind in KINDS})

            def body(st=st):
                st["candidates"], st["scores"] = self._block(st)
            self.graphs[b] = self._capture(self._pool, body)
            self.static[b] = st
            if log:
                log(f"  captured dmtp block graph for batch {b}")
        if self.device.type == "cuda":
            from hibana.kernels.draft_selection import greedy_lattice
            st = self.static[self.sizes[-1]]
            greedy_lattice(st["candidates"], st["scores"])  # compiled here, not in the first served round

    def run(self, ids, positions, h_mtp, histories: dict, rows: dict):
        """One round's blocks. ids [b, 8] (A, T1, masks), positions [b, 8], h_mtp [b, hidden]; `histories[kind]`: per
        request the cache rows its attention reads (its block's rows last), `rows[kind]`: the [b * 8] rows its block's K/V
        are written to. Returns the candidates [b, 6, k] and the lattice scores [b, 6, k, k], borrowed until the next call."""
        b = ids.shape[0]
        size = graph_set.pick(self.sizes, b)
        st = self.static[size]
        st["ids"][:b].copy_(ids)
        st["positions"][:b * BLOCK].copy_(positions.reshape(-1))
        st["h_mtp"][:b].copy_(h_mtp)
        for kind in KINDS:
            st["rows"][kind][:b * BLOCK].copy_(rows[kind])
        histories = {kind: list(histories[kind]) for kind in KINDS}
        if size > b:  # padded requests: zeros in, distinct scratch rows out (rows written by two requests would race)
            st["ids"][b:].zero_()
            st["positions"][b * BLOCK:].zero_()
            st["h_mtp"][b:].zero_()
            pad = self.proposer.pad_rows(size - b)
            for kind in KINDS:
                st["rows"][kind][b * BLOCK:].copy_(pad[kind])
                histories[kind] += list(pad[kind].split(BLOCK))
        self._plan(st, histories)
        self.graphs[size].replay()
        return st["candidates"][:b], st["scores"][:b]
