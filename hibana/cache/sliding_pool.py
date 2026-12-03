"""K/V of a target's sliding-window layers (`Target.window_layer_ids`), kept only while something reads them.

A sliding-window layer reads only the last `window` keys, so its K/V live in a pool of their own, by window page,
apart from the full layers' KV pool (`kv_pool.KvPool.sliding`). A token's page in the KV pool stays its identity
everywhere (requests, the prefix cache, the planned page lists); it holds a window page only while someone reads it:
`map[page]` is that window page on the device. The holders count references, one each:
- a running request, for its own pages among its last `window` tokens (`StateManager`, `window_held`);
- a reservation, for its pages until it is published or rolled back;
- a prefix-cache snapshot, for the `window` tokens before it, which a resume reads (`radix.RadixCache`);
- an SSD restore in flight, for the window pages it fills (`ssd.SsdTier`); those of pages already in the prefix cache
  stay unbound (`take`) until the restore lands, so a request binding them meanwhile keeps its own copy.
A window page goes back when its last holder lets go. Every call is strict: binding a bound page, referencing or
releasing an unbound one, or a full page freed while bound (`KvPool.free_ids`) is an error, not a skip.

The map's entry of a page without a window page is left as it was (always in-bounds of the window pool): kernels mask
positions outside the window to -inf, though `_attention_split` rounds its starting block down to `WINDOW_BLOCK_N` (32)
and may load up to 31 pre-window keys through stale in-bounds map entries (`kernels/inkling_attention.window_indices`
translates a forward's page lists once).
"""

from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Iterable

import torch


class SlidingPool:
    def __init__(self, num_pages: int, full_pages: int, window: int, layer_ids: Iterable[int], device: torch.device,
                 num_kv_heads: int, head_dim: int, dtype: torch.dtype, padding_rows: int = 0, rounding: tuple | None = None):
        """num_pages window pages (page 0 the dummy) and one padding page per padded graph row, for the KV pool's
        full_pages pages and its padding pages (which map to these); `rounding` as `KvPool`'s."""
        self.num_pages, self.window, self.device, self.rounding = num_pages, window, device, rounding
        self.layers = frozenset(layer_ids)
        shape = (num_pages + padding_rows, 1, num_kv_heads, head_dim)
        self.k = {i: torch.zeros(shape, dtype=dtype, device=device) for i in sorted(self.layers)}
        self.v = {i: torch.zeros(shape, dtype=dtype, device=device) for i in sorted(self.layers)}
        self.map = torch.zeros(full_pages + padding_rows, dtype=torch.int32, device=device)
        self.map[full_pages:] = torch.arange(num_pages, num_pages + padding_rows, dtype=torch.int32, device=device)
        self._of = array("i", bytes(4 * full_pages))  # host: each full page's window page (0: none)
        self._refs = array("i", bytes(4 * full_pages))  # host: its window page's holders
        self._free = list(range(num_pages - 1, 0, -1))
        self.padding_rows = padding_rows
        first = next(iter(self.k.values()), None)
        self.row_bytes = 0 if first is None else 2 * len(self.layers) * first[0].numel() * first.element_size()

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def bytes(self) -> int:
        return (self.num_pages + self.padding_rows) * self.row_bytes

    def cache(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[layer_id], self.v[layer_id]

    def write(self, layer_id: int, pages: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write [T, H, D] K/V at window pages `pages` (as `KvPool.write`)."""
        if self.rounding is not None:
            k, v = self.rounding[0](k), self.rounding[1](v)
        self.k[layer_id][pages, 0] = k.to(self.k[layer_id].dtype)
        self.v[layer_id][pages, 0] = v.to(self.v[layer_id].dtype)

    # ---- references, keyed by full page ----
    def has(self, page: int) -> bool:
        return self._of[page] != 0

    def page(self, page: int) -> int:
        """The full page's window page (0: none)."""
        return self._of[page]

    def refs(self, page: int) -> int:
        return self._refs[page]

    def any_bound(self, pages: Iterable[int]) -> bool:
        return any(map(self._of.__getitem__, pages))

    def alloc(self, pages: list[int]) -> None:
        """A window page for each full page (none may have one), held once (by the caller)."""
        assert not self.any_bound(pages), "a window page for a full page that has one"
        self.bind(pages, self.take(len(pages)))

    def take(self, n: int) -> list[int]:
        """n window pages bound to no full page: the caller fills them before it `bind`s them (or `give`s them back),
        so no reader of a full page ever finds one unfilled."""
        if n > len(self._free):
            raise MemoryError(f"sliding pool exhausted: need {n} window pages, {len(self._free)} free")
        cut = len(self._free) - n
        got = self._free[cut:]
        del self._free[cut:]
        return got

    def give(self, windows: Iterable[int]) -> None:
        """Window pages from `take` that were never bound."""
        self._free.extend(windows)

    def bind(self, pages: list[int], windows: list[int]) -> None:
        """Each full page's window page (from `take`; none may have one), held once (by the caller)."""
        assert not self.any_bound(pages), "a window page for a full page that has one"
        if not pages:
            return
        of, refs = self._of, self._refs
        for p, w in zip(pages, windows):
            of[p], refs[p] = w, 1
        self._map(pages, windows)

    def ref(self, pages: Iterable[int]) -> None:
        """One more holder of each page's window page."""
        of, refs = self._of, self._refs
        for p in pages:
            assert of[p], ("a reference on a page without a window page", p)
            refs[p] += 1

    def unref(self, pages: Iterable[int]) -> None:
        """One holder fewer of each page's window page; the last one gives it back."""
        of, refs, free = self._of, self._refs, self._free
        for p in pages:
            assert of[p] and refs[p] > 0, ("a release of a page without a window page", p)
            refs[p] -= 1
            if not refs[p]:
                free.append(of[p])
                of[p] = 0

    def retain(self, pages: list[int], donor: list[int] | None = None) -> list[int]:
        """One more holder for each full page in `pages`. A page without a window page adopts its matching page's in
        `donor` (whose one holder lets go of it and does not release it again), in one map upload; returns the adopted
        donor page ids. No bound page ever has zero holders."""
        of, refs = self._of, self._refs
        moved, dsts, wins = [], [], []
        for i, p in enumerate(pages):
            if of[p]:
                refs[p] += 1
            else:
                src = donor[i] if donor is not None and i < len(donor) else -1
                assert src >= 0 and of[src] and refs[src] == 1, ("no once-held donor window page", p, src)
                w = of[src]
                of[p], refs[p], of[src], refs[src] = w, 1, 0, 0
                moved.append(src)
                dsts.append(p)
                wins.append(w)
        if dsts:
            self._map(dsts, wins)
        return moved

    def _map(self, pages: list[int], windows: list[int]) -> None:
        """map[pages] = windows, uploaded from pinned memory without stalling the host."""
        up = torch.frombuffer(array("i", pages + windows), dtype=torch.int32)
        if self.device.type == "cuda":
            up = up.pin_memory().to(self.device, non_blocking=True)
        self.map[up[:len(pages)].long()] = up[len(pages):]

    def map_pages(self, pages: torch.Tensor) -> torch.Tensor:
        """The window pages of full `pages` (int32, on the device)."""
        return self.map.index_select(0, pages.to(torch.int32))

    def check(self, holders: Iterable[int], unbound: Iterable[int] = ()) -> None:
        """Every window page has exactly its holders (one full page per reference), is `unbound` (taken, not yet bound)
        or is free, and the device map agrees with the host."""
        want = Counter(holders)
        live = {p: w for p, w in enumerate(self._of) if w}
        assert set(want) <= set(live), ("a held page without a window page", sorted(set(want) - set(live))[:8])
        bad = [(p, self._refs[p], want[p]) for p in live if self._refs[p] != want[p]]
        assert not bad, ("window references off their holders (page, refs, holders)", bad[:8])
        owners = Counter(live.values()) + Counter(self._free) + Counter(unbound)
        assert all(c == 1 for c in owners.values()) and set(owners) == set(range(1, self.num_pages)), \
            "a window page with no owner or two"
        if live:
            keys = torch.tensor(list(live), dtype=torch.long, device=self.device)
            assert self.map[keys].tolist() == list(live.values()), "the device map is stale"
