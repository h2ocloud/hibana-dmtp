"""The DFlash2 draft's K/V for far pages (HIBANA_DRAFT_PAGES): every page on the SSD, the ones drafts read in a device pool.

A page is 64 context positions' K/V of every draft layer, the keys without RoPE: the draft's attention rotates a key at
the position it reads it at (kernels/attention_plan.AttentionGeometry.rope_theta), so a page is read in place wherever a
pick puts it. It is content addressed by the chained hash of every token up to its end (the draft K/V at a position is
a function of that prefix), so a prefix is stored once whatever request computed it, and a resumed request finds its
history without a handle.

    take    a request's newest tokens need rows -> a pool block of its own, until the page is whole
    adopt   the request completed a page -> the store takes the block over as that page (the request keeps it pinned
            while its drafts read it as recent context) and a writer thread stores it
    hold    the target picked pages for a request's next drafts -> they are pinned in the pool, those not there read
            back in the background; the drafts read the pick once every page of it is ready

The pool is the draft's K/V: `caches`, a (keys, values) pair a draft layer, each [rows, 1, kv heads, head dim], is what
the draft's attention reads through each request's row list; its first `row0` rows are the proposer's (the drafted
blocks' rows), then one block of 64 rows a page. The memory is host memory the GPU reads in place (cache.ssd.Staging; on
GB10 the device pointer is the host address), so O_DIRECT reads and writes go between the drive and the pool with no
copy: a page is one 64-row run in each layer's keys and values, and a record holds them one after the other. The file is
one slab of fixed-size records. Both evict their least recently used page: the pool one that is stored and unpinned (it
stays on the drive), the drive one nobody pins (it is gone: a request cannot pick it again).

The pages outlive the server: `pages.idx` beside the slab journals each stored page (key, record, CRC32 of its bytes)
once its write has landed, and a page that left. A restart replays it, so a prefix the SSD tier restores, or a prompt
prefilled again, finds its pages. Nothing is fsynced while serving: a read checks the CRC, so a page whose bytes did not
reach the drive is a miss, never wrong K/V.

Only the engine thread calls this module; the I/O threads only read and write the blocks they were handed.
"""
import hashlib
import os
import queue
import struct
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hibana.cache.ssd_store import ALIGN, GIB, _lock, block_hash, memory_backed

PAGE = 64  # tokens a page
MAP = 64  # pages of a slot's `PagedKV.rowmap`, a ring by page number: more than a window of them
STAGING = 16  # pool blocks picks never pin, beside those the requests' own tokens may still need (`hold`'s spare)
MAGIC = b'HBNPAGE1'
ENTRY = struct.Struct('<32sII')  # a journal entry: key, record, CRC32; record GONE: the key's page left
GONE = 0xFFFFFFFF


class Page:
    """One stored page. block: its pool block or -1; record: its slab record; pins: selections holding it in the pool;
    busy: a transfer of its block is in flight (it keeps block and record); loading: that transfer is a read, so the
    block is not readable yet; dead: no longer stored."""
    __slots__ = ('key', 'record', 'block', 'pins', 'busy', 'loading', 'dead', 'crc', 'sent', 'landed')

    def __init__(self, key, record, block, crc=None):
        self.key, self.record, self.block, self.pins, self.loading, self.dead = key, record, block, 0, False, False
        self.busy, self.crc = crc is None, crc  # a new page (no CRC yet) is busy until its write lands
        self.sent = self.landed = 0.0  # when its last transfer was handed to the I/O threads, and when it finished


def pool_pages(batch, own, picked):
    """The pool's pages unless HIBANA_DRAFT_POOL_GIB sets its size: `own` a request for its window of newest tokens
    (what the draft reads without far pages; with a pick it keeps fewer, the recent ones, and the pick's instead), and
    room for two picks on their way in."""
    return batch * own + 2 * picked


class Timing:
    """Count, mean and maximum of a run of durations, as running numbers: the server reads its statistics every step."""

    def __init__(self):
        self.n, self.total, self.longest = 0, 0.0, 0.0

    def append(self, seconds):
        self.n, self.total, self.longest = self.n + 1, self.total + seconds, max(self.longest, seconds)

    def summary(self):
        """In milliseconds."""
        return {'n': self.n, 'mean': round(1e3 * self.total / self.n, 3), 'max': round(1e3 * self.longest, 3)} if self.n else {'n': 0}


def chain(identity, tokens, parent=None):
    """The hash after each whole page of `tokens`, continuing from `parent` (None: the start of a context)."""
    h = hashlib.sha256(b'draft-pages' + repr(identity).encode()).digest() if parent is None else parent
    out = []
    for i in range(0, len(tokens) - PAGE + 1, PAGE):
        h = block_hash(h, tokens[i:i + PAGE])
        out.append(h)
    return out, h


class DraftPages:
    def __init__(self, directory, identity, shape, pool_bytes, ssd_bytes, device, *, rows=0, readers=4, writers=2):
        """shape: one page's [layers, 2 (K, V), PAGE, kv heads, head dim] of BF16. rows: the K/V rows the caller keeps
        before the pool's in `caches`. identity: what the pages' K/V depend on beside the tokens (the draft, its
        target); a file written under another starts empty."""
        from hibana.cache.ssd import Staging
        self.shape, self.device = tuple(shape), device
        layers, _, _, heads, dim = self.shape
        self.planes = 2 * layers  # a layer's keys, then its values
        self.chunk = PAGE * heads * dim * 2  # a page's bytes in one of them
        self.stride = self.planes * self.chunk
        if self.chunk % ALIGN:
            raise ValueError(f"a draft page's {self.chunk} bytes a layer are not a multiple of the drive's {ALIGN}-byte blocks")
        if (fs := memory_backed(directory)) is not None:
            raise OSError(f"{directory} is on {fs}: the draft pages would sit in memory; set HIBANA_SSD_DIR to a directory on the NVMe")
        self.dir = Path(directory) / 'draft-pages'
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)  # the pages are the user's prompts: their own
        if self.dir.is_symlink() or self.dir.stat().st_uid != os.getuid():
            raise OSError(f"{self.dir} is not this user's own directory")
        _lock(self.dir, directory)  # one server a directory, as the SSD store
        flags = os.O_RDWR | os.O_CREAT
        try:
            self.fd = os.open(self.dir / 'pages.bin', flags | getattr(os, 'O_DIRECT', 0), 0o600)
        except OSError:  # a filesystem that refuses O_DIRECT: through the page cache
            self.fd = os.open(self.dir / 'pages.bin', flags, 0o600)
        # never fill the drive: what the file holds plus the free space beyond a reserve (a tenth of the drive, at most
        # 64 GiB), as the SSD tier budgets itself
        from hibana.distributed import all_reduce_min
        fs = os.statvfs(self.dir)
        room = os.fstat(self.fd).st_blocks * 512 + max(0, fs.f_bavail * fs.f_frsize - min(fs.f_blocks * fs.f_frsize // 10, 64 * GIB))
        self.blocks = pool_bytes // self.stride
        self.records = all_reduce_min(max(0, min(ssd_bytes, room)) // self.stride)[0]
        self.row0 = -(-rows // PAGE) * PAGE  # whole pages, so every block's run starts on a drive block
        self.rows = self.row0 + self.blocks * PAGE
        self.staging = Staging(self.planes * self.rows * heads * dim * 2, device)
        planes = self.staging.base.view(torch.bfloat16).view(layers, 2, self.rows, 1, heads, dim)
        self.caches = [(planes[layer, 0], planes[layer, 1]) for layer in range(layers)]
        self.view = self.staging.view
        self.pages = OrderedDict()  # key -> Page, least recently used first
        self.resident = OrderedDict()  # pages holding a pool block, least recently used first
        self.free_blocks = list(range(self.blocks - 1, -1, -1))
        self.unsynced = []  # (event, pages): sealed copies the GPU may not have finished, not yet handed to a writer
        self.done = queue.SimpleQueue()
        self.inflight = self.pinned = 0  # transfers in flight; pages a pick or a request's recent context pins
        self.owned = 0  # blocks requests hold outside the store: their newest, incomplete pages
        # reads have their own threads: in one queue a pick's read waits behind a prefill's writes for a thread
        self.readers = ThreadPoolExecutor(readers, thread_name_prefix='hibana-draft-pages-read')
        self.writers = ThreadPoolExecutor(writers, thread_name_prefix='hibana-draft-pages-write')
        self.epoch = 0  # bumped when a page dies: requests then recheck what they hold
        self.sealed = self.shared = self.unstored = self.reads = self.pool_evictions = self.ssd_evictions = self.errors = 0
        self.waits, self.blocked = 0, 0.0  # times, and seconds, the engine thread waited for a transfer
        # per transfer: a read's wait for an I/O thread, its pread, its CRC check, and all of it from the hand-off to
        # the bytes in the pool; a write's CRC and its pwrite
        self.timing = {name: Timing() for name in ('read_queue', 'read_io', 'read_crc', 'read_total', 'write_crc', 'write_io')}
        self.restored = self._replay(hashlib.sha256(repr((identity, self.shape)).encode()).digest())
        self.free_records = sorted(set(range(self.records)) - {page.record for page in self.pages.values()}, reverse=True)

    def _replay(self, identity):
        """Open the journal: the pages a previous server stored under this identity (in the order it stored them, the
        least recent first), rewritten without the entries of pages that left. Returns how many."""
        path, head = self.dir / 'pages.idx', MAGIC + identity
        owner = {}  # record -> (key, crc)
        try:
            data = path.read_bytes()
        except OSError:
            data = b''
        if data[:len(head)] == head:
            where = {}
            for at in range(len(head), len(data) - ENTRY.size + 1, ENTRY.size):
                key, record, crc = ENTRY.unpack_from(data, at)
                if (old := where.pop(key, None)) is not None:
                    owner.pop(old, None)
                if record != GONE and record < self.records:
                    if (evicted := owner.pop(record, None)) is not None:
                        where.pop(evicted[0], None)
                    owner[record], where[key] = (key, crc), record
        else:
            os.ftruncate(self.fd, 0)  # another draft's or format's pages
        from hibana.distributed import broadcast_pyobj, common_values, get_tp_info
        if get_tp_info().size > 1:  # tensor-parallel ranks keep only keys every rank has, in rank 0's order
            keep = set(common_values([key for key, _ in owner.values()]))
            by_key = {key: (record, crc) for record, (key, crc) in owner.items() if key in keep}
            for key in broadcast_pyobj(list(by_key)):
                record, crc = by_key[key]
                self.pages[key] = Page(key, record, -1, crc)
        else:
            for record, (key, crc) in owner.items():  # dict order: each record's last entry, oldest first
                self.pages[key] = Page(key, record, -1, crc)
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(head + b''.join(ENTRY.pack(page.key, page.record, page.crc) for page in self.pages.values()))
        temporary.replace(path)
        self.journal = open(path, 'ab')
        return len(self.pages)

    @property
    def bytes(self):
        return self.staging.nbytes

    def drain(self):
        """Shutdown, the engine stopped: every sealed page reaches the drive and the journal."""
        while self.unsynced or self.inflight:
            self.poll(wait=True)
        self.journal.flush()
        os.fsync(self.journal.fileno())
        os.fsync(self.fd)

    def close(self):
        self.drain()
        self.readers.shutdown(wait=True)
        self.writers.shutdown(wait=True)
        self.journal.close()
        self.caches = None
        self.staging.close()
        os.close(self.fd)

    # ---- I/O threads ----
    def _spans(self, block):
        """The block's 64 rows in each layer's keys and values, in the record's order."""
        first, row = self.row0 + block * PAGE, self.chunk // PAGE
        return [self.view[(plane * self.rows + first) * row:(plane * self.rows + first) * row + self.chunk] for plane in range(self.planes)]

    @staticmethod
    def _crc(spans):
        crc = 0
        for span in spans:
            crc = zlib.crc32(span, crc)
        return crc

    def _transfer(self, page, write):
        spans, offset = self._spans(page.block), page.record * self.stride
        ok, began = True, time.perf_counter()
        middle = began
        try:
            if write:
                page.crc = self._crc(spans)
                middle = time.perf_counter()
            done = 0
            while done < self.stride:
                first, inside = divmod(done, self.chunk)
                k = (os.pwritev if write else os.preadv)(self.fd, [spans[first][inside:], *spans[first + 1:]], offset + done)
                if k <= 0:
                    raise OSError('short transfer')
                done += k
            if not write:
                middle = time.perf_counter()
                ok = self._crc(spans) == page.crc  # a read of bytes that never reached the drive is a miss
        except Exception:  # whatever failed, the engine thread must hear of it: it counts transfers in flight
            ok = False
        self.done.put((page, ok, write, began, middle, time.perf_counter()))

    def _submit(self, page, write):
        self.inflight += 1
        page.sent = time.perf_counter()
        (self.writers if write else self.readers).submit(self._transfer, page, write)

    # ---- engine thread ----
    def poll(self, wait=False):
        """Hand finished copies to the writers and take finished transfers. wait: block until one more transfer lands."""
        while self.unsynced and (wait or self.unsynced[0][0] is None or self.unsynced[0][0].query()):
            event, pages = self.unsynced.pop(0)
            if event is not None:
                event.synchronize()
            for page in pages:
                self._submit(page, True)
        logged = False
        while self.inflight:
            try:
                if wait:
                    started = time.perf_counter()
                    page, ok, wrote, began, middle, ended = self.done.get()
                    self.waits, self.blocked = self.waits + 1, self.blocked + time.perf_counter() - started
                else:
                    page, ok, wrote, began, middle, ended = self.done.get_nowait()
            except queue.Empty:
                break
            wait = False
            self.inflight -= 1
            page.busy = page.loading = False
            page.landed, t = ended, self.timing
            if wrote:
                t['write_crc'].append(middle - began)
                t['write_io'].append(ended - middle)
            else:
                t['read_queue'].append(began - page.sent)
                t['read_io'].append(middle - began)
                t['read_crc'].append(ended - middle)
                t['read_total'].append(ended - page.sent)
            if not ok:
                self.errors += 1
                self._drop(page)
            elif wrote and not page.dead:
                self.journal.write(ENTRY.pack(page.key, page.record, page.crc))
                logged = True
        if logged:
            self.journal.flush()

    def _release(self, page):
        if self.resident.get(page.key) is page:  # a dead page's key may be stored again by now
            del self.resident[page.key]
        self.free_blocks.append(page.block)
        page.block = -1

    def _drop(self, page):
        """The page leaves the store: evicted from the drive, or its transfer failed. A pinned one keeps its block until
        its selections let go (`unpin`); they stop reading it at once (`ready`)."""
        page.dead = True
        del self.pages[page.key]
        self.free_records.append(page.record)
        if page.crc is not None:  # journaled, or about to be: it left
            self.journal.write(ENTRY.pack(page.key, GONE, 0))
        if page.block >= 0 and not page.pins:
            self._release(page)
        self.epoch += 1

    def _idle(self, cache):
        """The least recently used page of `cache` nobody pins or transfers, first waiting for a transfer if every
        candidate is in one. None when every page is pinned."""
        while True:
            page = next((p for p in cache.values() if not p.pins and not p.busy), None)
            if page is not None or not (self.inflight or self.unsynced):
                return page
            self.poll(wait=True)

    def _block(self):
        """A pool block, evicting the least recently used stored page nobody pins (picks leave STAGING such blocks). None
        when none is left: a seal of more pages at once than that."""
        if not self.free_blocks:
            page = self._idle(self.resident)
            if page is None:
                return None
            self._release(page)
            self.pool_evictions += 1
        return self.free_blocks.pop()

    def _record(self):
        if not self.free_records:
            page = self._idle(self.pages)
            if page is None:
                return None
            self._drop(page)
            self.ssd_evictions += 1
        return self.free_records.pop()

    def get(self, key):
        page = self.pages.get(key)
        if page is not None:
            self.pages.move_to_end(key)
        return page

    def block_rows(self, blocks):
        """The first of each block's 64 rows in `caches`."""
        return self.row0 + blocks * PAGE

    def take(self):
        """A block of the request's own, for its newest tokens (`adopt` when the page is whole, or `give` it back)."""
        block = self._block()
        if block is None:
            raise RuntimeError('the draft page pool is full of pinned pages: raise HIBANA_DRAFT_POOL_GIB')
        self.owned += 1
        return block

    def give(self, block):
        self.free_blocks.append(block)
        self.owned -= 1

    def adopt(self, key, block):
        """The request filled its `block` with the whole page `key`: the store takes the block over as that page,
        pinned once for the request. Returns (page, new): new pages go to `store()` once their rows are queued. None
        when the request keeps the block as its own copy: the page is in the pool already (or being read into it), or
        the drive has no room."""
        page = self.get(key)
        if page is None:
            record = self._record()
            if record is None:
                self.unstored += 1
                return None
            page = self.pages[key] = self.resident[key] = Page(key, record, block)
            self.sealed += 1
        else:
            self.shared += 1
            if page.dead or page.busy or page.block >= 0:
                return None
            page.block = block  # it was on the drive only: these rows are its copy in the pool now
            self.resident[key] = page
        self.owned -= 1
        self.pinned += not page.pins
        page.pins += 1
        return page, page.crc is None

    def store(self, new):
        """The new pages `adopt` returned: write them out once the GPU has run the kernels that filled their rows. The
        blocks are readable by kernels queued after those meanwhile."""
        if new:
            event = None
            if self.device.type == 'cuda':
                event = torch.cuda.Event()
                event.record()
            self.unsynced.append((event, new))

    def hold(self, pages, spare=0):
        """Pin the pages in the pool for a pick and start reading back those that are not there. False, with nothing
        pinned, if a page is gone or the pick would leave fewer than STAGING + `spare` blocks free of pins and of
        requests' own (spare: what the requests may still take for their newest tokens). A block changes hands only
        while unpinned, and callers unpin only after a device sync, so no queued kernel still reads a block a transfer
        rewrites."""
        new = sum(not page.pins for page in pages)
        if any(page.dead for page in pages) or self.pinned + self.owned + new > self.blocks - STAGING - spare:
            return False
        for page in pages:
            self.pinned += not page.pins
            page.pins += 1
        for page in pages:
            if page.block >= 0:
                self.resident.move_to_end(page.key)
                continue
            page.block, page.busy, page.loading = self._block(), True, True
            self.resident[page.key] = page
            self.reads += 1
            self._submit(page, False)
        return True

    @staticmethod
    def ready(pages):
        """Whether kernels can read every page from the pool now."""
        return all(not p.dead and p.block >= 0 and not p.loading for p in pages)

    def unpin(self, pages):
        for page in pages:
            page.pins -= 1
            self.pinned -= not page.pins
            if page.dead and not page.pins and page.block >= 0:
                self._release(page)

    def stats(self):
        return {'pool_blocks': self.blocks, 'pool_used': len(self.resident) + self.owned, 'pool_pinned': self.pinned, 'pool_owned': self.owned,
                'page_bytes': self.stride, 'stored': len(self.pages),
                'records': self.records, 'sealed': self.sealed, 'shared': self.shared, 'unstored': self.unstored, 'reads': self.reads,
                'pool_evictions': self.pool_evictions, 'ssd_evictions': self.ssd_evictions, 'errors': self.errors,
                'restored': self.restored, 'waits': self.waits, 'blocked_ms': round(self.blocked * 1e3, 1),
                'transfers_ms': {name: timing.summary() for name, timing in self.timing.items()}}


class PagedKV:
    """The requests' own draft K/V in the page pool, for the drafter that reads picked pages: where the sliding-window
    drafter keeps a ring a request, here a request holds a block a page of its newest tokens. `ensure` gives it blocks
    as its context grows, `adopt` hands the whole pages to the store (the request keeps them pinned), `trim` lets go of
    those its drafts no longer read, and `rows` are the rows of a span of positions for the attention's row list.
    A request's state carries `blocks` {page: block}, `kept` {page: the store's Page} and `held` (its pick, or None)."""

    def __init__(self, store, batch, k, window, recent, device):
        self.store, self.k, self.window, self.recent, self.device = store, k, window, recent, device
        self.pad = self.unread(batch, k)
        # the pages of its own a request keeps: its window of newest tokens (whatever its alignment, and the page the
        # coming round's tokens may start), or with a pick only its recent tokens
        self.own_pages, self.recent_pages = window // PAGE + 2, recent // PAGE + 2
        self.map = max(MAP, 1 << self.own_pages.bit_length())  # ring by page number: at least MAP and strictly > own_pages
        # each slot's page number -> the first row of its block, for the rows a captured feedback pass writes; slot 0
        # (a padded request, an unaccepted row) points at the unread rows
        self.rowmap = torch.zeros((batch + 1, self.map), dtype=torch.int64, device=device)
        self.active = {}  # slot -> the request's state

    @staticmethod
    def unread(batch, k):
        """Rows no draft reads, at the start of the K/V: a graph's padded requests and a round's unaccepted rows are
        written there."""
        return -(-max(batch * (k + 1), PAGE) // PAGE) * PAGE

    @classmethod
    def head_rows(cls, batch, k):
        """The K/V rows before the pool's: the unread ones, then each slot's k + 1 for the block it drafts."""
        return cls.unread(batch, k) + (batch + 1) * (k + 1)

    def drafted(self, slot, steps):
        """The slot's rows for a block of `steps` drafted positions."""
        return self.pad + slot * (self.k + 1) + np.arange(steps)

    def ensure(self, state, start, end):
        """Blocks of the request's own for the pages of positions start .. end - 1 it has none for."""
        new = [page for page in range(start // PAGE, (end - 1) // PAGE + 1) if page not in state.blocks]
        if new:
            for page in new:
                state.blocks[page] = self.store.take()
            self.rowmap[state.slot, torch.tensor([page % self.map for page in new], device=self.device)] = torch.tensor(
                [self.store.block_rows(state.blocks[page]) for page in new], device=self.device)

    def rows(self, state, start, end):
        """The rows of the request's own K/V at positions start .. end - 1 (int64, on the host)."""
        positions = np.arange(start, end)
        first = np.array([self.store.block_rows(state.blocks[page]) for page in range(start // PAGE, max(end - 1, start) // PAGE + 1)])
        return first[positions // PAGE - start // PAGE] + positions % PAGE

    def device_rows(self, slots, positions):
        """The same for device tensors of slots and positions, inside a captured graph (`ensure` ran before it)."""
        return self.rowmap.view(-1)[slots * self.map + positions // PAGE % self.map] + positions % PAGE

    def adopt(self, state, first, keys):
        """The request completed the pages first, first + 1, ... (`keys`): the store adopts their blocks where they
        are and a writer thread stores them. Returns the Page of each for `state.stored`: None for one that is not
        stored; a page the request does not hold whole (a resumed request's history, or one the pool has from an
        earlier request) is looked up."""
        pages, new = [], []
        for number, key in enumerate(keys, first):
            block = state.blocks.get(number)
            adopted = self.store.adopt(key, block) if block is not None and number * PAGE >= state.low else None
            if adopted is None:
                pages.append(self.store.get(key))
            else:
                pages.append(adopted[0])
                state.kept[number] = adopted[0]
                if adopted[1]:
                    new.append(adopted[0])
        self.store.store(new)
        return pages

    def trim(self, state):
        """Let go of the request's own pages its drafts no longer read: those before its window of newest tokens, or
        with a pick before its recent tokens. A page the store adopted stays in the pool until its block is needed."""
        first = (state.end - (self.window if state.held is None else self.recent)) // PAGE
        for page in [page for page in state.blocks if page < first]:
            block, kept = state.blocks.pop(page), state.kept.pop(page, None)
            if kept is None:
                self.store.give(block)
            else:
                self.store.unpin([kept])

    def spare(self, free):
        """The blocks the requests, and those `free` more slots may admit, can still take for their own pages: picks
        leave them free (`DraftPages.hold`)."""
        return free * self.own_pages + sum(
            max(0, (self.own_pages if state.held is None else self.recent_pages) - len(state.blocks)) for state in self.active.values())

    def release(self, state):
        for page, block in state.blocks.items():
            if page in state.kept:
                self.store.unpin([state.kept[page]])
            else:
                self.store.give(block)
        state.blocks, state.kept = {}, {}
        self.active.pop(state.slot, None)
