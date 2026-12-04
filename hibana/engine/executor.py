"""Single-process executor: ledger-sized pools, radix prefix cache, prefill with
cached prefixes and state checkpoints, batched decode, CUDA graphs, generate."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from hibana.target import Target
from hibana.distributed import all_reduce_min, get_tp_info
from hibana.engine.debug import debug_sync
from hibana.engine.context import ForwardContext
from hibana.engine.graphs import DecodeGraphs
from hibana.engine.request import Request, State
from hibana.engine.grammar import sample_masks
from hibana.engine.media import Encoder, check as check_media, text_ids
from hibana.engine.mrope import NO_IMAGES, RopeLayout
from hibana.engine.sampling_rng import request_seed
from hibana.engine.sampler import InvalidRequest, Sampler, SamplingParams
from hibana.cache.kv_pool import KV_DTYPE, KvPool
from hibana.cache.ledger import Ledger, after_plan_bytes
from hibana.cache.radix import RadixCache
from hibana.cache.snapshot import GRID
from hibana.cache.request_state import StateManager
from hibana.engine.contracts import Proposer, ProposerContext, VerifiedFeatures
from hibana.engine.profile import ServingProfile
from hibana.engine.upload import upload
from hibana.cache.state_pool import StatePool
if TYPE_CHECKING:
    from hibana.model.qwen38 import Qwen38

PREFIX_ATTENTION_MIN = 1024  # cached prefix pages from which a 27B prefill's prefix attention runs verify_attn.cu


@dataclass
class PrefillBatch:
    chunks: list[tuple[Request, int]]
    ids: torch.Tensor
    context: ForwardContext
    started: float


class Executor:
    timing = False  # benchmarks set True: synchronize to attribute prefill wall time (class attribute: test executors skip __init__)
    extras = None  # the model's forward side inputs (`forward_extras()`, e.g. Flash-Next's); class attribute for the same reason
    vision, images = None, None  # the model's image input (engine/contracts.VisionEncoder) and its `media.Encoder`, likewise
    mrope = False  # image tokens rotate by 2-D positions (engine/mrope.py), likewise

    def __init__(self, model: Qwen38, num_pages: int | None = None, num_slots: int | None = None, max_batch: int = 4, use_cache: bool = True, log=None, max_context: int | None = None, spec_config=None):
        self.target: Target = model.target
        from hibana.engine.config import current
        if self.target.kv_formats is not None and current().kv_format not in self.target.kv_formats:
            raise ValueError(f"{self.target.name} supports HIBANA_KV_FORMAT=" + ", ".join(self.target.kv_formats)
                             + f" only ({current().kv_format} is not supported for it yet)")
        max_context = self.target.context_length if max_context is None else max_context
        self.profile = ServingProfile(max_context=max_context, max_batch=max_batch, chunk_size=self.target.prefill_chunk,
                                      solo_chunk_size=self.target.solo_prefill_chunk)
        import flashinfer

        self.max_context = max_context
        self.model = model
        self.device = model.device
        self.extras = model.forward_extras()  # what the model's forwards need beyond the context (None for the 27B)
        self.vision = getattr(model, "vision", None)  # optional: engine/contracts.VisionEncoder
        self.images = Encoder(self.vision, self.device) if self.vision is not None else None
        self.mrope = self.vision is not None and self.vision.mrope
        from hibana.kernels import builds
        builds.wait(log)  # before the plan reads MemAvailable: compilers still running are not memory the pools give up
        self.ledger = Ledger(target=self.target)
        self.ledger.record_cuda_allocated("weights")
        from hibana.cache.ssm_format import SsmFormat
        self.ssm_format = SsmFormat.from_config(current())  # recurrent state storage (HIBANA_SSM_STATE)
        state_bytes = self.ssm_format.state_bytes_per_slot(self.target)
        cfg = current()
        # A target's sliding-window layers keep their K/V in a sliding pool (cache/sliding_pool.py): the KV pool's pages hold
        # the full layers' K/V only, and
        # every state slot is planned with the window behind it (a snapshot resumes only with it, and a running
        # request reads one), plus the window pages a step's reservations and prefill rows take.
        from hibana.engine.graphs import capture_sizes
        from hibana.proposers.factory import MAX_DEPTHS
        width = max(MAX_DEPTHS.values()) + 1  # the widest verify block any proposer may use
        window_bytes, plan_page_bytes, slot_bytes, window_step = 0, None, state_bytes, 0
        if self.target.window_layer_ids:
            if cfg.kv_format == "nvfp4":
                raise ValueError(f"{self.target.name}'s sliding pool serves FP8 or simulated KV formats (HIBANA_KV_FORMAT)")
            plan_page_bytes = self.target.split_kv_bytes()[0]
            window_bytes = self.target.split_kv_bytes(1 if cfg.kv_format == "fp8" else 2)[1]  # the screens' BF16 pages
            slot_bytes = state_bytes + self.target.sliding_window * window_bytes
            window_step = max_batch * width + max(self.profile.prefill_budget, self.profile.chunk_size, self.profile.solo_chunk_size)

        def after_pools(cache_slots):
            """Bytes allocated after the pools (the drafter's, sized by the slots it may retain features for, and the SSD
            tier's staging) and extra bytes per KV page."""
            future, extra_page = 0, 0
            if spec_config is not None:
                from hibana.cache.spec_budget import budget
                future, extra_page = budget(spec_config, max_batch, cache_slots=cache_slots, target=self.target)
            if cfg.ssd:  # the SSD tier pins its staging buffers in the DRAM the pools come from: plan around them
                from hibana.cache.ssd import SsdTier
                future += SsdTier.memory_bound(self.target, cfg.ssd_block_tokens, extra_page, **cfg.ssd_buffers,
                                               window_bytes=self.target.sliding_window * window_bytes)
            # and what this executor allocates after the pools: workspaces, CUDA graphs, first-use allocations, activations
            # and the image encoder's side-stream blocks, which the forwards' stream does not reuse
            encode = self.vision.workspace_bytes if self.vision is not None else 0
            return future + sum(after_plan_bytes(max_batch, self.target).values()) + encode + window_step * window_bytes, extra_page

        # the state slots an SSD restore can lock beyond the running requests' (the startup slot floor counts them)
        restore_slots = 0
        if cfg.ssd and use_cache:
            from hibana.cache.ssd import RESTORE_SLOTS as restore_slots
        # the slots the plan is first sized for: its target of 96, or the slot floor
        guess = num_slots or max(96, 2 * max_batch + 1 + restore_slots)
        future, extra_page = after_pools(guess)
        plan = None
        planned_pages = num_pages is None
        if num_pages is None or num_slots is None:
            plan = self.ledger.plan(max_running=max_batch, context_len=max_context, future_bytes=future, extra_page_bytes=extra_page,
                                    state_bytes_per_slot=slot_bytes, restore_slots=restore_slots, kv_bytes_per_token=plan_page_bytes)
            if num_slots is None and plan.state_slots > guess:
                # more slots than the drafter was budgeted for (DFlash2 keeps a feature window per slot): budget the
                # plan's slots and plan again; the larger budget can only give fewer slots, which it still covers
                future, extra_page = after_pools(plan.state_slots)
                plan = self.ledger.plan(max_running=max_batch, context_len=max_context, future_bytes=future,
                                        extra_page_bytes=extra_page, state_bytes_per_slot=slot_bytes,
                                        restore_slots=restore_slots, kv_bytes_per_token=plan_page_bytes)
            num_pages = num_pages or plan.kv_tokens
            num_slots = num_slots or plan.state_slots
        num_pages, num_slots = all_reduce_min(num_pages, num_slots)  # tensor-parallel ranks admit and evict alike
        if type(num_pages) is not int or num_pages < 2 or type(num_slots) is not int or num_slots < 2:
            raise ValueError("pools need at least one usable entry plus the reserved dummy entry")
        kv_dtype, rounding, nvfp4 = KV_DTYPE, None, False
        kv_token_bytes = plan_page_bytes or self.target.kv_bytes_per_token
        if cfg.kv_format == "nvfp4":
            # 4.5 bits a value (codes and scales) where FP8 takes 8: the memory planned for FP8 pages holds more of
            # them (the 27B 16/9; Flash-Next ~1.4, its BF16 index keys unchanged)
            nvfp4 = True
            kv_token_bytes = self.target.nvfp4_kv_bytes_per_token
            if planned_pages and not cfg.kv_pool_tokens:
                num_pages = num_pages * (self.target.kv_bytes_per_token + extra_page) // (kv_token_bytes + extra_page)
        elif cfg.kv_format != "fp8":
            # An accuracy screen: a BF16 pool whose writes round through the screened format, in the FP8 pool's memory
            from hibana.kernels.kv_fp4 import SIMULATED
            if cfg.kv_format not in SIMULATED:
                raise ValueError(f"HIBANA_KV_FORMAT must be fp8 or one of {', '.join(SIMULATED)}")
            if cfg.ssd:
                raise ValueError("a simulated KV format screens a target without the SSD tier (HIBANA_SSD=0)")
            kv_dtype, rounding, num_pages = torch.bfloat16, SIMULATED[cfg.kv_format], num_pages // 2
            kv_token_bytes *= kv_dtype.itemsize
        from hibana.cache.ledger import check_load_headroom
        # a window per state slot and a step's reservations and prefill rows (the plan counted both)
        window_pages = num_slots * self.target.sliding_window + window_step + 1 if self.target.window_layer_ids else 0
        # the pools and everything allocated after them must leave the floor: an explicit HIBANA_KV_POOL_TOKENS is held
        # to the same rule as a planned pool
        try:
            check_load_headroom(num_pages * (kv_token_bytes + extra_page) + num_slots * slot_bytes + future)
        except MemoryError as exc:
            if plan is not None and not planned_pages and num_pages != plan.kv_tokens:
                raise MemoryError(f"{exc}: HIBANA_KV_POOL_TOKENS={num_pages} leaves less than the plan's headroom; "
                                  f"the plan alone gives {plan.kv_tokens} KV tokens") from None
            raise
        # One write-only page per padded graph row: the widest bucket's padding times the widest verify block any
        # proposer may use (speculation can be enabled after construction).
        self.kv_pool = KvPool(num_pages, self.device, target=self.target, padding_rows=(max(capture_sizes(max_batch)) - 1) * width,
                              dtype=kv_dtype, rounding=rounding, nvfp4=nvfp4, window_pages=window_pages)
        model.register_pages(self.kv_pool)  # per-page rows beyond K/V, e.g. Flash-Next's sparse-attention index keys (KvPool.page_aux)
        self.ledger.record_cuda_allocated("kv_pool")
        self.state_pool = StatePool(num_slots, self.device, target=self.target, ssm_format=self.ssm_format)
        model.register_state(self.state_pool)  # per-slot state beyond the GDN's, e.g. the PLE convolution window (StatePool.aux)
        self.ledger.record_cuda_allocated("state_pool")
        cache = RadixCache(self.kv_pool, self.state_pool, self.device) if use_cache else None
        self.state = StateManager(self.kv_pool, self.state_pool, cache)
        self.sampler = Sampler(self.device)
        self.max_batch = max_batch
        self._ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        # The CUDA-core decode kernel rejects GQA group size 6 (24/4 heads); the
        # tensor-core path is what the reference runs for this model too.
        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(self._ws, "NHD", use_tensor_cores=True)
        wide = max(1, -(-max_batch // 64))  # FlashInfer's scratch grows with the rows: two batches of 64 need twice
        self._prefill_ws = torch.empty(256 * 1024 * 1024 * wide, dtype=torch.uint8, device=self.device)
        self._paged_prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self._prefill_ws, "NHD")
        # Eager verification plans its own wrapper: plan() uploads from a pinned buffer
        # asynchronously, so one wrapper shared with prefill could be re-planned in the same
        # scheduler step before the GPU read the previous plan.
        self._verify_ws = torch.empty(128 * 1024 * 1024 * wide, dtype=torch.uint8, device=self.device)
        self._verify_prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self._verify_ws, "NHD")
        self.ledger.record_cuda_allocated("workspaces")
        self.graphs: DecodeGraphs | None = None
        self.use_graphs = False
        self.spec = None
        if log:
            after = after_plan_bytes(max_batch, self.target)
            log("  counted after the pools: " + ", ".join(f"{k.replace('_', ' ')} {v / 2**30:.2f}" for k, v in after.items())
                + f" GiB; floor {self.ledger.floor_bytes / 2**30:.0f} GiB")
            if (sliding := self.kv_pool.sliding) is not None:
                log(f"  sliding pool: {sliding.num_pages} window pages of {len(sliding.layers)} sliding-window layers "
                    f"({sliding.bytes / 2**30:.2f} GiB); the KV pool {len(self.kv_pool.layer_ids)} layers")
            log(f"  pools: {num_pages} KV pages ({self.kv_pool.bytes / 2**30:.2f} GiB), {num_slots} state slots ({num_slots * self.state_pool.bytes_per_slot / 2**30:.2f} GiB, {self.ssm_format.describe()} recurrent state)")
        if spec_config is not None:
            self.enable_spec(spec_config.depth, log=log, proposer=spec_config.name, state_strategy=spec_config.state_strategy,
                             draft_precision=spec_config.draft_precision, draft_dir=spec_config.draft_dir)

    @property
    def attention(self):
        """The planner for every target attention call: prefill, decode and verification, eager and graph-bound."""
        planner = self.__dict__.get("_attention")
        if planner is None:  # built on first use (test executors skip __init__)
            from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
            planner = self._attention = AttentionPlanner(AttentionGeometry.of_target(self.target, self.kv_pool.page_size, getattr(self.kv_pool, "dtype", KV_DTYPE)))
        return planner

    @property
    def cache(self):
        return self.state.cache

    @cache.setter
    def cache(self, value):
        self.state.cache = value

    def _features_wanted(self):
        """Target features to compute: the installed proposer's, else none."""
        spec = getattr(self, "spec", None)  # test doubles bypass __init__
        return spec.proposer.requirements.features if spec is not None else None

    def enable_spec(self, k: int = 3, log=None, *, proposer: str = "mtp", state_strategy: str = "snapshots", draft_precision: str = 'bf16',
                    draft_dir: str | None = None) -> None:
        """Select the adapter and its numerical profile once, before capture."""
        if self.graphs is not None or self.spec is not None:
            raise ValueError("enable speculation once, before graph capture")
        from hibana.cache.spec_budget import SpecConfig, budget
        from hibana.cache.ledger import check_load_headroom
        fixed, per_page = budget(SpecConfig(proposer, k, state_strategy, draft_precision, draft_dir), self.max_batch,
                                 cache_slots=self.state_pool.num_slots, target=self.target)
        if proposer == "dspark":  # the KV pool already holds its context rows (`register_pages` at load)
            per_page = 0
        after = after_plan_bytes(self.max_batch, self.target)
        check_load_headroom(fixed + per_page * self.kv_pool.num_pages + after["graphs"] + after["first_use"] + after["activations"])
        context = ProposerContext(self.device, self.max_batch, self.max_context)
        from hibana.proposers.factory import create
        adapter = create(proposer, k, self.model, context, self.kv_pool.num_pages, draft_precision=draft_precision, draft_dir=draft_dir,
                         padding_rows=self.kv_pool.padding_rows)
        self.set_proposer(adapter, state_strategy=state_strategy)
        self.ledger.record_cuda_allocated("proposer_and_verify")
        if log:
            log(f"  proposer: {adapter.requirements.name}, persistent {adapter.requirements.persistent_bytes / 2**30:.2f} GiB, verify buffers {self.spec.bytes / 2**30:.2f} GiB, k={k}"
                + (f", draft {draft_dir}" if draft_dir else ""))

    def set_proposer(self, proposer: Proposer, *, state_strategy: str = "snapshots") -> None:
        from hibana.engine.spec import SpecDecoder
        if self.graphs is not None or self.spec is not None:
            raise ValueError("select a proposer once, before graph capture")
        if proposer.context != ProposerContext(self.device, self.max_batch, self.max_context):
            raise ValueError("proposer context does not match executor")
        limit = proposer.requirements.max_depth
        if type(proposer.k) is not int or not 1 <= proposer.k <= limit:
            raise ValueError("unsupported proposal width")
        if any(type(i) is not int or not 0 <= i < self.target.num_layers for i in proposer.requirements.features.layers):
            raise ValueError("invalid target feature layer")
        from hibana.engine.contracts import check_capabilities
        check_capabilities(proposer)
        caps = proposer.requirements.capabilities
        if caps.checkpoint_cache and self.cache is not None:
            proposer.bind_checkpoint_cache(self.state_pool)
        if getattr(proposer, "pages", False):  # DFlash2 far pages are ranked against the target's cached keys
            proposer.bind_kv_pool(self.kv_pool)
        self.spec = SpecDecoder(self, proposer, state_strategy)

    def variant(self, seqs) -> str:
        """The graph variant a decode or verification batch needs: "dense" unless the model's side inputs say
        otherwise (Flash-Next past its indexer budget: "selecting", or the eager path when not captured)."""
        return self.extras.variant(seqs) if self.extras is not None else "dense"

    def capture_graphs(self, log=print) -> None:
        self.graphs = DecodeGraphs(self)
        self.graphs.capture(log=log)
        if self.spec is not None:
            self.spec.capture_graphs(log=log)
        self.ledger.record_cuda_allocated("cuda_graphs")
        self.use_graphs = True


    # ---- lifecycle ----
    def validate_request(self, prompt_ids: list[int], params: SamplingParams, media: tuple = ()) -> None:
        params.validate()
        if not isinstance(prompt_ids, list) or not prompt_ids:
            raise InvalidRequest("prompt must be a non-empty token list")
        if media and self.vision is None:
            raise InvalidRequest("this server runs without a vision encoder: images are not supported")
        vocab = self.target.vocab_size
        try:
            text = check_media(prompt_ids, media) if media else prompt_ids  # every image's placeholders as 0
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        if media and self.mrope:
            if any(m.grid is None or m.grid[0] * m.grid[1] != len(m.ids) for m in media):
                raise InvalidRequest("images for this model need their grid (rows, cols), one placeholder per block")
            # the indexer's decode kernels rotate a group's key at the row's rope position - 3: those tokens must be text
            if self.target.indexer_budget and len(prompt_ids) - max(m.end for m in media) < 4:
                raise InvalidRequest("an image must be followed by at least 4 prompt tokens")
        if any(type(t) is not int or not 0 <= t < vocab for t in text):
            raise InvalidRequest(f"token IDs must be integers in [0, {vocab})")
        stops = self.target.stop_token_ids if params.stop_token_ids is None else params.stop_token_ids
        if not isinstance(stops, (tuple, list)) or any(type(t) is not int or not 0 <= t < vocab for t in stops):
            raise InvalidRequest("invalid stop token ID")
        if len(prompt_ids) + params.max_new_tokens > self.max_context:
            raise InvalidRequest(f"prompt plus output budget exceeds context limit {self.max_context}")
        # A single request must be able to finish even after all other readers
        # leave. Full verify blocks need temporary pages beyond the output cap.
        padding = self.spec.k if self.spec is not None and (params.greedy or not self.spec.proposer.requirements.greedy_only) else 0
        if len(prompt_ids) + params.max_new_tokens + padding > self.kv_pool.num_pages - 1:
            raise InvalidRequest("request plus speculative scratch exceeds KV pool capacity")

    def admit(self, prompt_ids: list[int], params: SamplingParams, req: Request | None = None) -> Request:
        self.validate_request(prompt_ids, params, req.media if req is not None else ())
        if params.stop_token_ids is None:
            params = replace(params, stop_token_ids=self.target.stop_token_ids)
        if req is None:
            req = Request(prompt_ids=list(prompt_ids), params=params)
        else:
            req.params = params
        if req.generator is None and not params.greedy:
            req.generator = self.sampler.generator(params.seed)
            req.rng_seed = request_seed(params.seed)
        self.state.admit(req, req.prefill_ids)
        req.state = State.PREFILL
        if self.spec is not None and getattr(self.spec.proposer, "pages", False):
            self.spec.proposer.prefetch(req)  # DFlash2 far pages: a prefix hit starts reading its pages back
        if req.media:
            if self.mrope:
                req.rope = RopeLayout(req.media)
            self.images.prefetch(req.media, req.prefill_pos)
        return req

    def can_admit(self, prompt_ids: list[int], reserve_tokens: int = 0) -> bool:
        ledger = getattr(self, "ledger", None)
        if ledger is not None and not all_reduce_min(ledger.above_floor())[0]:
            # Unified memory: pool IDs being free does not mean DRAM is. Hold
            # admission (running requests keep decoding and release memory as
            # they finish) instead of letting the host guard stop the server.
            # A collective with more than one rank: the scheduler calls it in lockstep.
            self.floor_holds = getattr(self, "floor_holds", 0) + 1
            return False
        return self.state.can_admit(prompt_ids, reserve_tokens)

    def prefetch(self, prompt_ids: list[int], reserve_tokens: int = 0) -> bool:
        """The queue head's SSD restore, before `can_admit` (`StateManager.prefetch`): False while it is still reading."""
        return self.state.prefetch(prompt_ids, reserve_tokens)

    def admission_reserve(self, req: Request, limit: int) -> int:
        padding = self.spec.k if self.spec is not None and (req.params.greedy or not self.spec.proposer.requirements.greedy_only) else 0
        return min(limit, req.params.max_new_tokens - len(req.output_ids) + padding)

    def cache_stats(self) -> dict | None:
        if self.cache is None:
            return None
        stats = self.cache.stats()
        proposer = self.spec.proposer if self.spec is not None else None
        if proposer is not None and hasattr(proposer, "cache_hits"):
            # resumes whose drafter found the matched snapshot's metadata (hits) or not (fallbacks: MTP drafts on from a
            # stand-in row, DFlash2 stops drafting)
            stats['draft_resumes'] = {'hits': proposer.cache_hits, 'fallbacks': proposer.cache_fallbacks}
        if getattr(proposer, "pages", False):  # DFlash2 far pages: drafts past the budget on picked pages / on the window, and the page store
            stats['draft_pages'] = {'page_drafts': proposer.page_drafts, 'window_drafts': proposer.window_drafts,
                                    'host_ms': round(proposer.page_seconds * 1e3, 1), 'scan_wait_ms': round(proposer.scan_seconds * 1e3, 1),
                                    'early_picks': proposer.early_picks, 'early_missed': proposer.early_missed,
                                    'early_wait_ms': round(proposer.early_seconds * 1e3, 1),
                                    **proposer.store.stats(), **proposer.page_profile()}
        features = self.spec.proposer.feature_cache if self.spec is not None and self.spec.proposer.requirements.capabilities.checkpoint_cache else None
        if features is not None:
            stats['draft_features'] = {'entries': len(features.entries), 'bytes': features.bytes,
                                       'capacity_bytes': features.capacity,
                                       'hits': self.spec.proposer.cache_hits,
                                       'fallbacks': self.spec.proposer.cache_fallbacks}
        return stats

    def _cache_identity(self) -> dict:
        """What makes stored cache bytes interchangeable between processes: the
        same target revision and weight files, decode weights, geometry,
        recurrent-state format and prefill numerics."""
        from hibana.engine.config import current
        t = self.target
        tp = get_tp_info()
        identity = {"target": t.name, "revision": t.model_revision, "w3": getattr(self.model, "w3_identity", None),
                    "kv_bytes_per_token": t.kv_bytes_per_token, "state_bytes_per_slot": self.state_pool.bytes_per_slot,
                    "stable_numerics": "1" if current().stable_numerics else "0",
                    **({"tensor_parallel": f"{tp.rank}/{tp.size}"} if tp.size > 1 else {})}  # a rank's records hold its heads
        if self.state_pool.ssm_format.kind != "fp32":  # FP32 records keep their identity
            identity["ssm_state"] = self.state_pool.ssm_format.describe()
        weights = getattr(self.model, "weights_identity", None)
        if weights is not None:
            identity["weights"] = weights
        if getattr(self.kv_pool, "nvfp4", False):  # FP8 records keep their identity
            identity["kv_format"] = "nvfp4"
        if (sliding := getattr(self.kv_pool, "sliding", None)) is not None:  # a block holds the full layers' rows, a tail the window's too
            from hibana.cache.ssd import WINDOW_BLOCK
            identity["window_pool"] = f"{sliding.window}:{WINDOW_BLOCK}"  # the window, and its objects' tokens
        arithmetic = getattr(self.model, "arithmetic_identity", None)
        if arithmetic is not None:
            identity["arithmetic"] = arithmetic
        return identity

    def enable_ssd_tier(self, log=None) -> None:
        """With HIBANA_SSD=1, put the SSD tier (`cache/ssd.py`) under the prefix
        cache, up to HIBANA_SSD_GIB in HIBANA_SSD_DIR, capped to stay out of
        the drive's reserve, and list the prefixes it already holds. Call
        after the proposer exists so its auxiliary state travels with stored
        prefixes. The tier runs on every tensor-parallel rank or on none;
        without it, the cache drops evicted prefixes and their next requests
        prefill again."""
        from hibana.cache.ledger import GIB
        from hibana.cache.ssd import SsdTier, drive_budget, drive_reserve
        from hibana.cache.ssd_store import SsdStore, drive_space
        from hibana.engine.config import current

        cfg = current()
        if not cfg.ssd or self.cache is None:
            return
        tier, why = None, "another rank could not open its store"
        proposer = self.spec.proposer if self.spec is not None else None
        extra = proposer.stored_pages() if hasattr(proposer, "stored_pages") else ()
        try:
            store = SsdStore(cfg.ssd_dir, self._cache_identity(), log=log, block=cfg.ssd_block_tokens,
                             writers=cfg.ssd_writers)
            tier = SsdTier(store, self.kv_pool, self.state_pool, self.device, int(cfg.ssd_gib * GIB), trace=cfg.ssd_trace,
                           extra_pages=extra, **cfg.ssd_buffers)
        except (RuntimeError, MemoryError, OSError) as exc:
            why = str(exc)
        if not all_reduce_min(int(tier is not None))[0]:
            if log:
                log(f"  ssd tier: disabled ({why})")
            return
        if proposer is not None and proposer.requirements.capabilities.stored_payload:
            tier.register_codec(*proposer.auxiliary_codec())
        listed = tier.rebuild(self.cache)
        store.wait()  # rebuild's deletes and the removal of old epochs free their space before it is measured
        # at most what is stored plus the drive's free space beyond its reserve (`drive_budget`), measured once, the
        # same on every rank (each trims its own copy of the same tree)
        free, size = drive_space(store.base)
        budget = all_reduce_min(drive_budget(tier.budget, tier.used, free, size))[0]
        room = f"{free / GIB:.1f} GiB free, {drive_reserve(size) / GIB:.1f} GiB kept free"
        if not listed and budget < tier.min_budget:  # nothing stored, so rebuild added nothing to the cache
            if log:
                log(f"  ssd tier: disabled (a {budget / GIB:.1f} GiB budget holds no prefix: {room})")
            return
        if budget < tier.budget and log:
            log(f"  ssd tier: budget {tier.budget / GIB:.1f} -> {budget / GIB:.1f} GiB ({room})")
        tier.budget = budget
        self.cache.ssd = tier
        if log:
            log(f"  ssd tier: {listed} stored prefixes, {tier.used / GIB:.1f} of {tier.budget / GIB:.1f} GiB, {tier.block}-token blocks")

    def cache_step(self, prefilling: bool = False) -> None:
        """Once per engine loop iteration: the prefix cache's background work
        (finished SSD writes, the disk budget, queued backups; more of them
        while a request is prefilling)."""
        if self.cache is not None:
            self.cache.step(prefilling)

    def persist_prefixes(self, log=None) -> int:
        """At shutdown, with the engine stopped: write every cached prefix to
        the SSD tier so it survives the restart. Returns how many it wrote."""
        proposer = self.spec.proposer if self.spec is not None else None
        if getattr(proposer, "store", None) is not None:  # DFlash2 far pages: the sealed pages and their journal
            proposer.store.drain()
        if self.cache is None or self.cache.ssd is None:
            return 0
        ssd = self.cache.ssd
        before = ssd.tails
        ssd.abort(self.cache)  # a restore still reading lands nowhere: the engine has stopped
        ssd.patient = True  # the engine has stopped: wait for staging room rather than drop a prefix
        self.cache.evict(need_pages=self.kv_pool.num_pages, need_slots=self.state_pool.num_slots)  # evicts every unlocked leaf
        ssd.drain(self.cache)
        if log:
            log(f"ssd tier: persisted {ssd.tails - before} more cached prefixes; the tier holds {ssd.used / 2**30:.1f} GiB "
                f"({ssd.store.write_errors} write errors)")
        return ssd.tails - before

    def retract(self, req: Request) -> None:
        self.state.retract(req)
        if self.spec is not None:
            self.spec.proposer.release(req)
        req.replay_len = len(req.output_ids)
        req.state = State.QUEUED

    def release(self, req: Request) -> None:
        if req.released:
            return
        # the drafter attaches its metadata to the reply end (the request's own slot) before the tree owns it
        self.state.release(req, attach=self.spec.proposer.prepare_release if self.spec is not None else None)
        if self.spec is not None:
            self.spec.proposer.release(req)

    def flush_cache(self) -> None:
        self.state.flush()

    def await_restore(self, timeout: float = 0.01) -> None:
        """Nothing runs but a restore's reads: wait for them a little rather than spin (a local wait; when the
        restore counts as landed every rank agrees in `cache_step`)."""
        ssd = self.cache.ssd if self.cache is not None else None
        if ssd is not None:
            ssd.wait(timeout)

    def forget(self, req: Request) -> None:
        """A queued request was cancelled: anything held for its admission goes."""
        self.state.forget(req.prefill_ids)

    # ---- steps ----
    def _prefix_attention(self, new_tokens: list[int], prefix_lens: list[int], kv_indices: torch.Tensor) -> tuple | None:
        """The 27B's prefill against an NVFP4 prefix of at least PREFIX_ATTENTION_MIN pages on kernels/csrc/verify_attn.cu
        (2,048 rows: 1.6x FlashInfer's fa2 and merge over an 8K prefix, 1.7x over 20K; below 1K pages fa2 is as fast):
        its plan, or None for FlashInfer."""
        from hibana.engine.config import current
        pool = self.kv_pool
        if (current().verify_attention != "auto" or self.extras is not None or max(prefix_lens) < PREFIX_ATTENTION_MIN
                or not getattr(pool, "nvfp4", False) or (pool.num_kv_heads, pool.head_dim) != (4, 256)
                or self.target.num_attention_heads != 24):
            return None
        from hibana.kernels.verify_attn_cuda import prefix_plan
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        return prefix_plan(new_tokens, prefix_lens, kv_indices, self.target.num_attention_heads, pool.num_kv_heads, sms)

    def _plan_paged_prefill(self, prefix_pages: torch.Tensor, new_tokens: int) -> None:
        # Host index pointers: FlashInfer's plan() reads them on the CPU, so
        # device tensors would cost a synchronization per plan.
        qo_indptr = torch.tensor([0, new_tokens], dtype=torch.int32)
        kv_indptr = torch.tensor([0, prefix_pages.shape[0]], dtype=torch.int32)
        last_page_len = torch.ones(1, dtype=torch.int32)
        self.attention.paged_prefill(self._paged_prefill, qo_indptr, kv_indptr, prefix_pages, last_page_len, causal=False)

    def _checkpoint_positions(self, req: Request, start: int, end: int) -> list[tuple[int, bool]]:
        """The snapshots the prefill forward [start, end) of req's prompt places, as (position, spare), in the order
        their slots are allocated (`StateManager.prefill_checkpoints`): the message boundary and the last chunk end,
        then the branching point, then a spare chunk end. A position inside the forward sits on the forward's own
        64-token grid (the GDN kernels snapshot at the end of a 64-token chunk of the forward); a chunk's end is a copy
        of the request's slot after the forward (`_chunk_checkpoint`).

        - Chunk end (SGLang's one state per forward, mamba_last_track_seqlen): the forward that ends the prompt
          snapshots its last grid point strictly before the prompt's end, so the same prompt sent again resumes there; an
          earlier chunk snapshots its own end, spare unless it is the prompt's last (the last forward places no grid
          point of its own before the end) or the next forward would have to place the message boundary or the
          branching point at its own start.
        - Message boundary: the start of the prompt's last message (`SamplingParams.message_boundary`, from the chat
          API; 0 for a raw prompt), where the conversation's next turn departs from it.
        - Branching point (`req.branching_seqlen`, SGLang's mamba_branching_seqlen): the KV match's end where it ran a
          grid past the matched snapshot, in the forward that contains it: the next request sharing that prefix resumes
          there.
        Nothing while the cache flushes, or for a request that is not cached."""
        if self.cache is None or self.cache.flushing or not req.cache_enabled or not req.cacheable:
            return []
        n = req.prefill_len
        targets = [(rank, t) for rank, t in ((0, req.params.message_boundary), (1, req.branching_seqlen)) if 0 < t < n]
        points: dict[int, list] = {}  # position -> [spare, allocation rank]

        def place(position: int, spare: bool, rank: int) -> None:
            if position in points:
                points[position] = [points[position][0] and spare, min(points[position][1], rank)]
            else:
                points[position] = [spare, rank]

        for rank, target in targets:
            if start <= target < end:
                p = start + (target - start) // GRID * GRID
                if p > start:
                    place(p, False, rank)
        if end >= n:
            p = start + (n - 1 - start) // GRID * GRID
            if p > start:
                place(p, False, 0)
        else:
            needed = n - end <= GRID or any(end <= t < end + GRID for _, t in targets)  # it stands for a not-spare point
            place(end, not needed, 0 if needed else 2)
        return [(p, spare) for p, (spare, _) in sorted(points.items(), key=lambda item: (item[1][1], -item[0]))]

    def _chunk_checkpoint(self, req: Request, end: int) -> None:
        """Copy the request's slot into the snapshot planned at the end of the chunk it just prefilled, if there is one:
        after the forward, before the proposer ingests the chunk, so draft metadata attaches at `end`."""
        snap = req.private.get(end)
        if snap is not None:
            self.state_pool.copy_slot(req.slot, snap.slot)

    def prefill(self, req: Request, max_tokens: int | None = None) -> int | None:
        try:
            batch = self._prepare_single_prefill(req, max_tokens)
            out = self.model.forward(batch.ids, batch.context)
            debug_sync("after prefill forward", [req])
            return self._finish_prefill(batch, out)
        except BaseException:
            self.state.discard_private(req)  # its snapshots were never written: none outlives the failed step
            raise

    def prefill_batch(self, chunks: list[tuple[Request, int]]) -> None:
        try:
            batch = self._prepare_prefill(chunks)
            out = self.model.forward(batch.ids, batch.context)
            debug_sync("after batched prefill forward", [r for r, _ in chunks])
            self._finish_prefill(batch, out)
        except BaseException:
            for req, _ in chunks:  # every row's, not only the one the scheduler retracts
                self.state.discard_private(req)
            raise

    def _model_ids(self, req: Request, ids: list[int]) -> list[int]:
        """Prompt ids as the model reads them: an image's placeholder ids become the image token (engine/media.py)."""
        return text_ids(ids, self.vision.image_token) if req.media else ids

    def prefill_ready(self, req: Request, n: int, wait: bool) -> int:
        """How many of the next `n` prompt tokens of `req` can prefill now: up to an image whose encode is still running
        (`media.Encoder.ready`), or all `n` with `wait`. The scheduler asks before each chunk."""
        if not req.media:
            return n
        ready = self.images.ready(req.media, req.prefill_pos, req.prefill_pos + n, wait) - req.prefill_pos
        return ready if wait else all_reduce_min(ready)[0]  # depends on this rank's encode: ranks must agree

    def _image_rows(self, ctx: ForwardContext, spans: list[tuple[Request, int, int, int]]) -> None:
        """Set the prefill rows of `spans` [(request, start, end, its first row)] that are image placeholders and their
        embeddings, encoding an image when its span is first reached."""
        rows, pieces = [], []
        for req, start, end, offset in spans:
            if req.media:
                r, p = self.images.rows(req.media, start, end, offset)
                rows += r
                pieces += p
        if rows:
            ctx.media_rows = upload(rows, torch.int64, self.device)
            ctx.media_embeds = torch.cat(pieces)
        if self.mrope and any(req.rope is not None for req, _, _, _ in spans):
            # with an indexer, also the rotary row of each row's group-first token (index - (ratio - 1))
            rope = self.model.rope
            back = self.target.indexer_compress_ratio - 1 if self.target.indexer_budget else 0
            scratch: list[tuple[int, int, int]] = []
            table, first = [], []
            for req, start, end, _ in spans:
                lo = max(start - back, 0)
                rows = (req.rope or NO_IMAGES).rows(lo, end, rope.max_positions, scratch)
                table += rows[start - lo:]
                if back:
                    pad = min(back - (start - lo), end - start)
                    first += [0] * pad + rows[:end - start - pad]
            rope.write_scratch(scratch)
            ctx.rope_positions = upload(table, torch.int64, self.device)
            if back:
                ctx.rope_first = upload(first, torch.int64, self.device)

    def _rope_positions(self, reqs: list[Request], positions: list[int]) -> list[int] | None:
        """Decode rows' rotary rows: `positions` plus each request's image delta; None when no request has images."""
        if not any(r.rope is not None for r in reqs):
            return None
        return [p + (r.rope.delta if r.rope is not None else 0) for r, p in zip(reqs, positions)]

    def _prepare_single_prefill(self, req: Request, max_tokens: int | None) -> PrefillBatch:
        """Prefill up to `max_tokens` of the remaining prompt (all of it by
        default). Each chunk continues from the state and pages left by the
        previous one, exactly like a cache hit. Only the final chunk samples a
        token; it is returned, otherwise None."""
        started = time.perf_counter()
        n = req.prefill_len
        start = req.prefill_pos
        end = n if max_tokens is None else min(n, start + max_tokens)
        new_ids = self._model_ids(req, req.prefill_ids[start:end])
        t = len(new_ids)
        assert t > 0, (start, end)
        self.state.prepare_window(req, start, end)
        ids = upload(new_ids, torch.int64, self.device)
        positions = torch.arange(start, end, dtype=torch.int64, device=self.device)
        ctx = ForwardContext(
            mode="prefill",
            kv_pool=self.kv_pool,
            state_pool=self.state_pool,
            positions=positions,
            slot=req.slot,
            pages=req.pages[start:end],
            seq_len=t,
            prefix_len=start,
            prefix_pages=req.pages[:start] if start else None,
        )
        self._image_rows(ctx, [(req, start, end, 0)])
        if start:
            ctx.prefix_attention = self._prefix_attention([t], [start], req.pages[:start])
            if ctx.prefix_attention is None:
                self._plan_paged_prefill(req.pages[:start], t)
                ctx.paged_prefill_wrapper = self._paged_prefill
        for _, pos, slot in self.state.prefill_checkpoints([(req, self._checkpoint_positions(req, start, end))]):
            if pos < end:  # inside the forward: the kernels write it (the chunk's end is copied after the forward)
                ctx.checkpoint_positions.append(pos)
                ctx.checkpoint_slots.append(slot)
        if self._features_wanted() is not None:
            ctx.feature_request = self._features_wanted()
        if self.extras is not None:
            ctx.extras = self.extras.for_prefill([(req, start, t, req.pages[:end])])
        return PrefillBatch([(req, t)], ids, ctx, started)

    def _prepare_prefill(self, chunks: list[tuple[Request, int]]) -> PrefillBatch:
        """Prefill several requests' next chunks in one forward. `chunks` is a
        list of (request, number_of_new_tokens). Requests whose prompt completes
        get their first token sampled."""
        if len(chunks) == 1:
            return self._prepare_single_prefill(chunks[0][0], chunks[0][1])
        started = time.perf_counter()
        ids_list, pos_list, page_list, cu, kv_indptr, kv_indices = [], [], [], [0], [0], []
        seq_slots, prefix_lens, seq_lens = [], [], []
        boundaries, spans = [], []
        for req, n_new in chunks:
            self.state.prepare_window(req, req.prefill_pos, req.prefill_pos + n_new)
        for si, (req, n_new) in enumerate(chunks):
            start = req.prefill_pos
            end = start + n_new
            spans.append((req, start, end, cu[-1]))
            ids_list += self._model_ids(req, req.prefill_ids[start:end])
            pos_list += list(range(start, end))
            page_list.append(req.pages[start:end])
            cu.append(cu[-1] + n_new)
            kv_indices.append(req.pages[:start])
            kv_indptr.append(kv_indptr[-1] + start)
            seq_slots.append(req.slot)
            prefix_lens.append(start)
            seq_lens.append(n_new)
            boundaries.append((req, self._checkpoint_positions(req, start, end)))
        # inside each row's forward only: the kernels write those (each chunk's end is copied after the forward)
        checkpoints = [(row, pos, slot) for row, pos, slot in self.state.prefill_checkpoints(boundaries)
                       if pos < prefix_lens[row] + seq_lens[row]]
        d = self.device
        ctx = ForwardContext(
            mode="prefill", kv_pool=self.kv_pool, state_pool=self.state_pool,
            positions=upload(pos_list, torch.int64, d),
            pages=torch.cat(page_list), seq_len=cu[-1],
            cu_seqlens=upload(cu, torch.int32, d),
            seq_slots=upload(seq_slots, torch.int32, d),
            seq_prefix_lens=prefix_lens, seq_lens=seq_lens,
            checkpoint_positions=[p for _, p, _ in checkpoints],
            checkpoint_slots=[s for _, _, s in checkpoints],
            checkpoint_seqs=[i for i, _, _ in checkpoints],
        )
        self._image_rows(ctx, spans)
        if any(prefix_lens):
            ctx.prefix_attention = self._prefix_attention(seq_lens, prefix_lens, torch.cat(kv_indices))
            if ctx.prefix_attention is None:
                self.attention.paged_prefill(self._paged_prefill, torch.tensor(cu, dtype=torch.int32), torch.tensor(kv_indptr, dtype=torch.int32),
                                             torch.cat(kv_indices), torch.ones(len(chunks), dtype=torch.int32), causal=False)
                ctx.paged_prefill_wrapper = self._paged_prefill
        ids = upload(ids_list, torch.int64, d)
        if self._features_wanted() is not None:
            ctx.feature_request = self._features_wanted()
        if self.extras is not None:
            ctx.extras = self.extras.for_prefill([(req, req.prefill_pos, n, req.pages[:req.prefill_pos + n]) for req, n in chunks])
        return PrefillBatch(list(chunks), ids, ctx, started)

    def _finish_prefill(self, batch: PrefillBatch, out) -> int | None:
        chunks, started = batch.chunks, batch.started
        if len(chunks) == 1:
            return self._finish_single_prefill(batch, out)
        cu = [0]
        for _, n in chunks:
            cu.append(cu[-1] + n)
        last_rows = [c - 1 for c in cu[1:]]
        finishing = [i for i, (req, n_new) in enumerate(chunks) if req.prefill_pos + n_new == req.prefill_len]
        tokens = None
        if finishing:
            logits = self.model.logits(out["norm"][[last_rows[i] for i in finishing]])
            done = [chunks[i][0] for i in finishing]
            tokens = self.sampler.sample(logits, [r.params for r in done], [r.generator for r in done],
                                         sample_masks(done, logits.shape[-1])).tolist()
        for req, n_new in chunks:
            self._chunk_checkpoint(req, req.prefill_pos + n_new)
        if self.spec is not None:
            for i, (req, n_new) in enumerate(chunks):
                rows = {"norm": out["norm"][cu[i]:cu[i + 1]]}
                if "features" in out:
                    rows["features"] = {lid: value[cu[i]:cu[i + 1]] for lid, value in out["features"].items()}
                self.spec.ingest_prefill(req, self._model_ids(req, req.prefill_ids[req.prefill_pos:req.prefill_pos + n_new]),
                                         req.prefill_pos, rows)
        for req, n_new in chunks:  # the drafter ingested every row's chunk: each row's snapshots go in, its lock moves
            end = req.prefill_pos + n_new
            self.state.commit_prefill(req, end)
            self.state.checkpoint(req, end)
        if self.timing:  # benchmarks: wall time to completion; serving keeps the GPU queue full
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        for req, _ in chunks:
            req.prefill_seconds += elapsed
        for i, tok in zip(finishing, tokens or []):
            chunks[i][0].push(int(tok))
            if self.spec is not None:
                self.spec.start(chunks[i][0], int(tok))

    def _finish_single_prefill(self, batch, out):
        req, t = batch.chunks[0]
        start, n, started = req.prefill_pos, req.prefill_len, batch.started
        end = start + t
        new_ids = self._model_ids(req, req.prefill_ids[start:end])
        self.state.commit_prefill(req, end)
        self._chunk_checkpoint(req, end)
        if self.spec is not None:
            self.spec.ingest_prefill(req, new_ids, start, out)
        self.state.checkpoint(req, end)  # the drafter ingested the chunk: its snapshots go in, the lock moves
        token = None
        if end == n:
            logits = self.model.logits(out["norm"][-1:])
            token = int(self.sampler.sample(logits, [req.params], [req.generator], sample_masks([req], logits.shape[-1])).item())
            if self.spec is not None:
                self.spec.start(req, token)
        if self.timing:
            torch.cuda.synchronize()
        req.prefill_seconds += time.perf_counter() - started
        if token is not None:
            req.push(token)
        return token

    def warmup(self, log=None) -> None:
        """Run every prefill path once so first requests do not pay backend
        initialization (b12x module load, cuDNN handles, Triton compiles)."""
        from hibana.engine.prompts import random_ids

        text = (self.target.first_text_token, self.target.vocab_size)  # the ids random prompts draw from
        params = SamplingParams(max_new_tokens=1)
        a = self.admit(random_ids(300, 11, *text), params)
        self.prefill(a, max_tokens=256)  # chunk 1
        self.prefill(a)  # chunk 2 with prefix
        b = self.admit(random_ids(40, 12, *text), params)
        c = self.admit(random_ids(70, 13, *text), params)
        self.prefill_batch([(b, 40), (c, 70)])
        for r in (a, b, c):
            self.release(r)
        if self.max_batch > 4:
            self.flush_cache()  # sixteen live warmup rows need every state slot the plan guarantees
        if self.spec is not None:
            # A speculative round at batch 1, up to 2 and each captured size up to 16, so no
            # real request pays the lazy kernel loads of the verify/accept path. The
            # random prompts can emit EOS; ignore it so every request stays live, and
            # leave each request tokens for every round at the full depth (adaptive
            # verification may verify all of it).
            rounds = 2 + sum(1 for size in (4, 8, 16) if size <= self.max_batch)
            spec_params = SamplingParams(max_new_tokens=max(12 if self.max_batch <= 4 else 64, 1 + rounds * self.spec.steps),
                                         ignore_eos=True)
            d = self.admit(random_ids(50, 14, *text), spec_params)
            e = self.admit(random_ids(60, 15, *text), spec_params)
            self.prefill(d)
            self.prefill(e)
            self.decode_step([d])
            self.decode_step([d, e][:self.max_batch])
            live = [d, e]
            for size in (4, 8, 16):  # every captured size, so no round pays a first-use compile
                if self.max_batch < size:
                    break
                while len(live) < size:
                    r = self.admit(random_ids(55 + 10 * (len(live) - 2), 14 + len(live), *text), spec_params)
                    self.prefill(r)
                    live.append(r)
                self.decode_step(live)
            for r in live:
                self.release(r)
            # One sampled round per path, so the first sampled request does not compile the sampled-speculation
            # kernels (kernels/sampled_verify.py, the sampled lattice walk).
            sampled = SamplingParams(max_new_tokens=12, ignore_eos=True, temperature=1.0, top_k=20, top_p=0.95, seed=0)
            f = self.admit(random_ids(50, 30, *text), sampled)
            self.prefill(f)
            self.decode_step([f])
            self.release(f)
            self.spec.reset_stats()
        self.flush_cache()
        torch.cuda.synchronize()
        if log:
            log("  warmup done")

    def _plan_decode(self, reqs: list[Request], pages: list[torch.Tensor]) -> None:
        counts = [r.context_len for r in reqs]
        indptr = torch.tensor([0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32)
        indices = torch.cat(pages)
        last_page_len = torch.ones(len(reqs), dtype=torch.int32)
        self.attention.decode(self._decode_wrapper, indptr, indices, last_page_len)

    def decode_step(self, reqs: list[Request]) -> list[int]:
        """Process the last generated token of every request and sample the next.
        With speculative decoding on, greedy requests go through spec rounds
        and sampled ones through the plain step."""
        assert 0 < len(reqs) <= self.max_batch
        spec_reqs = [r for r in reqs if self.spec is not None and self.spec.ready(r)
                     and (r.params.greedy or not self.spec.proposer.requirements.greedy_only)]
        if spec_reqs and self.spec.depth_policy.choose(reqs) == 0:
            spec_reqs = []  # a wide batch at depth 0 (the throughput profile): plain decode; the proposer still follows
        plain = [r for r in reqs if r not in spec_reqs]
        need = len(plain) + (len(spec_reqs) * self.spec.steps if spec_reqs else 0)
        # Retraction retries the entire batch. Reserve both paths before either
        # advances so memory pressure cannot replay a partly completed round.
        self.state.ensure_pages(need)
        if spec_reqs:
            self.spec.round(spec_reqs)
        if not plain:
            return [r.output_ids[-1] for r in reqs]
        reqs = plain
        new_pages = self.state.reserve(reqs, 1)
        step_pages = [self.state.step_pages(r) for r in reqs]
        seqs = [(r.context_len - 1, 1, pages) for r, pages in zip(reqs, step_pages)]
        variant = self.variant(seqs)
        positions = [r.context_len - 1 for r in reqs]
        rope_positions = self._rope_positions(reqs, positions)
        if self.use_graphs and self.graphs is not None and variant in self.graphs.variants:
            result = self.graphs.run(
                [r.output_ids[-1] for r in reqs],
                positions,
                [r.slot for r in reqs],
                new_pages,
                step_pages,
                return_features=self.spec is not None,
                side=(reqs, seqs),
                variant=variant,
                rope_positions=rope_positions,
            )
            if self.spec is not None:
                logits, out = result
            else:
                logits = result
        else:
            tokens = upload([r.output_ids[-1] for r in reqs], torch.int64, self.device)
            self._plan_decode(reqs, step_pages)
            ctx = ForwardContext(
                mode="decode", kv_pool=self.kv_pool, state_pool=self.state_pool,
                positions=upload(positions, torch.int64, self.device),
                rope_positions=upload(rope_positions, torch.int64, self.device) if rope_positions is not None else None,
                slots=upload([r.slot for r in reqs], torch.int32, self.device),
                out_pages=new_pages, decode_wrapper=self._decode_wrapper, batch_size=len(reqs),
            )
            if self._features_wanted() is not None:
                ctx.feature_request = self._features_wanted()
            if self.extras is not None:
                ctx.extras = self.extras.for_decode(reqs, seqs)
            out = self.model.forward(tokens, ctx)
            debug_sync("after plain decode forward", reqs)
            logits = self.model.logits(out["norm"])
        next_tokens = self.sampler.sample(logits, [r.params for r in reqs], [r.generator for r in reqs],
                                          sample_masks(reqs, logits.shape[-1])).tolist()
        if self.spec is not None and self.spec.proposer.requirements.capabilities.batched_commit:
            pending = [[r.output_ids[-1]] for r in reqs]
            for r in reqs:
                self.state.commit(r, 1)
            layers = {lid: value.unsqueeze(1) for lid, value in out.get("features", {}).items()}
            self.spec.proposer.accepted_batch(reqs, pending, VerifiedFeatures(norm=out["norm"].unsqueeze(1), layers=layers or None))
            for r, tok in zip(reqs, next_tokens):
                self.spec.start(r, int(tok))
                r.push(int(tok))
            return next_tokens
        for i, (r, tok) in enumerate(zip(reqs, next_tokens)):
            pending = r.output_ids[-1]
            self.state.commit(r, 1)
            if self.spec is not None:
                rows = {"norm": out["norm"][i:i + 1]}
                if "features" in out:
                    rows["features"] = {lid: value[i:i + 1] for lid, value in out["features"].items()}
                self.spec.ingest_prefill(r, [pending], r.committed_len - 1, rows)
                self.spec.start(r, int(tok))
            r.push(int(tok))
        return next_tokens

    # ---- convenience ----
    def generate(self, prompt_ids: list[int], params: SamplingParams) -> Request:
        return self.generate_batch([(prompt_ids, params)])[0]

    def generate_batch(self, items: list[tuple[list[int], SamplingParams]]) -> list[Request]:
        if not 1 <= len(items) <= self.max_batch:
            raise InvalidRequest(f"batch must contain 1 through {self.max_batch} requests")
        for ids, params in items:
            self.validate_request(ids, params)
        reqs = [self.admit(ids, p) for ids, p in items]
        for r in reqs:
            self.prefill(r)
        active = [r for r in reqs if not r.finished]
        torch.cuda.synchronize()
        started = time.perf_counter()
        steps = 0
        while active:
            self.decode_step(active)
            steps += 1
            active = [r for r in active if not r.finished]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        for r in reqs:
            r.decode_seconds = elapsed
            r.decode_steps = steps
            self.release(r)
        return reqs
