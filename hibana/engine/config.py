"""EngineConfig: every engine setting in one frozen value.

The launcher and the CLI pass settings as `HIBANA_*` environment variables;
`EngineConfig.from_env()` reads them once. The field defaults are the library's
baseline (no lossy option, no SSD tier) that tests and benchmarks build on; a
served engine's defaults are the target's and the profile's
(`hibana/launch/settings.py`), which `hibana engine` resolves beneath the
environment as `hibana serve` does. `hibana serve` and the benchmark loader install the result
before building the model; modules read `current()` where they construct
things (a model, a linear, a proposer, a graph set), never at import, and the
few per-call checks read one attribute of the installed value. Tests and
benchmarks build their own with `EngineConfig(...)` or `current().replace(...)`
and `install()` it (or use `using()`).
"""

from __future__ import annotations

import dataclasses
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from hibana.hardware.gb10 import HOST_FLOOR_KIB
from hibana.launch.guard import floor_kib


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    value = env.get(name)
    return default if value is None else value == "1"


def _int(env: Mapping[str, str], name: str, default: int | None) -> int | None:
    value = env.get(name)
    return default if value in (None, "") else int(value)


def _budget(env: Mapping[str, str]) -> tuple[int, int]:
    """HIBANA_MOE_BUDGET as (per request, cap): "64" -> (0, 64), "12:64" -> (12, 64), unset -> (0, 0)."""
    value = env.get("HIBANA_MOE_BUDGET") or "0"
    per, sep, cap = value.partition(":")
    if not sep:
        per, cap = "0", per
    if not per.strip().isdigit() or not cap.strip().isdigit():
        raise ValueError(f"HIBANA_MOE_BUDGET must be B or P:B (experts), got {value!r}")
    return int(per), int(cap)


SSD_DIR = str(Path.home() / ".local" / "share" / "hibana" / "ssd")  # the engine's default; the launcher passes $HIBANA_RESULTS/ssd/<target>


def _ssd_block(tokens: int) -> int:
    if tokens < 1 or 2048 % tokens:
        raise ValueError(f"HIBANA_SSD_BLOCK_TOKENS must divide 2048, got {tokens}")
    return tokens


def _positive(env: Mapping[str, str], name: str, default: int) -> int:
    n = _int(env, name, default)
    if n < 1:
        raise ValueError(f"{name} must be at least 1, got {n}")
    return n


def _accept_soft(env: Mapping[str, str]) -> float:
    value = env.get("HIBANA_ACCEPT_SOFT") or "0"
    try:
        s = float(value)
    except ValueError:
        s = math.nan
    if not math.isfinite(s) or s < 0:
        raise ValueError(f"HIBANA_ACCEPT_SOFT must be a finite number >= 0 (0: exact), got {value!r}")
    return s


def _str(env: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    value = env.get(name)
    return default if value in (None, "") else value


REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")  # a request's or the server's effort; none: thinking off

@dataclass(frozen=True)
class EngineConfig:
    # --- target and files
    profile: str = "fast"                     # HIBANA_PROFILE: exact / fast / throughput (resolved by the launcher, reported here)
    target: str | None = None                 # HIBANA_TARGET: qwen38 (default) or flashnext
    model_alias: str = ""                     # HIBANA_MODEL_ALIAS: the served model name (the id in /v1/models and in responses); root stays the checkpoint id
    snapshot: str = ""                        # HIBANA_SNAPSHOT: a local checkpoint directory served instead of the pinned snapshot (target.local_snapshot)
    hf_cache: str | None = None               # HIBANA_HF_CACHE, else HF_HOME: the 27B's model cache
    flashnext_cache: str | None = None        # HIBANA_FLASHNEXT_CACHE: Flash-Next's model cache
    results: str | None = None                # HIBANA_RESULTS: the launcher's results; startup values are kept in <it>/startup (engine/startup_cache.py; unset: none)
    max_context: int | None = None            # HIBANA_MAX_CONTEXT (0/unset: the target's)
    max_batch: int = 4                        # HIBANA_MAX_BATCH: most requests decoded together, 1-128 (the throughput profile: 16)
    max_queued: int = 0                       # HIBANA_MAX_QUEUED: requests queued before HTTP 429, at least the profile's (0: the profile's)
    reasoning_effort: str = ""                # HIBANA_REASONING_EFFORT: none (thinking off) | minimal | low | medium | high | xhigh | max for chat and Messages requests that set neither thinking nor an effort ("": on, the template's default)
    cuda_arch: str = "12.1a"                  # HIBANA_CUDA_ARCH for the JIT-built CUDA kernels
    tp_allreduce: str = "rdma"                # HIBANA_TP_ALLREDUCE: rdma (the one-shot for decode-sized all-reduces between two ranks) or nccl (every one on NCCL, as vLLM)
    # --- weights and numerics
    w3_decode: bool = False                   # HIBANA_W3_DECODE: 3-bit decode copies for calls of <= 128 rows (the 27B's layers and FP8 draft; Flash-Next's trunk <= 64; Inkling's experts at every call)
    w3_checkpoint: str | None = None          # HIBANA_W3_CHECKPOINT: the target's calibrated copies (required on Flash-Next; the 27B rounds to nearest without)
    w3_warning: str | None = None             # HIBANA_W3_WARNING: why the launcher serves without the profile's calibrated copies
    stable_numerics: bool = False             # HIBANA_STABLE_NUMERICS: M-invariant prefill kernels
    gdn_prefill: str = "auto"                 # HIBANA_GDN_PREFILL: auto (CuTe on SM12x), cute, triton
    ssm_state: str = "fp32"                   # HIBANA_SSM_STATE: fp32 | int8, int4 (per-window, lossy) | fp16_sr (Mamba-2); cache/ssm_format.py
    ssm_window: int = 16                      # HIBANA_SSM_WINDOW: committed tokens per requantization (8, 16, 32)
    ssm_compensators: int | None = None       # HIBANA_SSM_COMPENSATORS: FP16 rank-one outlier terms kept beside the quantized state (0-16; unset: 4, or 8 for int4)
    flashnext_trunk: str = "fp8"              # HIBANA_FLASHNEXT_TRUNK: bf16 | fp8
    trunk_keep_bf16: str | None = None        # HIBANA_TRUNK_KEEP_BF16: regex of Flash-Next projections kept BF16
    inkling_trunk: str = "bf16"               # HIBANA_INKLING_TRUNK: bf16 (the checkpoint's) | nf12 (bf16, decode reads lossless 12-bit copies) | fp8 (attention projections and head at load) | w3 (fp8, decode on the 3-bit attention copies)
    flashnext_experts: str = "w3"             # HIBANA_FLASHNEXT_EXPERTS: w3 (the W3 checkpoint's 3-bit routed experts when it carries them) | nvfp4
    bolt_experts: str = "b12x"                # HIBANA_BOLT_EXPERTS: b12x fused MoE (BF16 activations) | fp8 grouped native IQ2 | bf16 Triton weight-only
    vision: bool = False                      # HIBANA_VISION: load the checkpoint's vision encoder for image input
    vision_max_pixels: int = 16_777_216       # HIBANA_VISION_MAX_PIXELS: the Qwen targets' resize cap per image (16,384 tokens)
    # --- speculation
    spec: str | None = None                   # HIBANA_SPEC as given ("auto"/unset: the proposer's default depth)
    proposer: str | None = None               # HIBANA_PROPOSER: mtp | dflash2 | dspark (serve: the target's default)
    spec_depths: str | None = None            # HIBANA_SPEC_DEPTHS: verify depth per batch bucket, "8:1,16:0" (0: plain decode; unset: HIBANA_SPEC everywhere)
    spec_step_cost: float = 0.0               # HIBANA_SPEC_STEP_COST: a drafted token's cost against a depth-1 round, for adaptive depth (engine/depth.py; 0: fixed)
    spec_policy: str = "fixed"                # HIBANA_SPEC_POLICY: fixed | budget (engine/depth.RowBudget: verified drafts from scores and measured costs)
    draft_dir: str | None = None              # HIBANA_DRAFT
    draft_pages: bool | None = None           # HIBANA_DRAFT_PAGES: a sliding-window DFlash2 draft past its window reads the 64-token pages the target attends to most, packed before its last HIBANA_DRAFT_RECENT tokens (proposers/parallel.py; unset: where they apply, on one Spark; 1: required; 0: off)
    draft_budget: int = 0                     # HIBANA_DRAFT_BUDGET: context tokens such a draft reads, pages and recent tokens together (0: its trained window less one)
    draft_recent: int = 512                   # HIBANA_DRAFT_RECENT: the latest context tokens it always reads, at their own positions
    draft_queries: int = 8                    # HIBANA_DRAFT_QUERIES: the last committed tokens whose target queries rank the pages
    draft_pick_layer: int = -1                # HIBANA_DRAFT_PICK_LAYER: the target full-attention layer (Inkling: visit) those queries come from (-1: the middle one)
    draft_pool_gib: float = 0.0               # HIBANA_DRAFT_POOL_GIB: the draft's K/V in memory, a pool of 64-token pages (0: a window of them a request of the batch and room for two picks); every page is on the SSD (proposers/draft_pages.py)
    draft_ssd_gib: float = 32.0               # HIBANA_DRAFT_SSD_GIB: the pages' file under HIBANA_SSD_DIR, least recently used first
    draft_pick_early: bool = True             # HIBANA_DRAFT_PICK_EARLY: pick during the verification forward, on a second CUDA stream, as soon as the pick layer has run, so missing pages are read back while the rest of the forward runs (on one Spark; with tensor parallelism, and with 0, the pick is made after the forward)
    draft_pages_wait: bool = False            # HIBANA_DRAFT_PAGES_WAIT: a draft waits for its pages' reads instead of drafting on the previous pick meanwhile (repeatable runs)
    host_floor_gib: float = HOST_FLOOR_KIB / 2**20  # HIBANA_HOST_FLOOR_GIB: MemAvailable the pools leave for the OS and other programs; admission holds and the guard acts under half of it
    draft_vocab: int = 0                      # HIBANA_DRAFT_VOCAB: reduced MTP draft vocabulary rows (0: full)
    draft_head: str = "fp8"                   # HIBANA_DRAFT_HEAD: fp8 (the target's head), w3 or w2
    draft_head_rescore: int = 8               # HIBANA_DRAFT_HEAD_RESCORE (default 8, 16 for w2)
    device_accept: bool = False               # HIBANA_DEVICE_ACCEPT
    mtp_sample: bool = False                  # HIBANA_MTP_SAMPLE: sampled requests draft from the MTP head's law on its rescored candidates instead of its argmax, verified against that law
    accept_default: str = "off"               # HIBANA_ACCEPT_DEFAULT: K:M for greedy requests that set neither field (off: exact)
    accept_soft: float = 0.0                  # HIBANA_ACCEPT_SOFT: accept_soft s for sampled requests that do not set it (0: exact)
    accept_soft_gate: str = "off"             # HIBANA_ACCEPT_SOFT_GATE: K:M gate on sampled accept_soft
    qsa_sparse_graphs: bool = True            # HIBANA_QSA_SPARSE_GRAPHS=0: rows past the indexer budget run eagerly
    qsa_prefill_backend: str = "original"    # HIBANA_QSA_PREFILL_BACKEND: original, auto, optimized (SM121 TP1/TP2, <=32K)
    ple_resident: str = "auto"                 # HIBANA_PLE_RESIDENT: Flash-Next's PLE table in device memory, each tensor-parallel rank its share of the heads; auto: on two Sparks, 0: off
    # --- the SSD tier (cache/ssd.py) under the GPU prefix cache
    ssd: bool = False                         # HIBANA_SSD
    ssd_gib: float = 200.0                    # HIBANA_SSD_GIB: its capacity
    ssd_dir: str = SSD_DIR                    # HIBANA_SSD_DIR: where it stores
    # the SSD tier's tuning
    ssd_block_tokens: int = 256               # HIBANA_SSD_BLOCK_TOKENS: tokens per SSD KV block (divides the 2048-token prefill chunk)
    ssd_trace: bool = False                   # HIBANA_SSD_TRACE: one line per restore in <ssd dir>/v2/restores.jsonl
    ssd_writers: int = 4                      # HIBANA_SSD_WRITERS: the store's writer threads (at least 1)
    ssd_staging_mib: int = 512                # HIBANA_SSD_STAGING_MIB: backup copies in flight to the writers
    ssd_chunk_mib: int = 256                  # HIBANA_SSD_CHUNK_MIB: each half of the restore staging buffer
    verify_attention: str = "auto"            # HIBANA_VERIFY_ATTENTION: auto (kernels/csrc/verify_attn.cu where the 27B's NVFP4 cache qualifies) | fa2 (FlashInfer)
    kv_format: str = "fp8"                    # HIBANA_KV_FORMAT: fp8 | nvfp4 (4.5 bits a value) | sim-fp4, sim-k8v4, sim-bf16 (accuracy screens; kernels/kv_fp4.py)
    kv_pool_tokens: int | None = None         # HIBANA_KV_POOL_TOKENS: a fixed KV pool size, e.g. to compare the SSD tier on and off; unset: planned
    # --- traces
    traces: str | None = None                 # HIBANA_TRACES
    traces_max_mib: int = 32768               # HIBANA_TRACES_MAX_MIB
    trace_confidence: bool = False            # HIBANA_TRACE_CONFIDENCE: the MTP draft's confidence per drafted position in trace rounds (read when the proposer is built)
    # --- diagnostics and benchmark loader
    debug_sync: bool = False                  # HIBANA_DEBUG_SYNC
    exit_on_failure: bool = False             # HIBANA_EXIT_ON_FAILURE: end the process when the engine fails, so a supervisor can restart it
    bench_verify_state: str = "snapshots"     # HIBANA_BENCH_VERIFY_STATE
    moe_keep: int = 0                         # HIBANA_MOE_KEEP=k: top experts a token is guaranteed in decode and verify (0, or k >= the top-k: all)
    moe_budget: int = 0                       # HIBANA_MOE_BUDGET=[P:]B: distinct experts a decode or verify forward reads, min(B, P x requests); 0: off (moe.py route_budget)
    moe_budget_per_request: int = 0           # the P of HIBANA_MOE_BUDGET=P:B

    def __post_init__(self) -> None:
        if self.bolt_experts not in ("bf16", "fp8", "b12x"):
            raise ValueError(f"HIBANA_BOLT_EXPERTS must be bf16, fp8 or b12x; got {self.bolt_experts!r}")
        if self.qsa_prefill_backend not in ("original", "auto", "optimized"):
            raise ValueError("HIBANA_QSA_PREFILL_BACKEND must be original, auto, or optimized; "
                             f"got {self.qsa_prefill_backend!r}")
        if self.verify_attention not in ("auto", "fa2"):
            raise ValueError(f"HIBANA_VERIFY_ATTENTION must be auto or fa2; got {self.verify_attention!r}")
        for name, v in (("HIBANA_MOE_KEEP", self.moe_keep), ("HIBANA_MOE_BUDGET", self.moe_budget)):
            if v < 0:
                raise ValueError(f"{name}={v}: a count of experts, or 0 (off)")
        if self.reasoning_effort not in ("", *REASONING_EFFORTS):
            raise ValueError(f"HIBANA_REASONING_EFFORT={self.reasoning_effort}: one of {', '.join(REASONING_EFFORTS)}, or unset")
        if self.max_queued < 0:
            raise ValueError(f"HIBANA_MAX_QUEUED={self.max_queued}: must be a non-negative integer")
        for name, v in (("HIBANA_DRAFT_POOL_GIB", self.draft_pool_gib), ("HIBANA_DRAFT_SSD_GIB", self.draft_ssd_gib)):
            if v < 0:
                raise ValueError(f"{name}={v}: must be non-negative")

    @property
    def ssd_buffers(self) -> dict[str, int]:
        """The SSD tier's staging sizes in bytes: the pool plan reserves exactly what the tier pins."""
        return {"staging_bytes": self.ssd_staging_mib << 20, "chunk_bytes": self.ssd_chunk_mib << 20}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EngineConfig:
        e = os.environ if env is None else env
        budget = _budget(e)  # (per request, cap)
        return cls(
            profile=_str(e, "HIBANA_PROFILE", "fast"),
            target=_str(e, "HIBANA_TARGET"),
            model_alias=_str(e, "HIBANA_MODEL_ALIAS", ""),
            snapshot=_str(e, "HIBANA_SNAPSHOT", ""),
            hf_cache=_str(e, "HIBANA_HF_CACHE") or _str(e, "HF_HOME"),
            flashnext_cache=_str(e, "HIBANA_FLASHNEXT_CACHE"),
            results=_str(e, "HIBANA_RESULTS"),
            max_context=_int(e, "HIBANA_MAX_CONTEXT", 0) or None,
            max_batch=_int(e, "HIBANA_MAX_BATCH", 4),
            max_queued=_int(e, "HIBANA_MAX_QUEUED", 0),
            reasoning_effort=_str(e, "HIBANA_REASONING_EFFORT", "").lower(),
            cuda_arch=_str(e, "HIBANA_CUDA_ARCH", "12.1a"),
            tp_allreduce=_str(e, "HIBANA_TP_ALLREDUCE", "rdma"),
            w3_decode=_flag(e, "HIBANA_W3_DECODE"),
            w3_checkpoint=_str(e, "HIBANA_W3_CHECKPOINT"),
            w3_warning=_str(e, "HIBANA_W3_WARNING"),
            stable_numerics=_flag(e, "HIBANA_STABLE_NUMERICS"),
            gdn_prefill=_str(e, "HIBANA_GDN_PREFILL", "auto"),
            ssm_state=_str(e, "HIBANA_SSM_STATE", "fp32"),
            ssm_window=_int(e, "HIBANA_SSM_WINDOW", 16),
            ssm_compensators=_int(e, "HIBANA_SSM_COMPENSATORS", None),
            flashnext_trunk=_str(e, "HIBANA_FLASHNEXT_TRUNK", "fp8"),
            trunk_keep_bf16=_str(e, "HIBANA_TRUNK_KEEP_BF16"),
            inkling_trunk=_str(e, "HIBANA_INKLING_TRUNK", "bf16"),
            flashnext_experts=_str(e, "HIBANA_FLASHNEXT_EXPERTS", "w3"),
            bolt_experts=_str(e, "HIBANA_BOLT_EXPERTS", "b12x"),
            vision=_flag(e, "HIBANA_VISION"),
            vision_max_pixels=_positive(e, "HIBANA_VISION_MAX_PIXELS", 16_777_216),
            spec=_str(e, "HIBANA_SPEC"),
            proposer=_str(e, "HIBANA_PROPOSER"),
            spec_depths=_str(e, "HIBANA_SPEC_DEPTHS"),
            spec_step_cost=float(_str(e, "HIBANA_SPEC_STEP_COST") or 0.0),
            spec_policy=_str(e, "HIBANA_SPEC_POLICY", "fixed"),
            draft_dir=_str(e, "HIBANA_DRAFT"),
            draft_pages=None if _str(e, "HIBANA_DRAFT_PAGES") is None else _flag(e, "HIBANA_DRAFT_PAGES"),
            draft_budget=_int(e, "HIBANA_DRAFT_BUDGET", 0),
            draft_recent=_positive(e, "HIBANA_DRAFT_RECENT", 512),
            draft_queries=_positive(e, "HIBANA_DRAFT_QUERIES", 8),
            draft_pick_layer=_int(e, "HIBANA_DRAFT_PICK_LAYER", -1),
            draft_pool_gib=float(_str(e, "HIBANA_DRAFT_POOL_GIB") or 0.0),
            draft_ssd_gib=float(_str(e, "HIBANA_DRAFT_SSD_GIB") or 32.0),
            draft_pick_early=_flag(e, "HIBANA_DRAFT_PICK_EARLY", True),
            draft_pages_wait=_flag(e, "HIBANA_DRAFT_PAGES_WAIT"),
            host_floor_gib=floor_kib(e) / 2**20,
            draft_vocab=_int(e, "HIBANA_DRAFT_VOCAB", 0),
            draft_head=_str(e, "HIBANA_DRAFT_HEAD", "fp8"),
            draft_head_rescore=_int(e, "HIBANA_DRAFT_HEAD_RESCORE", 16 if e.get("HIBANA_DRAFT_HEAD") == "w2" else 8),
            device_accept=_flag(e, "HIBANA_DEVICE_ACCEPT"),
            mtp_sample=_flag(e, "HIBANA_MTP_SAMPLE"),
            accept_default=e.get("HIBANA_ACCEPT_DEFAULT", "off"),
            accept_soft=_accept_soft(e),
            accept_soft_gate=e.get("HIBANA_ACCEPT_SOFT_GATE", "off"),
            qsa_sparse_graphs=e.get("HIBANA_QSA_SPARSE_GRAPHS", "1") != "0",
            qsa_prefill_backend=_str(e, "HIBANA_QSA_PREFILL_BACKEND", "original"),
            ple_resident=e.get("HIBANA_PLE_RESIDENT", "auto"),
            ssd=_flag(e, "HIBANA_SSD"),
            ssd_gib=float(e.get("HIBANA_SSD_GIB") or "200"),
            ssd_dir=_str(e, "HIBANA_SSD_DIR", SSD_DIR),
            ssd_block_tokens=_ssd_block(_int(e, "HIBANA_SSD_BLOCK_TOKENS", 256)),
            ssd_trace=_flag(e, "HIBANA_SSD_TRACE"),
            ssd_writers=_positive(e, "HIBANA_SSD_WRITERS", 4),
            ssd_staging_mib=_positive(e, "HIBANA_SSD_STAGING_MIB", 512),
            ssd_chunk_mib=_positive(e, "HIBANA_SSD_CHUNK_MIB", 256),
            kv_format=_str(e, "HIBANA_KV_FORMAT", "fp8"),
            verify_attention=_str(e, "HIBANA_VERIFY_ATTENTION", "auto"),
            kv_pool_tokens=_int(e, "HIBANA_KV_POOL_TOKENS", 0) or None,
            traces=_str(e, "HIBANA_TRACES"),
            traces_max_mib=_int(e, "HIBANA_TRACES_MAX_MIB", 32768),
            trace_confidence=_flag(e, "HIBANA_TRACE_CONFIDENCE"),
            debug_sync=_flag(e, "HIBANA_DEBUG_SYNC"),
            exit_on_failure=_flag(e, "HIBANA_EXIT_ON_FAILURE"),
            bench_verify_state=e.get("HIBANA_BENCH_VERIFY_STATE", "snapshots"),
            moe_keep=_int(e, "HIBANA_MOE_KEEP", 0),
            moe_budget=budget[1],
            moe_budget_per_request=budget[0],
        )

    def replace(self, **changes) -> EngineConfig:
        return dataclasses.replace(self, **changes)

    def describe(self) -> dict:
        """Every field, for `/get_server_info` and run records."""
        return dataclasses.asdict(self)

    def model_cache(self, env_name: str | None) -> str | None:
        """The cache a target names by its variable (`Target.cache_env`)."""
        if env_name == "HIBANA_FLASHNEXT_CACHE":
            return self.flashnext_cache
        return None


_installed: EngineConfig | None = None


def current() -> EngineConfig:
    """The installed configuration; the first call without one installs `from_env()`."""
    global _installed
    if _installed is None:
        _installed = EngineConfig.from_env()
    return _installed


def install(config: EngineConfig) -> EngineConfig:
    global _installed
    _installed = config
    return config


def reset() -> None:
    """Forget the installed value (tests): the next `current()` reads the environment again."""
    global _installed
    _installed = None


@contextmanager
def using(config: EngineConfig):
    global _installed
    previous = _installed
    _installed = config
    try:
        yield config
    finally:
        _installed = previous
