# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next assembled for the engine: hyper-connected decoder layers (GDN or attention,
then routed experts), the PLE before layer 1, the global mixer and a BF16-or-FP8 lm_head.

`forward()` follows the 27B model's contract (`ForwardContext` prefill / decode; `norm` is the
mixer output the head reads; a block drafter's `features` are the mean of a layer's output streams). The routed
experts keep the checkpoint's NVFP4, or come 3-bit from the W3 checkpoint when it carries them (moe.py); every other
matrix is FP8 at load (`HIBANA_FLASHNEXT_TRUNK=bf16` keeps the checkpoint's BF16 for parity runs).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from hibana.distributed import all_gather, all_reduce, div_even, get_tp_info
from hibana.engine.config import current
from hibana.engine.context import ForwardContext, scratch_prefill_context
from hibana.engine.contracts import ForwardResult
from hibana.kernels import flashnext_fused as fk
from hibana.kernels import ops
from hibana.model.flashnext.attention import FlashNextAttention
from hibana.model.flashnext.gdn import FlashNextGdn
from hibana.model.flashnext.hyper import HyperConnection
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.flashnext.moe import MoeLayer, nvfp4_expert_names
from hibana.model.flashnext.ple import PleLayer
from hibana.model.gdn_plan import prepare_gdn_prefill
from hibana.model import qwen_vision
from hibana.model.rope import PartialRotary
from hibana.target import FLASHNEXT, Target
from hibana.weights import files
from hibana.weights.safetensors import SnapshotWeights
from hibana.weights.sharding import ROW_PARALLEL, ColumnParallel

PREFIX = "model.language_model"
# Layers whose routed experts are being read while one builds: about 1 GiB each (3-bit) or 1.4 GiB (NVFP4).
EXPERTS_AHEAD = 2


def vision_module(target: Target):
    """The tower a Flash-Next-family target serves its images with: the Qwen3.8 tower, or Qwen4's own. Its checkpoint's
    tower has the Qwen3.8 shape but not `qwen_vision`'s arithmetic in BF16 (model/qwen4/vision.py)."""
    if target.vision_tower == "qwen4":
        from hibana.model.qwen4 import vision
        return vision
    if target.vision_tower != "qwen_vision":
        raise ValueError(f"unknown vision tower {target.vision_tower!r}")
    return qwen_vision


class DecoderLayer:
    def __init__(self, w, snap: Path, index: int, kind: str, device: torch.device, rope, ragged, target: Target, precision: str,
                 experts3=None):
        p = f"{PREFIX}.layers.{index}"
        self.index, self.kind = index, kind
        hc, hidden, eps = target.hc_count, target.hidden_size, target.rms_norm_eps
        self.ple = PleLayer(w, snap, f"{p}.ple", device, target, TrunkLinear, precision) if (index + 1) in target.ple_layer_ids else None
        self.attn_hc = HyperConnection.load(w, f"{p}.attn_hyper_connection", hc, hidden, eps, device)
        self.mlp_hc = HyperConnection.load(w, f"{p}.mlp_hyper_connection", hc, hidden, eps, device)
        if kind == "full_attention":
            self.mixer = FlashNextAttention(w, f"{p}.self_attn", index, device, rope, ragged, target, precision)
        else:
            self.mixer = FlashNextGdn(w, f"{p}.linear_attn", index, device, target, precision)
        self.moe = MoeLayer(w, f"{p}.mlp", device, target, TrunkLinear, precision, w3=experts3)

    @property
    def bytes(self) -> int:
        return (self.attn_hc.bytes + self.mlp_hc.bytes + self.mixer.bytes + self.moe.bytes + (self.ple.bytes if self.ple else 0))

    def forward(self, hyper: torch.Tensor, input_ids: torch.Tensor, ctx: ForwardContext, eos: int, normed=None,
                then: "DecoderLayer | None" = None, tap: tuple[dict, int] | None = None):
        """-> (hyper', its norm under the next layer's attention hyper-connection or None). `normed` is this layer's
        from the previous layer; `then` the next layer, whose norm the last combine computes when no PLE comes between.
        `tap` (features, key): this layer's attention input stored there, as new storage (`Target.draft_features`)."""
        if self.ple is not None:
            hyper = hyper + self.ple.forward(hyper, input_ids, ctx, eos)
            normed = None
        h, res = self.attn_hc.mix(hyper, normed)
        if tap is not None:
            tap[0][tap[1]] = h.clone()
        # The mixer's and the experts' last projections are row-parallel: sum the ranks' partial outputs.
        h = all_reduce(self.mixer.forward(h, ctx))
        hyper, normed = self.attn_hc.combine(h, res, then=self.mlp_hc)
        h, res = self.mlp_hc.mix(hyper, normed)
        h = all_reduce(self.moe(h, ctx))
        if then is None or then.ple is not None:
            return self.mlp_hc.combine(h, res), None
        return self.mlp_hc.combine(h, res, then=then.attn_hc)


def _w3_expert_saving(target: Target) -> int:
    """Resident bytes the 3-bit routed experts save against NVFP4 (codes + group scales + row scales against
    E2M1 + block scales): 17.2 GiB over the 48 layers."""
    i, h = target.moe_intermediate_size, target.hidden_size
    weights = 3 * i * h
    nvfp4 = weights // 2 + weights // 16
    w3 = weights * 3 // 8 + weights // 32 + (2 * i + h) * 4
    return target.num_layers * target.num_experts * (nvfp4 - w3)


class FlashNext:
    def __init__(self, snap: Path, device: torch.device | str = "cuda", log=print, target: Target = FLASHNEXT, precision: str | None = None, **_ignored):
        from hibana.cache.ledger import check_load_headroom
        tp = get_tp_info()
        # This rank's share (`Target.shard`): every layer loads and computes its own heads and expert columns; the
        # MTP draft head is replicated and builds from the whole geometry.
        self.full_target = target
        self._extras = None
        self.precision = precision or current().flashnext_trunk  # bf16 | fp8
        # The calibrated 3-bit copies (HIBANA_W3_DECODE with HIBANA_W3_CHECKPOINT). When the checkpoint carries the
        # routed experts and HIBANA_FLASHNEXT_EXPERTS is not nvfp4, those are the only expert copy: the NVFP4
        # experts are never read. Under tensor parallelism each rank holds half of them, whole (expert parallel).
        calibrated = None
        if current().w3_decode:
            if not current().w3_checkpoint:
                raise ValueError("Flash-Next's 3-bit copies are calibrated only: HIBANA_W3_DECODE=1 needs HIBANA_W3_CHECKPOINT")
            from hibana.weights.w3_checkpoint import CalibratedWeights
            calibrated = CalibratedWeights(current().w3_checkpoint, revision=target.model_revision)
        expert_layers = calibrated.expert_layers() if calibrated and current().flashnext_experts != "nvfp4" else set()
        if expert_layers and expert_layers != set(range(target.num_layers)):
            raise ValueError(f"the W3 checkpoint carries routed experts for {len(expert_layers)} of {target.num_layers} layers")
        vision = current().vision
        tower = vision_module(target)
        # the experts dominate, and each rank loads its half (the vision tower, replicated, whole)
        check_load_headroom((target.weight_load_peak_bytes - (_w3_expert_saving(target) if expert_layers else 0)) // tp.size
                            + (tower.VISION_BYTES if vision else 0))
        self.device = torch.device(device)
        cfg = target.load_model_config(snap)
        types = target.layer_types_of(cfg)
        self.target = target = target.shard(tp.size)
        self.eos = int(cfg["text_config"]["eos_token_id"])
        started = time.perf_counter()
        w = SnapshotWeights(snap)
        self.embed = w.get(f"{PREFIX}.embed_tokens.weight").to(self.device)
        self.rope = PartialRotary(target.head_dim, target.rotary_dim, target.rope_theta, target.max_position_embeddings, self.device,
                                  mrope_section=qwen_vision.mrope_section(cfg) if vision else None)
        self.ragged = ops.RaggedAttention(self.device, target.num_attention_heads, target.num_kv_heads, target.head_dim)
        self.layers: list[DecoderLayer] = []

        def ahead(i: int) -> None:
            """Start reading layer i's routed experts, the bulk of a layer, on the read pool (`weights/files.py`)."""
            if i < len(types):
                if expert_layers:
                    calibrated.ahead(calibrated.expert_names(i))
                else:
                    w.ahead(nvfp4_expert_names(f"{PREFIX}.layers.{i}.mlp", target.num_experts))

        try:
            for i in range(EXPERTS_AHEAD):
                ahead(i)
            for i, kind in enumerate(types):
                ahead(i + EXPERTS_AHEAD)
                experts3 = (calibrated.load_experts(i, target.num_experts, self.full_target.moe_intermediate_size, target.hidden_size, self.device)
                            if expert_layers else None)
                self.layers.append(DecoderLayer(w, snap, i, kind, self.device, self.rope, self.ragged, target, self.precision, experts3))
                w.close()  # the PLE keeps its own maps
                if log and (i + 1) % 8 == 0:
                    log(f"  loaded {i + 1}/{len(types)} layers ({time.perf_counter() - started:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB)")
        except BaseException:
            files.discard()
            raise
        if log and expert_layers:
            log(f"  experts: 3-bit from {current().w3_checkpoint} ({sum(layer.moe.expert_bytes for layer in self.layers) / 2**30:.1f} GiB)")
        self.mixer = HyperConnection.load(w, f"{PREFIX}.hyper_connection_mixer", target.hc_count, target.hidden_size, target.rms_norm_eps, self.device,
                                          combine=False)
        # Vocabulary-parallel: each rank scores its rows of the vocabulary and `logits` gathers them.
        self.lm_head = TrunkLinear.load(w, ["lm_head.weight"], self.device, self.precision,
                                        ColumnParallel((div_even(target.vocab_size, tp.size),)))
        self.vision = tower.load(w, self.device, cfg, current().vision_max_pixels, log) if vision else None
        w.close()
        torch.cuda.synchronize()
        # Bytes one decode token streams: the trunk, the head, one embedding row and its routed experts.
        expert_bytes = self.layers[0].moe.expert_bytes // target.num_experts
        trunk = sum(layer.bytes - layer.moe.bytes for layer in self.layers) + sum(layer.moe.router.numel() * 2 + layer.moe.shared_gate_up.bytes + layer.moe.shared_down.bytes for layer in self.layers)
        self.stream_bytes = trunk + self.mixer.bytes + self.lm_head.bytes + len(self.layers) * target.experts_per_token * expert_bytes
        self.w3_identity = self.attach_calibrated(calibrated, log) if calibrated else None
        if log:
            log(f"  weights loaded in {time.perf_counter() - started:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated "
                f"({self.precision} trunk, {self.stream_bytes / 1e9:.2f} GB per decode token)")

    def register_pages(self, kv_pool) -> None:
        """Per-page rows beyond K/V in the executor's KV pool: the indexer's index keys."""
        for layer in self.layers:
            indexer = getattr(layer.mixer, "indexer", None)
            if indexer is not None:
                indexer.register(kv_pool)

    def linears(self):
        """Every trunk projection by name (`weights/linear.py`): attention qkv/o, GDN in_qkv/in_z/out,
        shared-expert gate_up/down, PLE key/value, the hyper-connection mixers' down/up, and the lm_head.
        The routed experts are not linears (the fused MoE kernel reads them)."""
        for layer in self.layers:
            p = f"layers.{layer.index}"
            for name in ("qkv", "o", "in_qkv", "in_z", "out"):
                lin = getattr(layer.mixer, name, None)
                if lin is not None:
                    yield f"{p}.mixer.{name}", lin
            yield f"{p}.mlp.shared_gate_up", layer.moe.shared_gate_up
            yield f"{p}.mlp.shared_down", layer.moe.shared_down
            if layer.ple is not None:
                yield f"{p}.ple.key_proj", layer.ple.key_proj
                yield f"{p}.ple.value_proj", layer.ple.value_proj
            for hc_name in ("attn_hc", "mlp_hc"):
                hc = getattr(layer, hc_name)
                yield f"{p}.{hc_name}.down", hc.down
                yield f"{p}.{hc_name}.up", hc.up
        yield "mixer.down", self.mixer.down
        yield "mixer.up", self.mixer.up
        yield "lm_head", self.lm_head

    def attach_calibrated(self, calibrated, log=print) -> str:
        """Calibrated 3-bit decode copies (hibana/weights/flashnext_w3_calibrate.py) over the FP8 trunk, by `linears()` name;
        calls of at most 64 rows then read them (`TrunkLinear.__call__`), prefill keeps the FP8 weights. The routed
        experts' entries (`layers.N.experts.*`) were loaded with the layers, or skipped."""
        if self.precision != "fp8":
            raise ValueError("calibrated 3-bit trunk copies go over the FP8 trunk (HIBANA_FLASHNEXT_TRUNK=fp8)")
        if isinstance(calibrated, (str, Path)):
            from hibana.weights.w3_checkpoint import CalibratedWeights
            calibrated = CalibratedWeights(calibrated, revision=self.full_target.model_revision)
        linears = dict(self.linears())
        names = [name for name in calibrated.weights if ".experts." not in name]
        missing = sorted(set(names) - set(linears))
        if missing:
            raise ValueError(f"calibrated names not in this model: {missing[:4]}")
        # a part the 3-bit format cannot hold (the shared down's 320 columns)
        skipped = [name for name in names if linears[name].shard is ROW_PARALLEL and linears[name].in_features % 128]
        loads = [(name, linears[name], linears[name].shard) for name in names if name not in skipped]
        for (_, lin, _), w3 in zip(loads, calibrated.load_many(loads)):
            lin.w3 = w3
        if log:
            log(f"  w3: {len(names) - len(skipped)} calibrated trunk matrices from {calibrated.directory}"
                + (f"; {len(skipped)} tensor-parallel parts stay FP8 (input width not a multiple of 128)" if skipped else ""))
        return calibrated.identity

    def forward_extras(self):
        """The side inputs this model's forwards need beyond the ForwardContext (model/flashnext/extras.py)."""
        if self._extras is None:
            from hibana.model.flashnext.extras import FlashNextExtras
            self._extras = FlashNextExtras(self)
        return self._extras

    def register_state(self, pool) -> None:
        """Allocate this model's per-slot state beyond the GDN's in the executor's state pool."""
        if self.ple is not None:
            self.ple.register(pool)

    @property
    def ple(self) -> PleLayer | None:
        for layer in self.layers:
            if layer.ple is not None:
                return layer.ple
        return None

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext, capture: bool = False) -> ForwardResult:
        if ctx.mode == "prefill":
            prepare_gdn_prefill(ctx, len(input_ids), input_ids.device)
        x = torch.nn.functional.embedding(input_ids, self.embed)
        if ctx.media_rows is not None:
            x.index_copy_(0, ctx.media_rows, ctx.media_embeds)
        hyper = torch.cat([x] * self.target.hc_count, dim=-1)
        ctx.capture = capture
        out: dict = {"input_ids": input_ids, "positions": ctx.positions}
        if capture:
            out["embed"] = x
            out["layers"] = []
        normed = None
        # A block drafter's features: the mean of a layer's output streams, or (Qwen4's DFlash2) the next layer's
        # attention input, the streams as that layer's hyper-connection mixes them (SGLang's Qwen4 capture)
        attn_input = self.target.draft_features == "attn_input"
        for i, layer in enumerate(self.layers):
            then = self.layers[i + 1] if i + 1 < len(self.layers) else None
            tapped = layer.index == ctx.feature_request.queries
            if tapped:
                layer.mixer.tap = out.setdefault("features", {})
            tap = (out.setdefault("features", {}), layer.index - 1) \
                if attn_input and layer.index - 1 in ctx.feature_request.layers else None
            hyper, normed = layer.forward(hyper, input_ids, ctx, self.eos, normed, then, tap)
            if tapped and ctx.mode == "verify" and layer.mixer.signal is not None:
                layer.mixer.signal()
            if layer.index in ctx.feature_request.layers and not attn_input:
                if "features" not in out:
                    out["features"] = {}
                # A block drafter reads the mean of the layer's output streams (SGLang's capture for this model's
                # DFlash2 draft, in FP32), as new storage.
                out["features"][layer.index] = fk.stream_mean(hyper, self.target.hc_count, self.target.hidden_size)
            if capture:
                out["layers"].append((hyper, None))
        # `norm` is the stream the head reads: the hyper-connected residual before the global
        # mixer (the MTP head consumes the same stream); `logits()` applies the mixer.
        out["norm"] = hyper
        return out

    def prefill(self, input_ids: torch.Tensor, capture: bool = False) -> dict:
        """Stand-alone prefill without pools (parity tools)."""
        return self.forward(input_ids, scratch_prefill_context(input_ids.shape[0], self.device), capture)

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: the hyper stream [T, hc*H] from `forward()["norm"]` -> logits [T, V]."""
        return all_gather(self.lm_head(self.mixer.mix(hidden)[0]))

    @torch.inference_mode()
    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: [T, H] rows a block drafter computed -> logits [T, V] from the lm_head alone (no mixer)."""
        return all_gather(self.lm_head(hidden))
