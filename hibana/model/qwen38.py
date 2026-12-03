"""Qwen3.8-27B hybrid model assembled from the layer modules.

`forward()` runs a prefill (one fresh sequence) or a decode step (a batch of
one new token each) according to the ForwardContext. Per-layer capture keeps
the reference's layout: each decoder layer yields (hidden_states, residual)
where residual is the stream before this layer's MLP output is added.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from hibana.target import QWEN38, Target
from hibana.engine.context import ForwardContext, scratch_prefill_context
from hibana.model.gdn_plan import prepare_gdn_prefill
from hibana.engine.contracts import ForwardResult
from hibana.distributed import all_gather, all_reduce, div_even, get_tp_info
from hibana.kernels import ops
from hibana.model.attention import Attention
from hibana.model.gdn import GatedDeltaNet
from hibana.model import qwen_vision
from hibana.model.mlp import Mlp
from hibana.model.norm import GemmaRMSNorm
from hibana.model.rope import PartialRotary
from hibana.weights.modelopt import load_nvfp4_linear
from hibana.weights.sharding import ColumnParallel
from hibana.weights.safetensors import SnapshotWeights

PREFIX = "model.language_model"


class DecoderLayer:
    def __init__(self, w: SnapshotWeights, index: int, kind: str, device: torch.device, rope: PartialRotary, ragged: ops.RaggedAttention, fused_silu_quant: bool,
                 target: Target = QWEN38):
        p = f"{PREFIX}.layers.{index}"
        self.index = index
        self.kind = kind
        self.input_norm = GemmaRMSNorm(w.get(f"{p}.input_layernorm.weight").to(device), target.rms_norm_eps)
        self.post_norm = GemmaRMSNorm(w.get(f"{p}.post_attention_layernorm.weight").to(device), target.rms_norm_eps)
        if kind == "full_attention":
            self.mixer = Attention(w, f"{p}.self_attn", index, device, rope, ragged, target=target)
        else:
            self.mixer = GatedDeltaNet(w, f"{p}.linear_attn", index, device, target=target)
        self.mlp = Mlp(w, f"{p}.mlp", device, target.intermediate_size, fused_silu_quant=fused_silu_quant)
        # The prefill norms with their quantization fused in (CuTe; CUDA only).
        self.residual_norm = None
        if torch.device(device).type == "cuda":
            from hibana.kernels.cute import residual_norm
            self.residual_norm = residual_norm

    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor]:
        inplace = not ctx.capture
        # Prefill hands each norm a block output nothing reads again (selected feature streams are copied after the
        # layer): the norm may overwrite it.
        consume = inplace and ctx.mode == "prefill"
        # Input norm also emits the FP8 input of the mixer's first projection.
        fused = consume and self.residual_norm is not None
        if fused and residual is not None and self.residual_norm.supported(hidden, residual):
            # Prefill: one kernel normalizes in place and writes the FP8 copy (bitwise the two-pass path).
            hidden_q = self.residual_norm.residual_norm_fp8(hidden, residual, self.input_norm.weight, self.input_norm.eps,
                                                       self.mixer.input_scale)
        else:
            hidden, hidden_q, residual = self.input_norm.fused_add_quant(hidden, residual, self.mixer.input_scale, inplace=inplace,
                                                                      verify=ctx.mode == "verify", consume_input=consume)
        # The mixer's and the MLP's last projections are row-parallel: sum the ranks' partial outputs.
        hidden = all_reduce(self.mixer.forward(hidden, ctx, hidden_q))
        if (fused and self.mlp.fused_silu_quant and not ops.w3_decode(self.mlp.gate_up, hidden.shape[0])
                and self.residual_norm.supported(hidden, residual)):
            # Prefill: the post-attention norm writes the MLP's NVFP4 input directly (no BF16 output).
            pre = self.residual_norm.residual_norm_nvfp4(hidden, residual, self.post_norm.weight, self.post_norm.eps,
                                                    self.mlp.gate_up.input_scale_inv)
            return all_reduce(self.mlp(None, prequantized=pre)), residual
        hidden, residual = self.post_norm.fused_add(hidden, residual, inplace=inplace, verify=ctx.mode == "verify",
                                                    consume_input=consume)
        hidden = all_reduce(self.mlp(hidden))
        return hidden, residual

    def prefill(self, hidden: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stand-alone prefill without pools (parity tools)."""
        return self.forward(hidden, residual, scratch_prefill_context(hidden.shape[0], hidden.device))


class Qwen38:
    def __init__(self, snap: Path, device: torch.device | str = "cuda", fused_silu_quant: bool = True, log=print, target: Target = QWEN38):
        from hibana.cache.ledger import check_load_headroom
        from hibana.kernels import w3
        from hibana.engine.config import current
        if current().w3_checkpoint and not w3.enabled():
            raise ValueError("HIBANA_W3_CHECKPOINT requires HIBANA_W3_DECODE=1")
        tp = get_tp_info()
        vision = current().vision
        check_load_headroom(target.weight_load_peak_bytes + (qwen_vision.VISION_BYTES if vision else 0))
        self.device = torch.device(device)
        cfg = target.load_model_config(snap)
        types = target.layer_types_of(cfg)
        # This rank's share: every layer below loads and computes its own heads and MLP columns.
        self.target = target = target.shard(tp.size)
        started = time.perf_counter()
        w = SnapshotWeights(snap)
        self.embed = w.get(f"{PREFIX}.embed_tokens.weight").to(self.device)
        w.close()
        self.rope = PartialRotary(
            target.head_dim,
            target.rotary_dim,
            target.rope_theta,
            target.max_position_embeddings,
            self.device,
            mrope_section=qwen_vision.mrope_section(cfg) if vision else None,
        )
        self.ragged = ops.RaggedAttention(self.device, target.num_attention_heads, target.num_kv_heads, target.head_dim)
        self.layers: list[DecoderLayer] = []
        for i, kind in enumerate(types):
            self.layers.append(DecoderLayer(w, i, kind, self.device, self.rope, self.ragged, fused_silu_quant, target=target))
            # GB10 counts source mappings and CUDA allocations against the
            # same physical pool. No layer retains CPU checkpoint tensors.
            # Reopen a shard on demand rather than holding every source map
            # until the entire model is materialized.
            w.close()
            if log and (i + 1) % 8 == 0:
                log(f"  loaded {i + 1}/{len(types)} layers ({time.perf_counter() - started:.0f}s)")
        self.final_norm = GemmaRMSNorm(w.get(f"{PREFIX}.norm.weight").to(self.device), target.rms_norm_eps)
        # Vocabulary-parallel: each rank scores its rows of the vocabulary and `logits` gathers them.
        self.lm_head = load_nvfp4_linear(w, ["lm_head"], self.device, ColumnParallel((div_even(target.vocab_size, tp.size),)))
        self.vision = qwen_vision.load(w, self.device, cfg, current().vision_max_pixels, log) if vision else None
        w.close()
        torch.cuda.synchronize()
        if log:
            log(f"  weights loaded in {time.perf_counter() - started:.0f}s, "
                f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")
        if w3.enabled():
            w3.attach_model(self, log=log)

    def linears(self):
        """Every projection that has a decode copy, by name (`weights/linear.py`): MLP gate_up/down,
        GDN in_qkv/in_z/out, attention qkv/o."""
        from hibana.weights.w3_checkpoint import model_linears
        return model_linears(self)

    def forward_extras(self):
        """No side inputs beyond the ForwardContext (the model contract, docs/architecture.md)."""
        return None

    def register_pages(self, kv_pool) -> None:
        """No per-page rows beyond K/V."""

    def register_state(self, pool) -> None:
        """No per-slot state beyond the GDN's."""

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext, capture: bool = False) -> ForwardResult:
        """Run one prefill sequence or one decode batch. Returns the final
        normalized hidden states and, when capture is set, per-layer tensors."""
        if ctx.mode == "prefill":
            prepare_gdn_prefill(ctx, len(input_ids), input_ids.device)
        hidden = torch.nn.functional.embedding(input_ids, self.embed)
        if ctx.media_rows is not None:
            hidden.index_copy_(0, ctx.media_rows, ctx.media_embeds)
        ctx.capture = capture
        out: dict = {"input_ids": input_ids, "positions": ctx.positions}
        if capture:
            out["embed"] = hidden
            out["layers"] = []
        residual = None
        for layer in self.layers:
            tapped = layer.index == ctx.feature_request.queries
            if tapped:
                layer.mixer.tap = out.setdefault("features", {})
            hidden, residual = layer.forward(hidden, residual, ctx)
            if tapped and ctx.mode == "verify" and layer.mixer.signal is not None:
                layer.mixer.signal()
            if layer.index in ctx.feature_request.layers:
                if "features" not in out:
                    out["features"] = {}
                # New storage: later in-place residual updates cannot overwrite
                # a selected post-block stream. No work for unrequested layers.
                out["features"][layer.index] = hidden + residual
            if capture:
                out["layers"].append((hidden, residual))
        normed, pre_norm = self.final_norm.fused_add(hidden, residual, verify=ctx.mode == "verify")
        out["norm"] = normed
        out["pre_norm"] = pre_norm  # hidden + residual before the final norm
        return out

    def prefill(self, input_ids: torch.Tensor, capture: bool = False) -> dict:
        """Stand-alone prefill without pools (parity tools)."""
        return self.forward(input_ids, scratch_prefill_context(input_ids.shape[0], self.device), capture)

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return all_gather(ops.nvfp4_linear(hidden, self.lm_head))

    head_logits = logits  # a block drafter's own rows: the same head (no mixer on a plain residual stream)
