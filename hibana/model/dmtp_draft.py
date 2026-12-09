# SPDX-License-Identifier: Apache-2.0
"""DMTP block drafter (Qwen4-35B-A3B `Piggy12/Qwen4-35B-A3B-dmtp`): reference model in plain PyTorch.

DMTP (arXiv 2611.37561) drafts the first token T1 with the target's native MTP head and the next six with a DFlash-style
block drafter. The block is always eight rows `[A, T1, M+1 .. M+6]` (A the last committed token, M the checkpoint's mask
token id, consecutive ids); T1's embedding carries a low-rank residual of the MTP head's input `h_mtp`:

    emb[1] += proj(down_proj(RMSNorm(h_mtp)))              (linear, no activation, standard RMSNorm gamma)

The block runs through five hyper-connection decoder layers (four streams, `gated_residual_simple`, per-branch Gemma
norm) whose attention reads the target's tapped features as context K/V: layers 0-3 a 2048-token sliding window (query
relative), layer 4 the whole context; the block itself is attended non-causally. Rows 1..6 of the final hyper-connection
mixer's output score T2..T7 (each row predicts the NEXT slot), through the candidate selector whose first predecessor is T1.

The equations follow the publisher's checkpoint and the Apache-2.0 SGLang implementation (`models/dflash.py`,
`speculative/dmtp_qsa_contract.py`, `layers/hyperconnection.py` of the `sglang-dmtp` fork; see THIRD_PARTY_NOTICES.md).
This module is the eager reference: attention is a masked softmax over gathered K/V, the kernels come later.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.model.flashnext.hyper import grouped_gemma_rms

BLOCK = 8  # [A, T1, six masks]
TAIL = 6  # the block rows 1..6 that score T2..T7
MAX_DEPTH = 1 + TAIL  # T1 + six: the verify block is eight rows wide


def gemma_rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """(1 + w) * x / rms(x), FP32 inside (the checkpoint's zero-centered gamma)."""
    v = x.float()
    return ((v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)) * (1.0 + weight.float())).to(x.dtype)


def rope_tables(rotary_dim: int, theta: float, capacity: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim))
    angles = torch.arange(capacity, device=device, dtype=torch.float32)[:, None] * inv[None]
    return angles.cos(), angles.sin()


def rotate_partial(x: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """Neox rotation of the first `rotary_dim` channels of x [N, heads, head_dim]; the rest pass through."""
    c, s = cos[positions].to(x.dtype)[:, None], sin[positions].to(x.dtype)[:, None]
    a, b, rest = x[..., :rotary_dim // 2], x[..., rotary_dim // 2:rotary_dim], x[..., rotary_dim:]
    return torch.cat([a * c - b * s, b * c + a * s, rest], dim=-1)


def hc_mix(hyper: torch.Tensor, w: dict, prefix: str, hc: int, hidden: int, eps: float):
    """GatedResidual.mix: normed = grouped Gemma norm; gate = sigmoid(up(silu(down(normed) / hc))); mean over streams."""
    normed = grouped_gemma_rms(hyper, w[f"{prefix}.hc_norm.weight"], eps, hidden)
    gate = torch.sigmoid(F.linear(F.silu(F.linear(normed, w[f"{prefix}.input_mix_weight_down.weight"]) / hc),
                                  w[f"{prefix}.input_mix_weight_up.weight"]))
    mixed = (gate.unflatten(-1, (hc, hidden)) * normed.unflatten(-1, (hc, hidden))).mean(-2)
    return mixed.to(hyper.dtype), (hyper, normed)


def hc_combine(block: torch.Tensor, residuals, w: dict, prefix: str, hc: int) -> torch.Tensor:
    """GatedResidual.combine: hyper' = hyper + block * 2 * sigmoid(inject(normed) / hc), per stream."""
    hyper, normed = residuals
    inject = 2 * torch.sigmoid(F.linear(normed, w[f"{prefix}.block_inject_weight.weight"]) / hc)
    return (hyper.unflatten(-1, (hc, -1)) + block.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2).to(hyper.dtype)


def convolve(x: torch.Tensor, coefficients: torch.Tensor, base: torch.Tensor, group: int) -> torch.Tensor:
    """The block-local two-tap grouped convolution (x [B, S, H]; the first row's predecessor is zero):
    out = sum over taps of (base[tap] + coefficients[tap]) * shifted(x, tap). coefficients [B, S, 2, H // group]."""
    b, s, h = x.shape
    grouped = x.view(b, s, h // group, group)
    shifted = (grouped, F.pad(grouped[:, :-1], (0, 0, 0, 0, 1, 0)))
    out = torch.zeros_like(grouped)
    for tap, values in enumerate(shifted):
        out = out + (base[tap].view(1, 1, h // group, group) + coefficients[:, :, tap, :, None]) * values
    return out.flatten(-2)


def attend(q, k_ctx, v_ctx, pos_ctx, k_blk, v_blk, q_pos, window):
    """One request: q [S, heads, d] against its context (rows at pos_ctx; within `window` of the query when set) and the
    whole block (non-causal). The scale is 1/sqrt(d); K/V heads are shared by groups of query heads."""
    heads, kv_heads, d = q.shape[1], k_blk.shape[1], q.shape[2]
    keys, values = torch.cat([k_ctx, k_blk]), torch.cat([v_ctx, v_blk])
    keep = torch.ones((q.shape[0], keys.shape[0]), dtype=torch.bool, device=q.device)
    if window is not None and len(pos_ctx):
        keep[:, :len(pos_ctx)] = (q_pos[:, None] - pos_ctx[None, :]) <= window
    keys = keys.repeat_interleave(heads // kv_heads, dim=1)
    values = values.repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("shd,nhd->hsn", q.float(), keys.float()) / math.sqrt(d)
    scores = scores.masked_fill(~keep[None], float("-inf"))
    return torch.einsum("hsn,nhd->shd", torch.softmax(scores, dim=-1), values.float()).to(q.dtype)


class DmtpConfig:
    """The checkpoint's geometry and contract, validated: this module implements exactly the Piggy12 form."""

    def __init__(self, cfg: dict):
        d = cfg["dflash_config"]
        self.raw = cfg
        self.hidden, self.heads, self.kv_heads, self.head_dim = (cfg["hidden_size"], cfg["num_attention_heads"],
                                                                 cfg["num_key_value_heads"], cfg["head_dim"])
        self.layers, self.eps = cfg["num_hidden_layers"], cfg.get("rms_norm_eps", 1e-6)
        self.hc, self.hc_lowrank = d["hc_count"], d["hc_lowrank"]
        self.rotary_dim = int(self.head_dim * cfg["partial_rotary_factor"])
        self.theta = cfg["rope_theta"]
        self.mask_token, self.window = d["mask_token_id"], d["swa_window_size"]
        self.taps = tuple(d["target_layer_ids"])
        self.full_layers = tuple(d["full_attention_layer_ids"])
        self.group = d["conv_group_size"]
        self.clip_mlp = float(d.get("clip_mlp_output") or 0.0)
        self.top_k, self.rank = d["selector_top_k"], d["mtp_t1_residual_rank"]
        self.residual_eps = d.get("mtp_t1_residual_eps", 1e-6)
        want = {"mtp_t1_residual": True, "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm", "use_hc": True,
                "hc_method": "gated_residual_simple", "hc_per_branch_norm": True, "mask_mode": "consecutive",
                "block_size": BLOCK, "is_causal": False, "use_attn_output_gate": True, "kv_inject_method": "fc",
                "conv_kernel_size": 2, "use_final_hc_mixer": True, "has_final_layernorm": False,
                "mtp_t1_residual_norm_zero_centered_gamma": False, "has_draft_embedding": False,
                "scored_query_slots": list(range(1, 1 + TAIL)), "mtp_t1_input_slot": 1}
        merged = {**cfg, **d}
        for key, value in want.items():
            if merged.get(key) != value:
                raise ValueError(f"unsupported DMTP draft: {key} = {merged.get(key)!r}, expected {value!r}")
        if d.get("zero_centered_gamma", {}).get("block_norms") is not True or d["zero_centered_gamma"].get("hidden_norm") is not True:
            raise ValueError("unsupported DMTP draft: block and context norms must be zero-centered")
        if len(self.taps) != 5 or self.taps[-1] != cfg["num_target_layers"] - 1:
            raise ValueError("unsupported DMTP draft: the last tap is the target's final hyper-connection mixer output")
        if len(cfg["layer_types"]) != self.layers or {i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"} != set(self.full_layers):
            raise ValueError("unsupported DMTP draft: layer types disagree with full_attention_layer_ids")

    def full(self, layer: int) -> bool:
        return layer in self.full_layers


def is_dmtp_config(cfg: dict) -> bool:
    d = cfg.get("dflash_config") or {}
    return bool(d.get("mtp_t1_residual")) or bool(d.get("mtp_prefix"))


class DmtpDraftModel:
    """Weights and math of the block drafter. State (context K/V, features) lives with the proposer."""

    final_norm = True  # the last tap is the target's final mixer output, computed from its `norm` stream
    max_depth = MAX_DEPTH

    def __init__(self, cfg: dict, weights: dict, target, *, source: str = "", max_context: int = 4096):
        self.dc = DmtpConfig(cfg)
        self.cfg, self.weights, self.target, self.source = cfg, weights, target, source
        self.device = weights["fc.weight"].device
        self.dtype = weights["fc.weight"].dtype
        self.features = self.dc.taps[:-1]  # tapped through the target's attention inputs; the last is the final norm
        self.hidden, self.kv_heads, self.head_dim, self.layers = self.dc.hidden, self.dc.kv_heads, self.dc.head_dim, self.dc.layers
        self.window, self.mask_token = self.dc.window, self.dc.mask_token
        if self.hidden != target.embed.shape[1]:
            raise ValueError(f"the draft's hidden width {self.hidden} is not the target's embedding width {target.embed.shape[1]}")
        self.set_capacity(max_context)
        from hibana.proposers.draft_head import TargetHead
        self.draft_head = TargetHead(lambda x: self.target.head_logits(x))

    @classmethod
    def load(cls, snapshot, target, max_context: int, *, device=None) -> "DmtpDraftModel":
        from safetensors import safe_open
        snapshot = Path(snapshot)
        cfg = json.loads((snapshot / "config.json").read_text())
        if not is_dmtp_config(cfg):
            raise ValueError("not a DMTP draft: dflash_config has no mtp_t1_residual")
        device = device or target.device
        with safe_open(str(snapshot / "model.safetensors"), framework="pt", device="cpu") as f:
            weights = {k: f.get_tensor(k).clone().to(device) for k in f.keys()}
        return cls(cfg, weights, target, source=str(snapshot), max_context=max_context)

    def set_capacity(self, max_context: int) -> None:
        self.cos, self.sin = rope_tables(self.dc.rotary_dim, self.dc.theta, max_context + 32, self.device)

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.weights.values(), self.cos, self.sin))

    @property
    def feature_width(self) -> int:
        return self.weights["fc.weight"].shape[1] // len(self.dc.taps)

    # ---- the context: target features -> per-layer K/V -------------------------------------------------------------
    def project_features(self, features: dict, norm: torch.Tensor) -> torch.Tensor:
        """features {layer: [N, W]} for `self.features` and `norm` [N, W] (the target's final mixer output) -> [N, hidden]."""
        joined = torch.cat([features[i] for i in self.features] + [norm], dim=-1)
        return gemma_rms(F.linear(joined, self.weights["fc.weight"]), self.weights["hidden_norm.weight"], self.dc.eps)

    def context_kv(self, hidden: torch.Tensor, positions: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each layer's rotated keys and values of the context rows: [N, kv_heads, head_dim] each."""
        out = []
        for layer in range(self.layers):
            p = f"layers.{layer}.self_attn."
            k = F.linear(hidden, self.weights[p + "k_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
            v = F.linear(hidden, self.weights[p + "v_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
            k = rotate_partial(gemma_rms(k, self.weights[p + "k_norm.weight"], self.dc.eps), positions, self.cos, self.sin, self.dc.rotary_dim)
            out.append((k, v))
        return out

    # ---- T1 conditioner ----------------------------------------------------------------------------------------------
    def residual(self, h_mtp: torch.Tensor) -> torch.Tensor:
        """Delta added to T1's embedding: proj(down_proj(RMSNorm(h_mtp))), h_mtp the MTP head's input [B, hidden]."""
        w = self.weights
        normed = F.rms_norm(h_mtp, (self.hidden,), w["mtp_prefix_conditioner.norm.weight"], self.dc.residual_eps)
        return F.linear(F.linear(normed, w["mtp_prefix_conditioner.down_proj.weight"]), w["mtp_prefix_conditioner.proj.weight"])

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        if hasattr(self.target, "embed_ids"):
            return self.target.embed_ids(tokens.reshape(-1)).view(*tokens.shape, -1)
        return F.embedding(tokens, self.target.embed)

    def block_ids(self, anchor: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
        """[B, 8]: A, T1 and the six consecutive mask ids after `mask_token` (M+1 .. M+6)."""
        masks = self.mask_token + 1 + torch.arange(TAIL, device=anchor.device, dtype=anchor.dtype)
        return torch.cat([anchor[:, None], t1[:, None].to(anchor.dtype), masks[None].expand(len(anchor), -1)], dim=1)

    # ---- the block ---------------------------------------------------------------------------------------------------
    def forward(self, ids: torch.Tensor, positions: torch.Tensor, h_mtp: torch.Tensor, context: list) -> torch.Tensor:
        """ids [B, 8] and positions [B, 8] (L .. L+7), h_mtp [B, hidden]; context[b][layer] = (keys, values, positions) of
        request b's committed rows -> the final mixer's output [B, 8, hidden]. The reference attention: a masked softmax
        over each request's gathered rows."""
        dc = self.dc
        b, s = ids.shape

        def reference(layer, q, k, v):
            attended = []
            for r in range(b):
                rows = slice(r * s, (r + 1) * s)
                kc, vc, pc = context[r][layer]
                attended.append(attend(q[rows], kc, vc, pc, k[rows], v[rows], positions[r], None if dc.full(layer) else dc.window))
            return torch.stack(attended).reshape(b, s, dc.heads * self.head_dim)
        return self.run_block(ids, positions, h_mtp, reference)

    def run_block(self, ids: torch.Tensor, positions: torch.Tensor, h_mtp: torch.Tensor, attention) -> torch.Tensor:
        """The block's layers with the attention supplied: `attention(layer, q, k, v)` takes the rotated queries
        [B * 8, heads, head_dim] and the block's own keys (rotated) and values [B * 8, kv_heads, head_dim] and returns
        [B, 8, heads * head_dim]. The reference reads gathered context rows; the paged one (`proposers/dmtp_graphs.py`)
        writes the block's rows into the K/V caches and attends through FlashInfer, so the whole call can be captured."""
        w, dc = self.weights, self.dc
        b, s = ids.shape
        if s != BLOCK:
            raise ValueError("the trained block is eight rows")
        emb = self.embed(ids)
        emb = torch.cat([emb[:, :1], emb[:, 1:2] + self.residual(h_mtp).to(emb.dtype)[:, None], emb[:, 2:]], dim=1)
        hyper = emb.repeat(1, 1, dc.hc)
        for layer in range(self.layers):
            p = f"layers.{layer}."
            mixed, res = hc_mix(hyper, w, p + "attn_hc", dc.hc, self.hidden, dc.eps)
            x, coef = self._prepare_conv(mixed, p + "attention_conv")
            flat = x.reshape(-1, self.hidden)
            sa = p + "self_attn."
            q = gemma_rms(F.linear(flat, w[sa + "q_proj.weight"]).view(-1, dc.heads, self.head_dim), w[sa + "q_norm.weight"], dc.eps)
            k = gemma_rms(F.linear(flat, w[sa + "k_proj.weight"]).view(-1, self.kv_heads, self.head_dim), w[sa + "k_norm.weight"], dc.eps)
            v = F.linear(flat, w[sa + "v_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
            pos = positions.reshape(-1)
            q, k = (rotate_partial(t, pos, self.cos, self.sin, dc.rotary_dim) for t in (q, k))
            attn = attention(layer, q, k, v) * torch.sigmoid(F.linear(x, w[sa + "output_gate_proj.weight"]))
            hyper = hc_combine(self._finish_conv(F.linear(attn, w[sa + "o_proj.weight"]), coef, p + "attention_conv"), res, w, p + "attn_hc", dc.hc)
            mixed, res = hc_mix(hyper, w, p + "mlp_hc", dc.hc, self.hidden, dc.eps)
            x, coef = self._prepare_conv(mixed, p + "mlp_conv")
            out = F.linear(F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
            out = self._finish_conv(out, coef, p + "mlp_conv")
            if dc.clip_mlp:
                out = out.clamp(-dc.clip_mlp, dc.clip_mlp)
            hyper = hc_combine(out, res, w, p + "mlp_hc", dc.hc)
        return hc_mix(hyper, w, "hc_mixer", dc.hc, self.hidden, dc.eps)[0]

    def _prepare_conv(self, x, name):
        w, dc = self.weights, self.dc
        coefficients = F.linear(x, w[name + ".kernel_projection.weight"]).view(*x.shape[:-1], 2, 2, self.hidden // dc.group)
        return convolve(x, coefficients[:, :, 0], w[name + ".base_kernel"][0], dc.group), coefficients[:, :, 1]

    def _finish_conv(self, x, coefficients, name):
        return convolve(x, coefficients, self.weights[name + ".base_kernel"][1], self.dc.group)

    # ---- the tail: rows 1..6 -> T2..T7 -------------------------------------------------------------------------------
    def selector(self, rows: torch.Tensor, t1: torch.Tensor):
        """rows [B, 6, hidden] (block rows 1..6) and T1 [B] -> (candidates [B, 6, k], scores [B, 6, k, k]): the sparse
        conditional lattice DFlash2 uses, whose first predecessor is T1 (not the anchor)."""
        w, k = self.weights, self.dc.top_k
        values, candidates = self.draft_head.topk(rows.reshape(-1, self.hidden), k)
        values, candidates = values.view(*rows.shape[:2], k), candidates.view(*rows.shape[:2], k)
        gate = F.linear(rows, w["candidate_selector.hidden_projection.weight"])
        predecessors = torch.cat([t1[:, None, None].to(candidates.dtype).expand(-1, 1, k), candidates[:, :-1]], dim=1)
        a = w["candidate_selector.predecessor_codebook"][predecessors]
        bk = w["candidate_selector.successor_codebook"][candidates]
        scores = (a * gate[:, :, None]) @ bk.transpose(-1, -2) + values[:, :, None]
        return candidates, scores


def greedy_walk(candidates: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """The lattice's greedy path: slot 0 takes its best candidate, slot j the best one after slot j-1's choice.
    candidates [B, S, k], scores [B, S, k, k] (predecessor, candidate) -> tokens [B, S]. The CUDA kernel is
    `kernels/draft_selection.greedy_lattice`; this is the same walk for CPU tests."""
    b, steps, _ = candidates.shape
    index = scores[:, 0, 0].argmax(-1)
    path = [index]
    for j in range(1, steps):
        index = scores[torch.arange(b), j, index].argmax(-1)
        path.append(index)
    return candidates.gather(-1, torch.stack(path, dim=1)[..., None])[..., 0]
