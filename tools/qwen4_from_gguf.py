# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B from llama.cpp GGUF files into the checkpoint layout `hibana serve qwen4` reads.

The qwen4 target pins RadixArk's NVFP4 export: routed experts NVFP4 (ModelOpt W4A4, 16-value blocks, E4M3 block
scales, an FP32 global scale shared by gate and up), the PLE n-gram table FP8 with one scale, everything else BF16,
under the Hugging Face names. A model published only as GGUF (a fine-tune or an edited copy such as an uncensored
one) has the same tensors after llama.cpp's conversion (`conversion/qwen4exp.py` at b12969), which this script
undoes:

- linear attention: the V heads llama.cpp reorders from grouped (by K head) to tiled order (`in_proj_qkv` V rows,
  `in_proj_z`, `in_proj_a/b`, `A_log`, `dt_bias`, the conv's V channels, `out_proj` columns) go back to grouped;
  `attn_qkv_gate` = [in_proj_qkv; in_proj_z] and `ssm_beta_alpha` = [in_proj_b; in_proj_a] are split;
  `ssm_a` = -exp(A_log)
- hyper-connections: `hc_*_down_inject` = [input_mix_weight_down; block_inject_weight] is split
- Gemma (zero-centred) norm weights were written as 1 + w: 1 is taken off (not the DeltaNet's own `norm`)
- the indexer's q/k projections are joined back into `index_qk_proj`; MTP `eh_proj` = [fc_embedding | fc_hidden]
  is split by columns; the PLE table is cut back into its 128 shards
- the vision tower (mmproj): the Conv3D patch embedding is rebuilt from its two temporal slices

Quantized GGUF tensors are dequantized (gguf-py) first, so the source should be near-lossless (Q8_0 or BF16):
BF16 tensors from it are as exact as the source, the experts are quantized to NVFP4 here with ModelOpt's recipe
and the activation scales (`input_scale`) come from a reference file of the published export's scalars (the
experts' calibrated input ranges; the fused kernel reads each layer's largest). The PLE table is quantized to FP8
with the reference's table scale.

Usage (CPU only; a few GiB of memory):
  python tools/qwen4_from_gguf.py --gguf MAIN.gguf --mtp MTP.gguf --mmproj MMPROJ.gguf \
      --scalars scalars.safetensors --meta DIR_WITH_CONFIG_AND_TOKENIZER --out SNAPSHOT_DIR
  python tools/qwen4_from_gguf.py ... --check ref.safetensors     # compare against reference slices, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

L = "model.language_model.layers"
NUM_LAYERS, HIDDEN, EXPERTS, INTER = 40, 2048, 256, 512
NK, NV, HK, HV = 16, 32, 128, 128  # DeltaNet: key heads, value heads, key / value head dims
PLE_LAYER, PLE_SHARDS = 1, 128
FP8_MAX, FP4_MAX = 448.0, 6.0
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


# ---------------------------------------------------------------------------------------------------------------------
# GGUF access


class Gguf:
    def __init__(self, path: Path):
        from gguf import GGUFReader
        self.path = Path(path)
        self.reader = GGUFReader(str(path))
        self.t = {t.name: t for t in self.reader.tensors}
        self.fd = os.open(path, os.O_RDONLY)

    def __contains__(self, name):
        return name in self.t

    def field(self, key):
        return self.reader.fields[key].contents()

    def raw(self, name):
        return self.t[name]

    def f32(self, name, index=None) -> torch.Tensor:
        """The tensor dequantized to FP32, in numpy (row-major, ne reversed) order; `index` slices the outermost dim
        before dequantizing (an expert, a row range)."""
        from gguf.quants import dequantize
        t = self.t[name]
        data = t.data if index is None else t.data[index]
        out = dequantize(np.asarray(data), t.tensor_type)
        out = torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))
        self.drop(t, data)
        return out

    def bf16(self, name, rows: int = 16384) -> torch.Tensor:
        """The tensor dequantized straight to BF16, `rows` outer rows at a time (bounded FP32 scratch for big tables)."""
        t = self.t[name]
        n = t.data.shape[0]
        parts = [bf16(self.f32(name, slice(a, min(a + rows, n)))) for a in range(0, n, rows)]
        return torch.cat(parts)

    def drop(self, t, data):
        """Drop the source pages just read from the page cache (the box serves a model from the same disk)."""
        try:
            arr = np.asarray(data)
            start = arr.__array_interface__["data"][0] - t.data.__array_interface__["data"][0] + int(t.data_offset)
            os.posix_fadvise(self.fd, start, arr.nbytes, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def unreorder_v(t: torch.Tensor, dim: int, head_dim: int, nk: int = NK, nv: int = NV) -> torch.Tensor:
    """Inverse of llama.cpp's `_reorder_v_heads(t, dim, nk, nv // nk, head_dim)`: tiled V heads -> grouped by K head."""
    shape = list(t.shape)
    dim %= len(shape)
    per = nv // nk
    t = t.reshape(*shape[:dim], per, nk, head_dim, *shape[dim + 1:]).transpose(dim, dim + 1)
    return t.reshape(shape)


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# NVFP4 (ModelOpt's recipe: weight_scale_2 = amax / (6 * 448); block scale = block amax / (6 * weight_scale_2) in E4M3,
# 0 -> 1; codes round to the nearest E2M1 value, ties to even; two codes a byte, the low nibble first)


def e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    sign = (x < 0).to(torch.uint8)
    mag = x.abs()
    code = torch.searchsorted(E2M1_BOUNDS, mag.contiguous(), right=False).to(torch.uint8)  # bound -> the lower value
    # a magnitude exactly on an odd bound (0.75, 1.75, 3.5) rounds up to the even code (ties to even)
    for b, c in ((0.75, 2), (1.75, 4), (3.5, 6)):
        code = torch.where(mag == b, torch.tensor(c, dtype=torch.uint8), code)
    return code | (sign << 3)


def _nvfp4_try(blocks: torch.Tensor, g: torch.Tensor, top: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blocks [..., n, 16] with each block's largest magnitude mapped to the E2M1 value `top` -> (codes, E4M3 scales,
    squared error per block)."""
    scale = blocks.abs().amax(-1) / (top * g)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).to(torch.float8_e4m3fn)
    step = (scale.float() * g).unsqueeze(-1)
    codes = e2m1_codes(blocks / step)
    err = ((E2M1_VALUES[codes.long()] * step - blocks) ** 2).sum(-1)
    return codes, scale, err


def nvfp4_quantize(w: torch.Tensor, gscale: torch.Tensor, four_over_six: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """w FP32 [..., R, K] and its global scale (broadcastable to [..., 1, 1]) -> (packed uint8 [..., R, K/2], E4M3
    block scales [..., R, K/16]). `four_over_six`: each block maps its largest magnitude to 6 or to 4, whichever
    reconstructs it with less squared error (RadixArk's export does: about 40% of its blocks top out at 4)."""
    *lead, r, k = w.shape
    blocks = w.reshape(*lead, r, k // 16, 16)
    g = gscale.reshape(*lead, 1, 1) if lead else gscale.reshape(1, 1)
    codes, scale, err = _nvfp4_try(blocks, g, FP4_MAX)
    if four_over_six:
        codes4, scale4, err4 = _nvfp4_try(blocks, g, 4.0)
        better = err4 < err
        codes = torch.where(better.unsqueeze(-1), codes4, codes)
        scale = torch.where(better, scale4.view(torch.uint8), scale.view(torch.uint8)).view(torch.float8_e4m3fn)
    codes = codes.reshape(*lead, r, k)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), scale.contiguous()


E2M1_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def nvfp4_dequantize(packed: torch.Tensor, scale: torch.Tensor, gscale) -> torch.Tensor:
    lo, hi = packed & 15, packed >> 4
    codes = torch.stack((lo, hi), -1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).long()
    vals = E2M1_VALUES[codes]
    *lead, r, k = vals.shape
    s = scale.float().reshape(*lead, r, k // 16, 1) * torch.as_tensor(gscale).float().reshape(*([1] * (len(lead) + 3))) \
        if not lead else scale.float().reshape(*lead, r, k // 16, 1) * torch.as_tensor(gscale).float().reshape(*lead, 1, 1, 1)
    return (vals.reshape(*lead, r, k // 16, 16) * s).reshape(*lead, r, k)


# ---------------------------------------------------------------------------------------------------------------------
# Tensor producers: HF name -> tensor (BF16 unless the export stores otherwise)


class Source:
    def __init__(self, main: Path, mtp: Path | None, mmproj: Path | None, scalars: Path | None):
        self.g = Gguf(main)
        self.m = Gguf(mtp) if mtp else None
        self.v = Gguf(mmproj) if mmproj else None
        self.s = None
        if scalars:
            from safetensors.torch import load_file
            self.s = load_file(str(scalars))
        arch = self.g.field("general.architecture")
        if arch != "qwen4exp":
            raise ValueError(f"{main}: architecture {arch!r}, expected qwen4exp")
        geometry = {"block_count": NUM_LAYERS, "embedding_length": HIDDEN, "expert_count": EXPERTS,
                    "expert_feed_forward_length": INTER, "ssm.group_count": NK, "ssm.time_step_rank": NV,
                    "ssm.state_size": HK, "embedding_length_per_layer_input": 128}
        wrong = {k: self.g.field(f"qwen4exp.{k}") for k, v in geometry.items() if self.g.field(f"qwen4exp.{k}") != v}
        if wrong:
            raise ValueError(f"not Qwen4-35B-A3B's geometry: {wrong}")
        self.mtp_block = NUM_LAYERS  # llama.cpp numbers the MTP block after the trunk

    # -- trunk ---------------------------------------------------------------------------------------------------------
    def hc(self, g: Gguf, blk: str, gname: str, hname: str) -> dict:
        di = g.f32(f"{blk}.hc_{gname}_down_inject.weight")  # [down (lowrank rows); inject (4 rows)]
        lowrank = di.shape[0] - 4
        return {f"{hname}.input_mix_weight_down.weight": bf16(di[:lowrank]),
                f"{hname}.block_inject_weight.weight": bf16(di[lowrank:]),
                f"{hname}.input_mix_weight_up.weight": bf16(g.f32(f"{blk}.hc_{gname}_up.weight")),
                f"{hname}.hc_norm.weight": bf16(g.f32(f"{blk}.hc_{gname}_norm.weight") - 1)}

    def attention(self, g: Gguf, blk: str, p: str) -> dict:
        out = {f"{p}.q_proj.weight": bf16(g.f32(f"{blk}.attn_q.weight")),
               f"{p}.k_proj.weight": bf16(g.f32(f"{blk}.attn_k.weight")),
               f"{p}.v_proj.weight": bf16(g.f32(f"{blk}.attn_v.weight")),
               f"{p}.o_proj.weight": bf16(g.f32(f"{blk}.attn_output.weight")),
               f"{p}.q_norm.weight": bf16(g.f32(f"{blk}.attn_q_norm.weight") - 1),
               f"{p}.k_norm.weight": bf16(g.f32(f"{blk}.attn_k_norm.weight") - 1),
               f"{p}.indexer.index_qk_proj.weight": bf16(torch.cat([g.f32(f"{blk}.indexer.q_proj.weight"),
                                                                    g.f32(f"{blk}.indexer.k_proj.weight")])),
               f"{p}.indexer.q_layernorm.weight": bf16(g.f32(f"{blk}.indexer.q_norm.weight") - 1),
               f"{p}.indexer.k_layernorm.weight": bf16(g.f32(f"{blk}.indexer.k_norm.weight") - 1)}
        return out

    def deltanet(self, blk: str, p: str) -> dict:
        g = self.g
        qkvz = g.f32(f"{blk}.attn_qkv_gate.weight")
        qk = 2 * NK * HK
        q_k, v, z = qkvz[:qk], qkvz[qk:qk + NV * HV], qkvz[qk + NV * HV:]
        ba = g.f32(f"{blk}.ssm_beta_alpha.weight")
        conv = g.f32(f"{blk}.ssm_conv1d.weight")  # [channels, kernel]
        conv = torch.cat([conv[:qk], unreorder_v(conv[qk:], 0, HV)])
        return {f"{p}.in_proj_qkv.weight": bf16(torch.cat([q_k, unreorder_v(v, 0, HV)])),
                f"{p}.in_proj_z.weight": bf16(unreorder_v(z, 0, HV)),
                f"{p}.in_proj_b.weight": bf16(unreorder_v(ba[:NV], 0, 1)),
                f"{p}.in_proj_a.weight": bf16(unreorder_v(ba[NV:], 0, 1)),
                f"{p}.A_log": bf16(torch.log(-unreorder_v(g.f32(f"{blk}.ssm_a").reshape(NV, 1), 0, 1).reshape(NV))),
                f"{p}.dt_bias": bf16(unreorder_v(g.f32(f"{blk}.ssm_dt.bias").reshape(NV, 1), 0, 1).reshape(NV)),
                f"{p}.conv1d.weight": bf16(conv.unsqueeze(1)),
                f"{p}.norm.weight": bf16(g.f32(f"{blk}.ssm_norm.weight")),
                f"{p}.out_proj.weight": bf16(unreorder_v(g.f32(f"{blk}.ssm_out.weight"), 1, HV))}

    def moe_small(self, g: Gguf, blk: str, p: str) -> dict:
        return {f"{p}.gate.weight": bf16(g.f32(f"{blk}.ffn_gate_inp.weight")),
                f"{p}.shared_expert_gate.weight": bf16(g.f32(f"{blk}.ffn_gate_inp_shexp.weight").reshape(1, -1)),
                f"{p}.shared_expert.gate_proj.weight": bf16(g.f32(f"{blk}.ffn_gate_shexp.weight")),
                f"{p}.shared_expert.up_proj.weight": bf16(g.f32(f"{blk}.ffn_up_shexp.weight")),
                f"{p}.shared_expert.down_proj.weight": bf16(g.f32(f"{blk}.ffn_down_shexp.weight"))}

    def ple_small(self, blk: str, p: str) -> dict:
        g = self.g
        out = {f"{p}.key_proj.weight": bf16(g.f32(f"{blk}.ple_key.weight")),
               f"{p}.value_proj.weight": bf16(g.f32(f"{blk}.ple_value.weight")),
               f"{p}.conv1d.weight": bf16(g.f32(f"{blk}.ple_conv1d.weight").unsqueeze(1)),
               f"{p}.norm_key.weight": bf16(g.f32(f"{blk}.ple_norm_key.weight") - 1),
               f"{p}.norm_query.weight": bf16(g.f32(f"{blk}.ple_norm_query.weight") - 1),
               f"{p}.norm_conv.weight": bf16(g.f32(f"{blk}.ple_norm_conv.weight") - 1)}
        e = f"{p}.ple_embedding"
        for key, name in (("layer_multipliers", "layer_multipliers"), ("head_offsets", "ngram_heads_offsets"),
                          ("head_vocab_sizes", "ngram_heads_vocab_sizes")):
            out[f"{e}.{name}"] = torch.tensor([int(x) for x in g.field(f"qwen4exp.ple.{key}")], dtype=torch.int64)
        out[f"{e}.ngram_embedding.weight_scale"] = self.ple_scale().reshape(1)
        return out

    def ple_scale(self) -> torch.Tensor:
        return self.s[f"{L}.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.weight_scale"].float().reshape(())

    def layer(self, i: int) -> dict:
        """Every tensor of trunk layer i except its routed experts and the PLE table."""
        blk, p = f"blk.{i}", f"{L}.{i}"
        out = {}
        out.update(self.hc(self.g, blk, "attn", f"{p}.attn_hyper_connection"))
        out.update(self.hc(self.g, blk, "ffn", f"{p}.mlp_hyper_connection"))
        if (i + 1) % 4 == 0:
            out.update(self.attention(self.g, blk, f"{p}.self_attn"))
        else:
            out.update(self.deltanet(blk, f"{p}.linear_attn"))
        out.update(self.moe_small(self.g, blk, f"{p}.mlp"))
        if i == PLE_LAYER:
            out.update(self.ple_small(blk, f"{p}.ple"))
        return out

    def head(self) -> dict:
        g = self.g
        p = "model.language_model.hyper_connection_mixer"
        return {"model.language_model.embed_tokens.weight": g.bf16("token_embd.weight"),
                "lm_head.weight": g.bf16("output.weight"),
                f"{p}.input_mix_weight_down.weight": bf16(g.f32("output_hc_down.weight")),
                f"{p}.input_mix_weight_up.weight": bf16(g.f32("output_hc_up.weight")),
                f"{p}.hc_norm.weight": bf16(g.f32("output_hc_norm.weight") - 1)}

    # -- routed experts -------------------------------------------------------------------------------------------------
    def experts(self, i: int, g: Gguf | None = None, prefix: str | None = None, ids=None, batch: int = 32) -> dict:
        """Layer i's routed experts as NVFP4 (weight, weight_scale, weight_scale_2, input_scale per projection)."""
        g = g or self.g
        blk = f"blk.{i}"
        prefix = prefix or f"{L}.{i}.mlp.experts"
        ids = list(range(EXPERTS)) if ids is None else list(ids)
        out = {}
        for b0 in range(0, len(ids), batch):
            chunk = ids[b0:b0 + batch]
            sl = slice(chunk[0], chunk[-1] + 1) if chunk == list(range(chunk[0], chunk[-1] + 1)) else chunk
            gate = g.f32(f"{blk}.ffn_gate_exps.weight", sl)
            up = g.f32(f"{blk}.ffn_up_exps.weight", sl)
            down = g.f32(f"{blk}.ffn_down_exps.weight", sl)
            g13 = torch.maximum(gate.abs().amax((1, 2)), up.abs().amax((1, 2))) / (FP4_MAX * FP8_MAX)
            g2 = down.abs().amax((1, 2)) / (FP4_MAX * FP8_MAX)
            for proj, w, gs in (("gate_proj", gate, g13), ("up_proj", up, g13), ("down_proj", down, g2)):
                packed, scale = nvfp4_quantize(w, gs)
                for j, e in enumerate(chunk):
                    n = f"{prefix}.{e}.{proj}"
                    out[f"{n}.weight"] = packed[j].clone()
                    out[f"{n}.weight_scale"] = scale[j].clone()
                    out[f"{n}.weight_scale_2"] = gs[j].clone().reshape(())
                    out[f"{n}.input_scale"] = self.s[f"{L}.{i}.mlp.experts.{e}.{proj}.input_scale"].float().reshape(())
        return out

    # -- PLE table ------------------------------------------------------------------------------------------------------
    def ple_rows(self) -> int:
        return int(self.g.raw(f"blk.{PLE_LAYER}.per_layer_token_embd.weight").data.shape[0]) \
            if f"blk.{PLE_LAYER}.per_layer_token_embd.weight" in self.g else int(self.g.raw("per_layer_token_embd.weight").data.shape[0])

    def ple_shard(self, s: int, rows: int | None = None) -> tuple[torch.Tensor, float]:
        """Shard s of the table as FP8 with the reference scale, and the largest |x| / scale in it (above 448
        saturates)."""
        t = self.g.raw("per_layer_token_embd.weight")
        total = int(t.data.shape[0])
        per = total // PLE_SHARDS
        a = s * per
        b = a + (per if rows is None else rows)
        x = self.g.f32("per_layer_token_embd.weight", slice(a, b)) / self.ple_scale()
        peak = float(x.abs().max())
        return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous(), peak

    # -- MTP --------------------------------------------------------------------------------------------------------------
    def mtp(self) -> dict:
        g, blk, p = self.m, f"blk.{self.mtp_block}", "mtp.layers.0"
        eh = g.f32(f"{blk}.nextn.eh_proj.weight")  # [H, 2H] = [fc_embedding | fc_hidden]
        out = {"mtp.fc_embedding.weight": bf16(eh[:, :HIDDEN]), "mtp.fc_hidden.weight": bf16(eh[:, HIDDEN:]),
               "mtp.pre_fc_norm_embedding.weight": bf16(g.f32(f"{blk}.nextn.enorm.weight") - 1),
               "mtp.pre_fc_norm_hidden.weight": bf16(g.f32(f"{blk}.nextn.hnorm.weight") - 1),
               "mtp.hyper_connection_mixer.input_mix_weight_down.weight": bf16(g.f32(f"{blk}.nextn.hc_head_down.weight")),
               "mtp.hyper_connection_mixer.input_mix_weight_up.weight": bf16(g.f32(f"{blk}.nextn.hc_head_up.weight")),
               "mtp.hyper_connection_mixer.hc_norm.weight": bf16(g.f32(f"{blk}.nextn.hc_head_norm.weight") - 1)}
        out.update(self.hc(g, blk, "attn", f"{p}.attn_hyper_connection"))
        out.update(self.hc(g, blk, "ffn", f"{p}.mlp_hyper_connection"))
        out.update(self.attention(g, blk, f"{p}.self_attn"))
        out.update(self.moe_small(g, blk, f"{p}.mlp"))
        # the 256 experts in BF16 (1.6 GB), 32 at a time: bounded FP32 scratch
        gate_up, down = [], []
        for a in range(0, EXPERTS, 32):
            e = slice(a, a + 32)
            gate_up.append(bf16(torch.cat([g.f32(f"{blk}.ffn_gate_exps.weight", e), g.f32(f"{blk}.ffn_up_exps.weight", e)], dim=1)))
            down.append(bf16(g.f32(f"{blk}.ffn_down_exps.weight", e)))
        out[f"{p}.mlp.experts.gate_up_proj"] = torch.cat(gate_up)
        out[f"{p}.mlp.experts.down_proj"] = torch.cat(down)
        return out

    # -- vision -----------------------------------------------------------------------------------------------------------
    def visual(self) -> dict:
        g, p = self.v, "model.visual"
        out = {f"{p}.patch_embed.proj.weight": bf16(torch.stack([g.f32("v.patch_embd.weight"),
                                                                  g.f32("v.patch_embd.weight.1")], dim=2)),
               f"{p}.patch_embed.proj.bias": bf16(g.f32("v.patch_embd.bias")),
               f"{p}.pos_embed.weight": bf16(g.f32("v.position_embd.weight")),
               f"{p}.merger.norm.weight": bf16(g.f32("v.post_ln.weight")),
               f"{p}.merger.norm.bias": bf16(g.f32("v.post_ln.bias")),
               f"{p}.merger.linear_fc1.weight": bf16(g.f32("mm.0.weight")),
               f"{p}.merger.linear_fc1.bias": bf16(g.f32("mm.0.bias")),
               f"{p}.merger.linear_fc2.weight": bf16(g.f32("mm.2.weight")),
               f"{p}.merger.linear_fc2.bias": bf16(g.f32("mm.2.bias"))}
        names = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2",
                 "ln1": "norm1", "ln2": "norm2"}
        blocks = 1 + max(int(n.split(".")[2]) for n in g.t if n.startswith("v.blk."))
        for b in range(blocks):
            for src, dst in names.items():
                for kind in ("weight", "bias"):
                    out[f"{p}.blocks.{b}.{dst}.{kind}"] = bf16(g.f32(f"v.blk.{b}.{src}.{kind}"))
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Check against reference slices (no output written)


def compare(name: str, ours: torch.Tensor, ref: torch.Tensor) -> tuple[str, float, float, bool]:
    if ours.shape[0] != ref.shape[0] and ours.dim() == ref.dim():
        ours = ours[:ref.shape[0]]
    if tuple(ours.shape) != tuple(ref.shape):
        return name, float("nan"), float("nan"), False
    if ref.dtype in (torch.uint8, torch.int64):
        same = float((ours == ref).float().mean())
        return name, same, 0.0, same == 1.0
    a, b = ours.float().flatten(), ref.float().flatten()
    exact = bool(torch.equal(ours.to(ref.dtype), ref))
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0)) if a.norm() > 0 and b.norm() > 0 else float(torch.equal(a, b))
    rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
    return name, cos, rel, exact


def check(src: Source, ref_path: Path) -> int:
    from safetensors.torch import load_file
    ref = load_file(str(ref_path))
    have: dict[str, torch.Tensor] = {}
    layers = sorted({int(k.split(".")[3]) for k in ref if k.startswith(L + ".")})
    for i in layers:
        have.update(src.layer(i))
    have.update(src.head())
    if src.m is not None:
        have.update(src.mtp())
    if src.v is not None:
        have.update(src.visual())
    rows = []
    bad = 0
    for name in sorted(ref):
        r = ref[name]
        if ".experts." in name and name.startswith(L):
            parts = name.split(".")
            i, e, proj, kind = int(parts[3]), int(parts[6]), parts[7], parts[8] if len(parts) > 8 else ""
            if kind != "weight":
                continue
            ours = src.experts(i, ids=[e])
            pk, sc = ours[f"{L}.{i}.mlp.experts.{e}.{proj}.weight"], ours[f"{L}.{i}.mlp.experts.{e}.{proj}.weight_scale"]
            gs = ours[f"{L}.{i}.mlp.experts.{e}.{proj}.weight_scale_2"]
            rs = ref[name.replace(".weight", ".weight_scale")]
            rg = src.s[name.replace(".weight", ".weight_scale_2")]
            ours_f = nvfp4_dequantize(pk, sc, gs)
            ref_f = nvfp4_dequantize(r, rs, rg)
            n, cos, rel, _ = compare(name + " (dequantized)", ours_f, ref_f)
            byte_same = float((pk == r).float().mean())
            # the recipe itself: requantizing the reference's dequantized weights must give its bytes back
            rp, rsc = nvfp4_quantize(ref_f, rg.float())
            recipe = float((rp == r).float().mean()), float((rsc.float() == rs.float()).float().mean())
            gsr = float(gs / rg)
            rows.append((n, cos, rel, f"bytes={byte_same:.3f} recipe={recipe[0]:.4f}/{recipe[1]:.4f} g2_ratio={gsr:.4f}"))
            if cos < 0.98 or recipe[0] < 0.999:
                bad += 1
            continue
        if ".ngram_embedding.shard_" in name:
            s = int(name.split(".shard_")[1].split(".")[0])
            ours, peak = src.ple_shard(s, rows=r.shape[0])
            same = float((ours.view(torch.uint8) == r.view(torch.uint8)).float().mean())
            n, cos, rel, _ = compare(name, ours.float(), r.float())
            rows.append((n, cos, rel, f"fp8_bytes_same={same:.4f} peak={peak:.1f}"))
            if cos < 0.999:
                bad += 1
            continue
        if name not in have:
            rows.append((name, float("nan"), float("nan"), "MISSING"))
            bad += 1
            continue
        n, cos, rel, exact = compare(name, have[name], r)
        rows.append((n, cos, rel, "exact" if exact else ""))
        if not (cos > 0.999 or exact):
            bad += 1
    for n, cos, rel, note in rows:
        print(f"{cos:9.6f} {rel:9.2e} {note:40s} {n}")
    extra = sorted(k for k in have if k not in ref and not k.startswith(("mtp.layers.0.mlp.experts",)))
    print(f"checked {len(rows)}, flagged {bad}; produced but not in the reference: {len(extra)}")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------------------------------
# Write the snapshot


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 1e9


def wait_memory(floor: float, abort: float, log) -> None:
    """Hold while the host is short of memory; give up below `abort` (a served model needs it more)."""
    while True:
        m = mem_available_gib()
        if m < abort:
            raise SystemExit(f"MemAvailable {m:.1f} GiB < {abort} GiB: stopping")
        if m >= floor:
            return
        log(f"MemAvailable {m:.1f} GiB < {floor} GiB: waiting")
        time.sleep(10)


def save(tensors: dict, path: Path, index: dict, log) -> None:
    from safetensors.torch import save_file
    tmp = path.with_suffix(".tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp), metadata={"format": "pt"})
    fd = os.open(tmp, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    tmp.rename(path)
    for k in tensors:
        index[k] = path.name
    log(f"wrote {path.name}: {len(tensors)} tensors, {path.stat().st_size / 1e9:.2f} GB")


def convert(src: Source, out: Path, meta: Path, log, floor: float, abort: float, only: set | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    state = out / ".index-partial.json"
    index: dict[str, str] = json.loads(state.read_text()) if state.exists() else {}
    done_files = set(index.values())

    def step(fname, make):
        if fname in done_files and (out / fname).exists():
            log(f"skip {fname} (done)")
            return
        if only and not any(fname.startswith(o) for o in only):
            return
        wait_memory(floor, abort, log)
        t0 = time.time()
        save(make(), out / fname, index, log)
        state.write_text(json.dumps(index))
        log(f"  {fname} in {time.time() - t0:.0f}s; MemAvailable {mem_available_gib():.1f} GiB")

    peaks = []

    def ple_file(j):
        def make():
            d = {}
            for s in range(j * 16, (j + 1) * 16):
                t, peak = src.ple_shard(s)
                peaks.append(peak)
                d[f"{L}.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = t
            return d
        return make

    for j in range(PLE_SHARDS // 16):
        step(f"ple-{j:02d}.safetensors", ple_file(j))
    step("head.safetensors", src.head)
    for g0 in range(0, NUM_LAYERS, 10):
        step(f"layers-{g0:02d}.safetensors", lambda g0=g0: {k: v for i in range(g0, g0 + 10) for k, v in src.layer(i).items()})
    for i in range(NUM_LAYERS):
        step(f"experts-{i:02d}.safetensors", lambda i=i: src.experts(i))
    if src.m is not None:
        step("mtp.safetensors", src.mtp)
    if src.v is not None:
        step("visual.safetensors", src.visual)
    if peaks:
        log(f"PLE: largest |x|/scale {max(peaks):.1f} (FP8 saturates above 448)")

    total = sum((out / f).stat().st_size for f in set(index.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total},
                                                                  "weight_map": dict(sorted(index.items()))}, indent=1))
    for f in ("config.json", "generation_config.json", "hf_quant_config.json", "preprocessor_config.json",
              "processor_config.json", "video_preprocessor_config.json", "tokenizer_config.json", "configuration.json"):
        if (meta / f).exists():
            shutil.copy2(meta / f, out / f)
    if (meta / "tokenizer-compat").is_dir():
        shutil.copytree(meta / "tokenizer-compat", out / "tokenizer-compat", dirs_exist_ok=True)
    log(f"done: {len(index)} tensors, {total / 1e9:.1f} GB in {out}")


def provenance(paths: list[Path]) -> list[dict]:
    """Each source file's size and the SHA-256 of its first and last MiB (a full hash of 60 GB costs minutes)."""
    out = []
    for p in paths:
        if p is None:
            continue
        st = p.stat()
        h = hashlib.sha256()
        with open(p, "rb") as f:
            h.update(f.read(1 << 20))
            f.seek(max(0, st.st_size - (1 << 20)))
            h.update(f.read(1 << 20))
        out.append({"file": p.name, "bytes": st.st_size, "sha256_head_tail": h.hexdigest()})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True, help="the main model (Q8_0 or BF16 recommended)")
    ap.add_argument("--mtp", type=Path, help="the MTP head GGUF (llama.cpp --mtp sidecar)")
    ap.add_argument("--mmproj", type=Path, help="the vision tower GGUF (mmproj)")
    ap.add_argument("--scalars", type=Path, required=True, help="the export's input_scale / PLE scale tensors")
    ap.add_argument("--meta", type=Path, help="config.json, tokenizer-compat/ and the other small files to copy")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path, help="reference slices to compare against; writes nothing")
    ap.add_argument("--only", action="append", help="write only files whose names start with this (repeatable)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mem-floor", type=float, default=14.0, help="GiB of MemAvailable to wait for before each file")
    ap.add_argument("--mem-abort", type=float, default=11.0, help="GiB of MemAvailable below which to stop")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    src = Source(a.gguf, a.mtp, a.mmproj, a.scalars)

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    if a.check:
        return check(src, a.check)
    if not a.out or not a.meta:
        ap.error("--out and --meta are required to convert")
    convert(src, a.out, a.meta, log, a.mem_floor, a.mem_abort, set(a.only) if a.only else None)
    (a.out / "CONVERSION.json").write_text(json.dumps({
        "tool": "tools/qwen4_from_gguf.py", "sources": provenance([a.gguf, a.mtp, a.mmproj, a.scalars]),
        "experts": "NVFP4 (ModelOpt recipe), from the dequantized GGUF; input_scale from --scalars",
        "ple": "FP8 E4M3 with --scalars' table scale", "rest": "BF16 from the dequantized GGUF"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
