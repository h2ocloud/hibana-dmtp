# SPDX-License-Identifier: Apache-2.0
"""DMTP block drafter (hibana/model/dmtp_draft.py): structure, and parity with an independent transcription of the
publisher's reference (sglang-dmtp `models/dflash.py`, `layers/hyperconnection.py`, `speculative/dmtp_qsa_contract.py`).

The oracle below is written in a different shape on purpose (flattened rows with a position mask for the convolution,
complex rotation for RoPE, SDPA with a boolean mask for attention) so a slip in the model's indexing shows up."""
import copy
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hibana.model import dmtp_draft as dd

H, HEADS, KV, D, ROT, LAYERS, HC, LOWRANK, FFN, GROUP, VOCAB, TOPK = 32, 4, 2, 16, 4, 3, 4, 8, 24, 4, 64, 5
MASK = 40


def tiny_config(window=6):
    return {
        "architectures": ["DFlash2DraftModel"], "hidden_size": H, "intermediate_size": FFN, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": D, "rms_norm_eps": 1e-6, "rope_theta": 1e7,
        "partial_rotary_factor": ROT / D, "layer_types": ["sliding_attention"] * (LAYERS - 1) + ["full_attention"],
        "sliding_window": window + 1, "num_target_layers": 12,
        "dflash_config": {
            "block_size": 8, "mask_token_id": MASK, "mask_mode": "consecutive", "is_causal": False, "swa_window_size": window,
            "full_attention_layer_ids": [LAYERS - 1], "target_layer_ids": [0, 3, 6, 9, 11], "kv_inject_method": "fc",
            "zero_centered_gamma": {"block_norms": True, "hidden_norm": True, "pre_fc_norm": True, "hc_norm": True},
            "use_attn_output_gate": True, "use_hc": True, "hc_count": HC, "hc_lowrank": LOWRANK, "hc_method": "gated_residual_simple",
            "hc_per_branch_norm": True, "use_final_hc_mixer": True, "has_final_layernorm": False, "clip_mlp_output": 1000.0,
            "conv_kernel_size": 2, "conv_group_size": GROUP, "selector_top_k": TOPK, "selector_rank": 8, "mtp_t1_residual": True,
            "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm", "mtp_t1_residual_rank": 6, "mtp_t1_residual_eps": 1e-6,
            "mtp_t1_residual_norm_zero_centered_gamma": False, "has_draft_embedding": False, "scored_query_slots": [1, 2, 3, 4, 5, 6],
            "mtp_t1_input_slot": 1, "mtp_prefix": True,
        },
    }


def tiny_weights(cfg, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s=0.2: (torch.randn(*shape, generator=g) * s).to(dtype)  # noqa: E731
    w = {"fc.weight": r(H, 5 * H), "hidden_norm.weight": r(H), "candidate_selector.hidden_projection.weight": r(8, H),
         "candidate_selector.predecessor_codebook": r(VOCAB, 8), "candidate_selector.successor_codebook": r(VOCAB, 8),
         "mtp_prefix_conditioner.norm.weight": 1 + r(H), "mtp_prefix_conditioner.down_proj.weight": r(6, H),
         "mtp_prefix_conditioner.proj.weight": r(H, 6)}
    for site in ["hc_mixer"] + [f"layers.{i}.{s}" for i in range(LAYERS) for s in ("attn_hc", "mlp_hc")]:
        w[f"{site}.hc_norm.weight"] = r(HC * H)
        w[f"{site}.input_mix_weight_down.weight"] = r(LOWRANK, HC * H)
        w[f"{site}.input_mix_weight_up.weight"] = r(HC * H, LOWRANK)
        if site != "hc_mixer":
            w[f"{site}.block_inject_weight.weight"] = r(HC, HC * H)
    for i in range(LAYERS):
        p = f"layers.{i}."
        for conv in ("attention_conv", "mlp_conv"):
            w[p + conv + ".base_kernel"] = r(2, 2, H, s=0.3)
            w[p + conv + ".kernel_projection.weight"] = r(2 * 2 * (H // GROUP), H, s=0.3)
        w[p + "self_attn.q_proj.weight"], w[p + "self_attn.output_gate_proj.weight"] = r(HEADS * D, H), r(HEADS * D, H)
        w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"] = r(KV * D, H), r(KV * D, H)
        w[p + "self_attn.o_proj.weight"] = r(H, HEADS * D)
        w[p + "self_attn.q_norm.weight"], w[p + "self_attn.k_norm.weight"] = r(D), r(D)
        w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"], w[p + "mlp.down_proj.weight"] = r(FFN, H), r(FFN, H), r(H, FFN)
    return w


class Target:
    """The slice of the target a drafter reads: its embedding table and its vocabulary head."""

    def __init__(self, seed=1, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.embed = (torch.randn(VOCAB, H, generator=g) * 0.5).to(dtype)
        self.head = (torch.randn(VOCAB, H, generator=g) * 0.5).to(dtype)
        self.device = torch.device("cpu")

    def head_logits(self, x):
        return x @ self.head.T


def tiny_model(seed=0, window=6, capacity=128):
    cfg = tiny_config(window)
    return dd.DmtpDraftModel(cfg, tiny_weights(cfg, seed), Target(), max_context=capacity)


def make_context(model, lengths, seed=5):
    """Per request: random committed target features -> context K/V per layer, at positions 0..n-1."""
    g = torch.Generator().manual_seed(seed)
    context, features = [], []
    for n in lengths:
        taps = {i: torch.randn(n, H, generator=g) for i in model.features}
        norm = torch.randn(n, H, generator=g)
        hidden = model.project_features(taps, norm)
        pos = torch.arange(n)
        context.append([(k, v, pos) for k, v in model.context_kv(hidden, pos)])
        features.append((taps, norm))
    return context, features


# ---- the oracle ------------------------------------------------------------------------------------------------------
def o_gemma(x, w, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def o_rope(x, pos, rot, theta):
    """x [N, heads, d]: rotate the first `rot` channels as complex pairs (i, i + rot/2), neox order."""
    inv = theta ** (-torch.arange(0, rot, 2).float() / rot)
    ang = pos.float()[:, None] * inv[None]
    z = torch.complex(x[..., :rot // 2].float(), x[..., rot // 2:rot].float()) * torch.polar(torch.ones_like(ang), ang)[:, None]
    return torch.cat([z.real, z.imag, x[..., rot:].float()], dim=-1)


def o_conv(x, delta, base, block_size, groups, group_size, taps):
    """sglang `_grouped_conv`: x [N, H] flattened rows, delta [N, taps, groups], base [taps, H]."""
    blocks = x.unflatten(-1, (groups, group_size))
    coefficients = base.view(1, taps, groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(x.shape[0]) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, torch.zeros_like(shifted))
        out = out + coefficients[:, tap] * shifted
    return out.flatten(-2)


def oracle_forward(model, ids, positions, h_mtp, features, lengths):
    cfg, w = model.cfg, model.weights
    dc = cfg["dflash_config"]
    b = ids.shape[0]
    emb = F.embedding(ids, model.target.embed)
    delta = F.linear(F.linear(F.rms_norm(h_mtp, (H,), w["mtp_prefix_conditioner.norm.weight"], 1e-6), w["mtp_prefix_conditioner.down_proj.weight"]),
                     w["mtp_prefix_conditioner.proj.weight"])
    emb[:, 1] = emb[:, 1] + delta
    hyper = emb.reshape(b * 8, H).repeat(1, HC)

    def mix(x, name):
        normed = o_gemma(x.unflatten(-1, (HC, H)), w[f"{name}.hc_norm.weight"].view(HC, H)).flatten(-2)
        gate = torch.sigmoid(F.linear(F.silu(F.linear(normed, w[f"{name}.input_mix_weight_down.weight"]) / HC), w[f"{name}.input_mix_weight_up.weight"]))
        return (gate.unflatten(-1, (HC, H)) * normed.unflatten(-1, (HC, H))).mean(-2), normed

    def combine(block, residual, normed, name):
        inj = 2 * torch.sigmoid(F.linear(normed, w[f"{name}.block_inject_weight.weight"]) / HC)
        return (residual.unflatten(-1, (HC, H)) + block.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    def conv_in(x, name):
        proj = F.linear(x, w[name + ".kernel_projection.weight"]).reshape(x.shape[0], 2, 2, H // GROUP)
        return o_conv(x, proj[:, 0], w[name + ".base_kernel"][0], 8, H // GROUP, GROUP, 2), proj[:, 1]

    for i in range(LAYERS):
        p = f"layers.{i}."
        x, normed = mix(hyper, p + "attn_hc")
        x, coef = conv_in(x, p + "attention_conv")
        a = p + "self_attn."
        q = o_gemma(F.linear(x, w[a + "q_proj.weight"]).view(-1, HEADS, D), w[a + "q_norm.weight"])
        k = o_gemma(F.linear(x, w[a + "k_proj.weight"]).view(-1, KV, D), w[a + "k_norm.weight"])
        v = F.linear(x, w[a + "v_proj.weight"]).view(-1, KV, D)
        pos = positions.reshape(-1)
        q, k = o_rope(q, pos, ROT, 1e7), o_rope(k, pos, ROT, 1e7)
        outs = []
        for r in range(b):
            n = lengths[r]
            taps, norm = features[r]
            ctx = F.linear(torch.cat([taps[t] for t in model.features] + [norm], -1), w["fc.weight"])
            ctx = o_gemma(ctx, w["hidden_norm.weight"])
            ck = o_rope(o_gemma(F.linear(ctx, w[a + "k_proj.weight"]).view(n, KV, D), w[a + "k_norm.weight"]), torch.arange(n), ROT, 1e7)
            cv = F.linear(ctx, w[a + "v_proj.weight"]).view(n, KV, D)
            rows = slice(r * 8, r * 8 + 8)
            keys, vals = torch.cat([ck, k[rows]]), torch.cat([cv, v[rows]])
            mask = torch.ones(8, n + 8, dtype=torch.bool)
            if i != LAYERS - 1:  # sliding layers: the query's own window (inclusive of `window` tokens back)
                mask[:, :n] = (positions[r][:, None] - torch.arange(n)[None]) <= dc["swa_window_size"]
            o = F.scaled_dot_product_attention(q[rows].transpose(0, 1)[None], keys.transpose(0, 1)[None], vals.transpose(0, 1)[None],
                                               attn_mask=mask[None, None], enable_gqa=True)[0].transpose(0, 1)
            outs.append(o)
        attn = torch.cat(outs).reshape(b * 8, HEADS * D) * torch.sigmoid(F.linear(x, w[a + "output_gate_proj.weight"]))
        o = F.linear(attn, w[a + "o_proj.weight"])
        o = o_conv(o, coef, w[p + "attention_conv.base_kernel"][1], 8, H // GROUP, GROUP, 2)
        hyper = combine(o, hyper, normed, p + "attn_hc")
        x, normed = mix(hyper, p + "mlp_hc")
        x, coef = conv_in(x, p + "mlp_conv")
        m = F.linear(F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
        m = o_conv(m, coef, w[p + "mlp_conv.base_kernel"][1], 8, H // GROUP, GROUP, 2).clamp(-1000, 1000)
        hyper = combine(m, hyper, normed, p + "mlp_hc")
    return mix(hyper, "hc_mixer")[0].view(b, 8, H)


def run(model, lengths, anchors, t1, seed=7):
    context, features = make_context(model, lengths)
    ids = model.block_ids(torch.tensor(anchors), torch.tensor(t1))
    positions = torch.stack([torch.arange(8) + n for n in lengths])
    h_mtp = torch.randn(len(lengths), H, generator=torch.Generator().manual_seed(seed))
    return context, features, ids, positions, h_mtp


# ---- tests -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lengths", [[3], [9, 20], [1, 14, 33]])
def test_forward_matches_the_reference_transcription(lengths):
    model = tiny_model(window=6)  # lengths past the window exercise the sliding layers' masks
    context, features, ids, positions, h_mtp = run(model, lengths, [5] * len(lengths), [7] * len(lengths))
    got = model.forward(ids, positions, h_mtp, context)
    want = oracle_forward(model, ids, positions, h_mtp, features, lengths)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_block_ids_are_anchor_t1_then_six_consecutive_masks():
    model = tiny_model()
    ids = model.block_ids(torch.tensor([3, 4]), torch.tensor([9, 8]))
    assert ids.tolist() == [[3, 9, *range(MASK + 1, MASK + 7)], [4, 8, *range(MASK + 1, MASK + 7)]]


def test_residual_is_added_to_t1_only_and_is_linear_without_activation():
    model = tiny_model()
    w = model.weights
    h = torch.randn(2, H)
    expected = (F.rms_norm(h, (H,), w["mtp_prefix_conditioner.norm.weight"], 1e-6) @ w["mtp_prefix_conditioner.down_proj.weight"].T) @ w["mtp_prefix_conditioner.proj.weight"].T
    torch.testing.assert_close(model.residual(h), expected)
    torch.testing.assert_close(model.residual(2 * h), model.residual(h), rtol=1e-4, atol=1e-5)  # RMSNorm is scale-free
    # a zero projection: the block is a pure function of the ids
    zeroed = copy.deepcopy(model)
    zeroed.weights["mtp_prefix_conditioner.proj.weight"] = torch.zeros_like(w["mtp_prefix_conditioner.proj.weight"])
    context, _, ids, positions, h_mtp = run(zeroed, [6], [5], [7])
    torch.testing.assert_close(zeroed.forward(ids, positions, h_mtp, context), zeroed.forward(ids, positions, h_mtp * 3 + 1, context))
    assert not torch.allclose(model.forward(ids, positions, h_mtp, context), model.forward(ids, positions, h_mtp * 3 + 1, context))


def test_residual_norm_gamma_is_standard_not_zero_centered():
    model = tiny_model()
    h = torch.randn(1, H)
    unit = copy.deepcopy(model)
    unit.weights["mtp_prefix_conditioner.norm.weight"] = torch.ones(H)
    scaled = copy.deepcopy(model)
    scaled.weights["mtp_prefix_conditioner.norm.weight"] = torch.full((H,), 2.0)
    torch.testing.assert_close(scaled.residual(h), 2 * unit.residual(h))  # gamma multiplies: a (1 + w) norm would not scale this way


def test_sliding_layers_ignore_context_beyond_the_window_and_the_full_layer_does_not():
    model = tiny_model(window=6)
    lengths = [30]
    context, _, ids, positions, h_mtp = run(model, lengths, [5], [7])
    base = model.forward(ids, positions, h_mtp, context)
    # change only context rows far outside every query's window (positions < L + 0 - 6 = 24): the full layer reads them
    far = copy.deepcopy(context)
    kc, vc, pc = far[0][LAYERS - 1]
    far[0][LAYERS - 1] = (kc.clone().index_put_((torch.arange(5),), torch.randn(5, KV, D)), vc, pc)
    assert not torch.allclose(model.forward(ids, positions, h_mtp, far), base)
    sliding = copy.deepcopy(context)
    for layer in range(LAYERS - 1):
        kc, vc, pc = sliding[0][layer]
        sliding[0][layer] = (kc.clone().index_put_((torch.arange(5),), torch.randn(5, KV, D)), vc, pc)
    torch.testing.assert_close(model.forward(ids, positions, h_mtp, sliding), base)


def test_window_is_query_relative():
    """Row i of the block sees ctx positions p with (L + i) - p <= window: the deepest row loses the oldest key first."""
    q = torch.randn(8, HEADS, D)
    kb, vb = torch.randn(8, KV, D), torch.randn(8, KV, D)
    kc, vc = torch.randn(20, KV, D), torch.randn(20, KV, D)
    pc, qp = torch.arange(20), torch.arange(20, 28)
    full = dd.attend(q, kc, vc, pc, kb, vb, qp, window=None)
    narrow = dd.attend(q, kc, vc, pc, kb, vb, qp, window=10)
    assert not torch.allclose(full, narrow)
    only = dd.attend(q[7:], kc[27 - 10 - 0:], vc[27 - 10:], pc[27 - 10:], kb, vb, qp[7:], window=None)  # row 7 keeps p >= 17
    torch.testing.assert_close(narrow[7:], only)


def test_selector_first_predecessor_is_t1_and_rows_are_one_through_six():
    model = tiny_model()
    rows = torch.randn(2, 6, H)
    t1 = torch.tensor([3, 11])
    candidates, scores = model.selector(rows, t1)
    assert candidates.shape == (2, 6, TOPK) and scores.shape == (2, 6, TOPK, TOPK)
    w = model.weights
    gate = rows @ w["candidate_selector.hidden_projection.weight"].T
    values = model.target.head_logits(rows).topk(TOPK, -1).values
    for b in range(2):  # slot 0's predecessors are T1; slot j's are slot j-1's candidates
        for j in range(6):
            pred = t1[b].expand(TOPK) if j == 0 else candidates[b, j - 1]
            a = w["candidate_selector.predecessor_codebook"][pred]
            keys = w["candidate_selector.successor_codebook"][candidates[b, j]]
            torch.testing.assert_close(scores[b, j], (a * gate[b, j]) @ keys.T + values[b, j][None], rtol=1e-5, atol=1e-5)


def test_unsupported_variants_are_rejected():
    for key, value in [("mtp_t1_residual", False), ("hc_method", "other"), ("mask_mode", "single"), ("block_size", 16)]:
        cfg = tiny_config()
        cfg["dflash_config"][key] = value
        with pytest.raises(ValueError, match=key):
            dd.DmtpConfig(cfg)
    cfg = tiny_config()
    cfg["dflash_config"]["target_layer_ids"] = [0, 3, 6, 9, 10]
    with pytest.raises(ValueError, match="last tap"):
        dd.DmtpConfig(cfg)
    assert dd.is_dmtp_config(tiny_config()) and not dd.is_dmtp_config({"dflash_config": {"mask_token_id": 1}})


def test_forward_is_deterministic_and_independent_of_the_other_requests_in_the_batch():
    model = tiny_model()
    context, _, ids, positions, h_mtp = run(model, [9, 20], [5, 6], [7, 8])
    both = model.forward(ids, positions, h_mtp, context)
    first = model.forward(ids[:1], positions[:1], h_mtp[:1], context[:1])
    torch.testing.assert_close(both[:1], first, rtol=1e-5, atol=1e-5)


WEIGHTS = Path(os.environ.get("DMTP_WEIGHTS", Path(__file__).resolve().parents[3] / "weights" / "piggy12-dfa64aae"))


@pytest.mark.skipif(not (WEIGHTS / "model.safetensors").exists(), reason="the published checkpoint is not downloaded")
def test_the_published_checkpoint_loads_and_runs_against_the_reference_shapes():
    class Big(Target):
        def __init__(self):
            g = torch.Generator().manual_seed(3)
            self.embed = (torch.randn(2048 // 8, 2048, generator=g) * 0.02).bfloat16()
            self.head = (torch.randn(4096, 2048, generator=g) * 0.02).bfloat16()
            self.device = torch.device("cpu")
    import json
    cfg = json.loads((WEIGHTS / "config.json").read_text())
    assert dd.is_dmtp_config(cfg)
    model = dd.DmtpDraftModel.load(WEIGHTS, Big(), max_context=512)
    assert model.features == (0, 10, 20, 30) and model.feature_width == 2048 and model.layers == 5 and model.window == 2048
    assert (model.dc.mask_token, model.dc.rotary_dim, model.dc.theta) == (248280, 64, 1e7)
    g = torch.Generator().manual_seed(1)
    n = 24
    taps = {i: torch.randn(n, 2048, generator=g).bfloat16() for i in model.features}
    hidden = model.project_features(taps, torch.randn(n, 2048, generator=g).bfloat16())
    pos = torch.arange(n)
    context = [[(k, v, pos) for k, v in model.context_kv(hidden, pos)]]
    ids = torch.tensor([[5, 9] + [248281 + i for i in range(6)]]).clamp_max(255)  # the tiny test embedding table
    out = model.forward(ids, (pos[-1] + 1 + torch.arange(8))[None], torch.randn(1, 2048, generator=g).bfloat16(), context)
    assert out.shape == (1, 8, 2048) and out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
