#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""L1 numerical parity of Hibana's DMTP block drafter against an independent transcription of the publisher's reference,
with the REAL published checkpoint's weights and random target features (CPU, no target model needed).

  python tools/dmtp_l1_parity.py --weights DIR_WITH_config.json_AND_model.safetensors --out parity.json

What it compares (float32 is the gate; bfloat16 is reported as a diagnostic):
  * the block's final hidden states [B, 8, 2048]: Hibana's `DmtpDraftModel.forward` vs the oracle that
    `tests/unit/test_dmtp_draft.py` uses (flattened rows, complex RoPE, SDPA with a boolean mask, a different shape on purpose);
  * the selector: top-16 candidate ids, lattice scores and the greedy path T2..T7 vs a loop transcription of sglang's
    `_score_edges` and walk (`models/dflash.py`, Apache-2.0).
The target is a stand-in: random embedding rows and a random 8192-row vocabulary head, because the drafter only reads the
embedding table and the head's logits. Contexts of 1, 700 and 2500 tokens exercise the 2048-token window and the full layer.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hibana.model import dmtp_draft as dd  # noqa: E402


def load_oracle():
    spec = importlib.util.spec_from_file_location("dmtp_oracle", ROOT / "tests" / "unit" / "test_dmtp_draft.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Target:
    def __init__(self, hidden, vocab_rows, head_rows, mask, dtype, seed=3):
        g = torch.Generator().manual_seed(seed)
        self.embed = torch.empty(vocab_rows, hidden, dtype=dtype)  # untouched rows are never read (and never paged in)
        for lo, hi in ((0, head_rows), (mask, mask + 8)):
            self.embed[lo:hi] = (torch.randn(hi - lo, hidden, generator=g) * 0.02).to(dtype)
        self.head = (torch.randn(head_rows, hidden, generator=g) * 0.05).to(dtype)
        self.device = torch.device("cpu")

    def head_logits(self, x):
        return x @ self.head.T


def selector_oracle(w, head, rows, t1, k):
    """Loop transcription: score[e][p][c] = unary[e][c] + sum_r A[pred[e][p]][r] * (W h_e)[r] * B[cand[e][c]][r]."""
    b = rows.shape[0]
    out_ids, out_scores, path = [], [], []
    A, B = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
    proj = w["candidate_selector.hidden_projection.weight"]
    for r in range(b):
        cands, scores_all = [], []
        for e in range(rows.shape[1]):
            logits = head(rows[r, e])
            order = torch.sort(logits, descending=True, stable=True)
            ids, unary = order.indices[:k], order.values[:k]
            gate = proj @ rows[r, e]
            preds = [int(t1[r])] * k if e == 0 else [int(i) for i in cands[-1]]
            sc = torch.empty(k, k)
            for p in range(k):
                for c in range(k):
                    sc[p, c] = unary[c] + (A[preds[p]] * gate * B[ids[c]]).sum()
            cands.append(ids)
            scores_all.append(sc)
        walk, idx = [], int(scores_all[0][0].argmax())
        walk.append(int(cands[0][idx]))
        for e in range(1, rows.shape[1]):
            idx = int(scores_all[e][idx].argmax())
            walk.append(int(cands[e][idx]))
        out_ids.append(torch.stack(cands))
        out_scores.append(torch.stack(scores_all))
        path.append(walk)
    return torch.stack(out_ids), torch.stack(out_scores), torch.tensor(path)


def run(weights_dir, dtype, lengths, mod, seed):
    from safetensors import safe_open
    cfg = json.loads((weights_dir / "config.json").read_text())
    d = cfg["dflash_config"]
    with safe_open(str(weights_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        weights = {k: f.get_tensor(k).clone() for k in f.keys()}
    ref = torch.float32  # the oracle's precision (the model and the oracle both normalise and attend in float32)
    oracle_weights = {k: v.to(ref) for k, v in weights.items()}
    weights = oracle_weights if dtype == ref else {k: v.to(dtype) for k, v in weights.items()}
    hidden = cfg["hidden_size"]
    mod.H, mod.HEADS, mod.KV, mod.D = hidden, cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    mod.ROT, mod.LAYERS, mod.HC, mod.GROUP = int(cfg["head_dim"] * cfg["partial_rotary_factor"]), cfg["num_hidden_layers"], d["hc_count"], d["conv_group_size"]
    mask, head_rows = d["mask_token_id"], 8192
    target = Target(hidden, mask + 8, head_rows, mask, dtype)
    model = dd.DmtpDraftModel(cfg, weights, target, max_context=max(lengths) + 64)
    # the oracle reads model.weights/model.features/model.target: give it a float32 twin of the same model
    twin = dd.DmtpDraftModel(cfg, oracle_weights, Target(hidden, mask + 8, head_rows, mask, ref), max_context=max(lengths) + 64)
    twin.target.embed, twin.target.head = target.embed.to(ref), target.head.to(ref)

    g = torch.Generator().manual_seed(seed)
    anchors = torch.randint(0, head_rows, (len(lengths),), generator=g)
    t1 = torch.randint(0, head_rows, (len(lengths),), generator=g)
    h_mtp = torch.randn(len(lengths), hidden, generator=g).to(ref)
    positions = torch.stack([torch.arange(8) + n for n in lengths])
    context, features, context32 = [], [], []
    for n in lengths:
        taps = {i: torch.randn(n, hidden, generator=g).to(ref) for i in model.features}
        norm = torch.randn(n, hidden, generator=g).to(ref)
        features.append((taps, norm))
        pos = torch.arange(n)
        for m, store, cast in ((model, context, lambda t: t.to(dtype)), (twin, context32, lambda t: t)):
            hid = m.project_features({i: cast(t) for i, t in taps.items()}, cast(norm))
            store.append([(k_, v_, pos) for k_, v_ in m.context_kv(hid, pos)])
    ids = model.block_ids(anchors, t1)
    t0 = time.time()
    got = model.forward(ids, positions, h_mtp.to(dtype), context)
    t_model = time.time() - t0
    t0 = time.time()
    want = mod.oracle_forward(twin, ids, positions, h_mtp, features, lengths)
    t_oracle = time.time() - t0
    got32 = got.to(ref)
    rel = (got32 - want).norm(dim=-1) / want.norm(dim=-1)
    result = {
        "dtype": str(dtype), "lengths": lengths, "hidden_rel_l2_per_row_max": float(rel.max()),
        "hidden_rel_l2_per_row_mean": float(rel.mean()),
        "hidden_max_abs": float((got32 - want).abs().max()), "hidden_ref_rms": float(want.pow(2).mean().sqrt()),
        "seconds": {"hibana": round(t_model, 1), "oracle": round(t_oracle, 1)},
    }
    # how much the REFERENCE output moves when its inputs are only rounded to bfloat16 (random inputs make the block
    # chaotic: this, not an implementation difference, is what limits any bfloat16 comparison)
    def moved_by(perturb):
        ctx_r = []
        for n, (taps, norm) in zip(lengths, features):
            hid = twin.project_features({i: perturb(t) for i, t in taps.items()}, perturb(norm))
            pos = torch.arange(n)
            ctx_r.append([(k_, v_, pos) for k_, v_ in twin.context_kv(hid, pos)])
        out = twin.forward(ids, positions, perturb(h_mtp), ctx_r)
        return float(((out - want).norm(dim=-1) / want.norm(dim=-1)).max())
    noise = torch.Generator().manual_seed(seed + 1)
    result["reference_output_change_under_bf16_input_rounding"] = moved_by(lambda t: t.to(torch.bfloat16).to(ref))
    # inputs jittered by one float32 ulp-scale relative step (6e-8): the size of the rounding differences between two
    # float32 implementations of the same math; the output change it causes is the floor a parity gap cannot go below
    result["reference_output_change_under_6e-8_input_jitter"] = moved_by(lambda t: t * (1 + 6e-8 * torch.randn(t.shape, generator=noise)))
    # selector on rows 1..6 of each side's own hidden states (so a bf16 run also shows the downstream effect)
    k = d["selector_top_k"]
    rows_g, rows_w = got32[:, 1:7], want[:, 1:7]
    cand_g, scores_g = twin.selector(rows_g, t1)
    cand_o, scores_o, path_o = selector_oracle(oracle_weights, lambda x: x @ twin.target.head.T, rows_g, t1, k)
    path_g = dd.greedy_walk(cand_g, scores_g)
    result["selector_same_input"] = {
        "top16_sets_identical": bool((cand_g.sort(-1).values == cand_o.sort(-1).values).all()),
        "scores_max_abs": float((scores_g - scores_o).abs().max()),
        "greedy_path_identical": bool((path_g == path_o).all()), "tokens": path_o.tolist(),
    }
    cand_w, scores_w = twin.selector(rows_w, t1)
    path_w = dd.greedy_walk(cand_w, scores_w)
    result["t2_t7_top1_agreement_vs_reference_hidden"] = float((path_g == path_w).float().mean())
    result["top16_overlap_vs_reference_hidden"] = float(sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(cand_g.reshape(-1, k), cand_w.reshape(-1, k))) / (cand_g.numel()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[1, 700, 2500])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dtypes", nargs="+", default=["float32", "bfloat16"], choices=["float32", "bfloat16"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    mod = load_oracle()
    runs = [run(Path(a.weights), getattr(torch, name), a.lengths, mod, a.seed) for name in a.dtypes]
    Path(a.out).write_text(json.dumps({"torch": torch.__version__, "runs": runs}, indent=1))
    for r in runs:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
