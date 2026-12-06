# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's image input: the Qwen3.8 vision tower (`model/qwen_vision.py`) in its reference's BF16 arithmetic,
bitwise against transformers' `Qwen4ExpVisionModel` on the pinned checkpoint.

The checkpoint's tower has the Qwen3.8 tower's shape, preprocessing, grid and encoder protocol, but `QwenVision` follows
the FP32 reference and fuses its norms and GELU, which round differently from the BF16 reference. This tower keeps the
reference's rounding: the Conv3d patch embedding, the position table's four taps summed in FP32 with a tensor divisor,
rotary angles in FP32 from BF16-rounded frequencies, unfused norms and GELU, and the merger's erf GELU.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hibana.model import qwen_vision
from hibana.model.qwen_vision import HEAD_DIM, HEADS, LN_EPS, MERGE, PATCH, POS_SIDE, TEMPORAL, WIDTH

VISION_BYTES = qwen_vision.VISION_BYTES  # the load's headroom: the same weights as the Qwen3.8 tower


class Qwen4Vision(qwen_vision.QwenVision):
    """`QwenVision`'s weights, interface (engine/contracts.VisionEncoder) and workspace (34 KB a patch measured at the
    cap, under its 38 KB) with the reference's BF16 arithmetic."""

    def __init__(self, w, device: torch.device, max_pixels: int = qwen_vision.MAX_PIXELS):
        super().__init__(w, device, max_pixels)
        self.identity = self.identity.rstrip(b"\n") + b", reference bf16 tower (qwen4)\n"
        self.pos = self.pos.float()
        # the reference casts its rotary frequencies to BF16 with the model and computes the angles in FP32
        self.inv_freq = self.inv_freq.to(torch.bfloat16).float()

    def _positions(self, rows: torch.Tensor, cols: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """The position table at each patch's (row, col): bilinear, corners aligned, four taps summed in FP32. The
        divisor is a tensor, as the reference's: a Python number divides by multiplying with its FP32 reciprocal."""
        def taps(idx: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
            src = idx.float() * (POS_SIDE - 1)
            src = src / torch.full_like(src, max(size - 1, 1))
            floor = src.floor().long()
            return (torch.stack([floor, (floor + 1).clamp(max=POS_SIDE - 1)], dim=1),
                    torch.stack([1 - (src - floor), (src - floor).clamp(max=1.0)], dim=1))

        ht, hw = taps(rows, gh)
        wt, ww = taps(cols, gw)
        idx = (ht[:, :, None] * POS_SIDE + wt[:, None, :]).reshape(-1, 4)
        weights = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        out = self.pos[idx[:, 0]] * weights[:, :1]  # tap by tap: a [n, 4, 1152] FP32 product took 1.2 GiB at the cap
        for k in range(1, 4):
            out += self.pos[idx[:, k]] * weights[:, k:k + 1]
        return out.to(torch.bfloat16)

    def _cos_sin(self, rows: torch.Tensor, cols: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Axial rotary tables [n, head_dim] in FP32: 18 row frequencies then 18 column frequencies, the whole head."""
        freqs = (torch.stack([rows, cols], dim=-1)[..., None].float() * self.inv_freq).flatten(1)  # [n, 36]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    @torch.inference_mode()
    def encode(self, pixels) -> torch.Tensor:
        """`preprocess`'s (patches, rows, cols) -> [rows * cols / 4, hidden] BF16 embeddings in block order."""
        from hibana.kernels.vision import rope_qk
        patches, gh, gw = pixels
        frame = patches.to(self.device, torch.bfloat16).view(-1, 3, PATCH, PATCH)
        x = torch.stack((frame, frame), dim=2)  # the frame in both temporal slices, as its processor fills them
        rows, cols = self._block_coords(gh, gw)
        h = F.conv3d(x, self.patch_w.view(WIDTH, 3, TEMPORAL, PATCH, PATCH), self.patch_b).reshape(-1, WIDTH)
        h = h + self._positions(rows, cols, gh, gw)
        cos, sin = self._cos_sin(rows, cols)
        n = h.shape[0]
        for n1w, n1b, qkv_w, qkv_b, proj_w, proj_b, n2w, n2b, fc1_w, fc1_b, fc2_w, fc2_b in self.blocks:
            qkv = F.linear(F.layer_norm(h, (WIDTH,), n1w, n1b, LN_EPS), qkv_w, qkv_b).view(n, 3, HEADS, HEAD_DIM)
            q, k = rope_qk(qkv, cos, sin)  # bitwise the reference's FP32 rotary, without its FP32 temporaries
            a = F.scaled_dot_product_attention(q[None].transpose(1, 2), k[None].transpose(1, 2),
                                               qkv[:, 2][None].transpose(1, 2))
            h = h + F.linear(a[0].transpose(0, 1).reshape(n, WIDTH), proj_w, proj_b)
            del qkv, q, k, a  # freed before the MLP's [n, 4304] temporaries
            m = F.linear(F.layer_norm(h, (WIDTH,), n2w, n2b, LN_EPS), fc1_w, fc1_b)
            h = h + F.linear(torch.ops.aten.gelu_(m, approximate="tanh"), fc2_w, fc2_b)  # in place: the same GELU
        nw, nb, f1w, f1b, f2w, f2b = self.merger
        x = F.layer_norm(h, (WIDTH,), nw, nb, LN_EPS).view(-1, WIDTH * MERGE * MERGE)
        return F.linear(F.gelu(F.linear(x, f1w, f1b)), f2w, f2b)  # erf GELU, as the reference's merger


def load(w, device: torch.device, cfg: dict, max_pixels: int, log=print) -> Qwen4Vision:
    """`qwen_vision.load` with this tower: the checkpoint's vision config checked against the shared constants."""
    return qwen_vision.load(w, device, cfg, max_pixels, log, tower=Qwen4Vision)
