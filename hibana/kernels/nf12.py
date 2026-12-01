# SPDX-License-Identifier: Apache-2.0
"""NyoomFloat12 (NF12): a BF16 matrix stored losslessly in 12 bits a value, for decode's bandwidth-bound reads.

The format of Liberman et al., "NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression",
written from the paper. Trained weights use few exponents: times one power of two 2^s a matrix, almost every
value has an exponent field in 112..127, whose upper four bits are 0111. Those bits are not stored. Of a value's 16
bits (sign, E7..E0, M6..M0) the low byte (E0, M6..M0) is kept as it is; the sign and E3..E1 of two neighbouring values
share one meta byte: the odd value's at their BF16 places (bit 7, bits 2..0), the even value's in the places the
dropped prefix leaves (bit 6, bits 5..3). Eight values, a group, take 12 bytes instead of 16: 4 meta bytes and 8 low
bytes. A group with a value outside the window is an escape: its meta bytes are zero, its first four low bytes index
the matrix's side buffer, and the buffer holds its eight values (times 2^s) as they were. A group whose meta bytes
come out zero by themselves (eight positive values in the window's lowest two exponents) is stored the same way, and
so are the all-zero groups of padding rows, which share one entry.

Layout, for `kernels.inkling.gemv`: a row is K / 256 chunks of 384 bytes, a chunk the 32 groups a warp reads: their
meta words (128 bytes, lane l's at 4l), then their low bytes (256 bytes, lane l's at 128 + 8l). The kernel rebuilds
the BF16 values in registers and multiplies its sums by 2^-s, so its output is the BF16 matrix's bit for bit: the
scale only moves exponents, and no sum here comes near FP32's range.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import accumulate

import torch

CHUNK = 256  # values a chunk
WINDOW = 112  # the stored exponent fields are 112..127
SLICE = 1 << 24  # values a pass holds at a time


@dataclass
class Nf12:
    packed: torch.Tensor  # uint8 [N, 3K / 2]
    escapes: torch.Tensor  # int16 [E >= 1, 8]: the escaped groups' values times 2^s, as BF16 bits
    scales: torch.Tensor  # FP32 [segments]: 2^-s of each stacked matrix
    shifts: tuple[int, ...]  # s of each stacked matrix
    parts: tuple[int, ...]  # rows of each stacked matrix
    in_features: int

    @property
    def out_features(self) -> int:
        return self.packed.shape[0]

    @property
    def bytes(self) -> int:
        return self.packed.numel() + self.escapes.numel() * 2

    @property
    def bounds(self) -> tuple[int, int]:
        """The kernels' `first` and `second`: the rows where the second and third stacked matrices start (N for none)."""
        return (*accumulate(self.parts[:-1]), self.out_features, self.out_features)[:2]


def _bits(weight: torch.Tensor) -> torch.Tensor:
    return weight.view(torch.int16).to(torch.int32) & 0xFFFF


def _slices(rows: int, k: int):
    step = max(1, SLICE // k)
    return ((i, min(rows, i + step)) for i in range(0, rows, step))


def _shift(weight: torch.Tensor) -> int:
    """The s that leaves the fewest escaped groups: exponent fields 112 - s .. 127 - s are the window."""
    k = weight.shape[1]
    groups = torch.zeros(65536, dtype=torch.int64, device=weight.device)  # by (least, greatest) exponent field
    positive = torch.zeros_like(groups)  # the same, groups of eight positive values
    values = torch.zeros(256, dtype=torch.int64, device=weight.device)
    for a, b in _slices(weight.shape[0], k):
        bits = _bits(weight[a:b]).view(-1, 8)
        e = (bits >> 7) & 0xFF
        if bool(((e == 0) & ((bits & 0x7F) != 0)).any()):
            raise ValueError("NF12 moves exponents: a subnormal value has none to move")
        key = (e.amin(1) * 256 + e.amax(1)).to(torch.int64)
        groups += torch.bincount(key, minlength=65536)
        positive += torch.bincount(key[(bits < 0x8000).all(1)], minlength=65536)
        values += torch.bincount(e.flatten().to(torch.int64), minlength=256)
    groups, positive = groups.view(256, 256).cpu(), positive.view(256, 256).cpu()
    used = values[1:].nonzero().flatten() + 1  # zeros keep their field
    if used.numel() == 0:
        return 0
    low, high = int(used[0]), int(used[-1])
    best = None
    for start in range(1, 240):
        s = WINDOW - start
        if low + s < 1 or high + s > 254:  # a shifted value must stay a normal BF16
            continue
        escaped = int(groups.sum() - groups[start:, :start + 16].sum() + positive[start:, :start + 2].sum())
        if best is None or escaped < best[0]:
            best = (escaped, s)
    if best is None:
        raise ValueError("no power-of-two scale keeps this matrix's values in BF16's range")
    return best[1]


def _shifted(bits: torch.Tensor, s: int) -> torch.Tensor:
    """BF16 bits of the values times 2^s (zeros stay zeros)."""
    e = (bits >> 7) & 0xFF
    return torch.where(e == 0, bits, (bits & ~(0xFF << 7)) | ((e + s) << 7))


def pack(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12:
    """weight [N, K] BF16, K a multiple of 256, or matrices of `parts` rows stacked: each gets its own scale, and the
    kernel reads them as `gemv`'s segments. Raises ValueError for a matrix NF12 cannot hold."""
    n, k = weight.shape
    parts = (n,) if parts is None else tuple(parts)
    if weight.dtype != torch.bfloat16 or k % CHUNK or sum(parts) != n or not 1 <= len(parts) <= 3:
        raise ValueError("NF12 packs BF16 matrices [N, K] with K a multiple of 256, at most three stacked")
    packed = torch.empty((n, k // CHUNK, 384), dtype=torch.uint8, device=weight.device)
    escapes, shifts, count, zero_slot, row = [], [], 0, None, 0
    for rows in parts:
        s = _shift(weight[row:row + rows])
        shifts.append(s)
        for a, b in _slices(rows, k):
            sh = _shifted(_bits(weight[row + a:row + b]), s).view(-1, 8)
            hi, lo = sh >> 8, sh & 0xFF
            even, odd = hi[:, 0::2], hi[:, 1::2]
            meta = (odd & 0x87) | ((even & 0x80) >> 1) | ((even & 0x07) << 3)
            escaped = (((hi >> 3) & 0xF) != 0b0111).any(1) | (meta == 0).all(1)
            zero = (sh == 0).all(1)
            index = torch.zeros(sh.shape[0], dtype=torch.int64, device=weight.device)
            if bool(zero.any()):
                if zero_slot is None:
                    zero_slot, count = count, count + 1
                    escapes.append(sh.new_zeros((1, 8)))
                index[zero] = zero_slot
            own = escaped & ~zero
            index[own] = count + torch.arange(int(own.sum()), device=weight.device)
            count += int(own.sum())
            escapes.append(sh[own])
            slot = torch.stack([index & 0xFF, (index >> 8) & 0xFF, (index >> 16) & 0xFF, (index >> 24) & 0xFF,
                                *(torch.zeros_like(index),) * 4], dim=1)
            meta = torch.where(escaped[:, None], torch.zeros_like(meta), meta)
            lo = torch.where(escaped[:, None], slot.to(lo.dtype), lo)
            out = packed[row + a:row + b]
            out[:, :, :128] = meta.to(torch.uint8).view(b - a, k // CHUNK, 128)
            out[:, :, 128:] = lo.to(torch.uint8).view(b - a, k // CHUNK, 256)
        row += rows
    table = torch.cat(escapes).to(torch.int16) if count else torch.zeros((1, 8), dtype=torch.int16, device=weight.device)
    scales = torch.tensor([2.0 ** -s for s in shifts], dtype=torch.float32, device=weight.device)
    return Nf12(packed.view(n, 3 * k // 2), table.contiguous(), scales, tuple(shifts), parts, k)


def unpack(nf12: Nf12) -> torch.Tensor:
    """The BF16 matrix `pack` was given, rebuilt with the kernel's arithmetic."""
    n, k = nf12.out_features, nf12.in_features
    out = torch.empty((n, k), dtype=torch.bfloat16, device=nf12.packed.device)
    packed = nf12.packed.view(n, k // CHUNK, 384)
    table = nf12.escapes.to(torch.int32) & 0xFFFF
    row = 0
    for rows, s in zip(nf12.parts, nf12.shifts):
        for a, b in _slices(rows, k):
            chunk = packed[row + a:row + b].to(torch.int32)
            meta, lo = chunk[:, :, :128].reshape(-1, 4), chunk[:, :, 128:].reshape(-1, 8)
            odd = (meta & 0x87) | 0x38
            even = ((meta << 1) & 0x80) | ((meta >> 3) & 0x07) | 0x38
            sh = torch.empty_like(lo)
            sh[:, 0::2] = (even << 8) | lo[:, 0::2]
            sh[:, 1::2] = (odd << 8) | lo[:, 1::2]
            escaped = (meta == 0).all(1)
            index = lo[:, 0] | (lo[:, 1] << 8) | (lo[:, 2] << 16) | (lo[:, 3] << 24)
            sh = torch.where(escaped[:, None], table[torch.where(escaped, index, torch.zeros_like(index)).to(torch.int64)], sh)
            bits = _shifted(sh, -s)
            out[row + a:row + b] = torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16).view(b - a, k).view(torch.bfloat16)
        row += rows
    return out


def checked(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12:
    """`pack`, refusing a copy that does not decode to the matrix bit for bit."""
    nf12 = pack(weight, parts)
    if not torch.equal(unpack(nf12).view(torch.int16), weight.view(torch.int16)):
        raise RuntimeError("the NF12 copy does not decode to its BF16 matrix")
    return nf12


def copy(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12 | None:
    """`checked`, or None (with a warning) for a matrix NF12 cannot hold, whose calls then read the BF16 matrix."""
    try:
        return checked(weight, parts)
    except ValueError as exc:
        warnings.warn(f"no NF12 copy of a {tuple(weight.shape)} matrix ({exc}): its decode calls read the BF16 matrix")
        return None
