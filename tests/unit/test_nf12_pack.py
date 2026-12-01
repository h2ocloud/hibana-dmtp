"""NF12, the lossless 12-bit copy of a BF16 matrix (`kernels/nf12.py`): a copy decodes to its matrix bit for bit,
whatever it holds (outliers, zeros, padding rows, stacked matrices with their own scales); the bytes are laid out
where the GEMV kernel's lanes read them, and decode with the kernel's register arithmetic."""
import pytest
import torch

from hibana.kernels import nf12


def _weights(n: int, k: int, seed: int = 0, scale: float = 0.02) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((n, k), generator=g) * scale
    w.view(-1)[torch.randint(0, n * k, (n * k // 400 + 1,), generator=g)] *= 2.0 ** 9  # values outside any 16-exponent window
    w.view(-1)[torch.randint(0, n * k, (n * k // 400 + 1,), generator=g)] *= 2.0 ** -12
    w.view(-1)[torch.randint(0, n * k, (n * k // 900 + 1,), generator=g)] = 0.0
    return w.to(torch.bfloat16)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16)


@pytest.mark.parametrize("n, k, parts", [(16, 256, None), (48, 2304, None), (40, 768, (16, 8, 16)), (24, 3072, (8, 16))])
def test_a_copy_decodes_to_its_matrix(n, k, parts):
    w = _weights(n, k, seed=n + k)
    if parts is not None:  # stacked matrices at different magnitudes: each needs its own scale
        w = torch.cat([part * 2.0 ** (5 * i) for i, part in enumerate(w.split(parts))]).to(torch.bfloat16)
    w[-3:] = 0  # padding rows
    packed = nf12.checked(w, parts)
    assert packed.packed.shape == (n, 3 * k // 2) and packed.packed.dtype == torch.uint8
    assert packed.escapes.dtype == torch.int16 and packed.escapes.shape[1] == 8
    assert torch.equal(_bits(nf12.unpack(packed)), _bits(w))
    assert packed.parts == (parts or (n,)) and len(packed.shifts) == len(packed.parts)
    assert torch.equal(packed.scales, torch.tensor([2.0 ** -s for s in packed.shifts]))
    if parts is not None:
        assert len(set(packed.shifts)) > 1
    escaped = int((packed.packed.view(n, k // 256, 384)[:, :, :128].reshape(-1, 4) == 0).all(1).sum())
    assert 3 * k // 8 <= escaped < n * k // 8 // 2  # the padding rows' groups and the outliers', not the bulk
    assert packed.escapes.shape[0] < escaped  # the all-zero groups share one entry


def test_few_groups_escape_on_trained_like_weights():
    w = (torch.randn((64, 2304), generator=torch.Generator().manual_seed(1)) * 0.02).to(torch.bfloat16)
    packed = nf12.checked(w)
    escaped = (packed.packed.view(64, 9, 384)[:, :, :128].reshape(-1, 4) == 0).all(1).float().mean().item()
    assert escaped < 0.01 and packed.bytes < 0.76 * w.numel() * 2


def test_a_group_whose_meta_bytes_are_zero_escapes():
    """Eight positive values in the window's lowest two exponents pack to zero meta bytes, the escape mark."""
    w = (torch.randn((8, 256), generator=torch.Generator().manual_seed(2)) * 0.02).to(torch.bfloat16)
    packed = nf12.pack(w)
    low = 2.0 ** (112 - packed.shifts[0] - 127)  # the window's lowest exponent, before the scale
    w[0, :8] = torch.tensor([low, low * 1.5, low * 2, low * 3, low, low * 1.25, low * 3.5, low * 2], dtype=torch.bfloat16)
    packed = nf12.checked(w)
    first = packed.packed.view(8, 1, 384)[0, 0]
    assert int(first[:4].to(torch.int32).sum()) == 0
    index = int(first[128]) | int(first[129]) << 8
    assert torch.equal(packed.escapes[index].view(torch.bfloat16).float() * packed.scales[0], w[0, :8].float())


def _byte_perm(x: int, y: int, s: int) -> int:
    """CUDA's __byte_perm: byte n of the result is byte (s >> 4n) & 7 of x's four bytes then y's."""
    src = [(x >> (8 * i)) & 0xFF for i in range(4)] + [(y >> (8 * i)) & 0xFF for i in range(4)]
    return sum(src[(s >> (4 * n)) & 7] << (8 * n) for n in range(4))


def _kernel_decode(meta: int, lo0: int, lo1: int) -> list[int]:
    """`nf12_decode` of csrc/inkling.cu -> the group's eight BF16 bit patterns."""
    odd = (meta & 0x87878787) | 0x38383838
    even = ((meta << 1) & 0x80808080) | ((meta >> 3) & 0x07070707) | 0x38383838
    h03, h47 = _byte_perm(even, odd, 0x1504), _byte_perm(even, odd, 0x3726)
    words = [_byte_perm(h03, lo0, 0x0514), _byte_perm(h03, lo0, 0x2736), _byte_perm(h47, lo1, 0x0514), _byte_perm(h47, lo1, 0x2736)]
    return [(word >> (16 * half)) & 0xFFFF for word in words for half in range(2)]


def test_the_kernels_lanes_find_and_decode_their_groups():
    """Lane l of a warp reads chunk c of row r: its meta word at 384c + 4l and its low bytes at 384c + 128 + 8l, and
    rebuilds values 256c + 8l .. + 7 times 2^s, or reads them from the side buffer when the meta word is zero."""
    n, k = 6, 768
    w = _weights(n, k, seed=7)
    packed = nf12.checked(w, (2, 4))
    raw = packed.packed.numpy().tobytes()
    word = lambda at, size: int.from_bytes(raw[at:at + size], "little")  # noqa: E731
    row_bytes, seen = 3 * k // 2, 0
    for r in range(n):
        s = packed.shifts[0 if r < 2 else 1]
        for chunk in range(k // 256):
            for lane in range(32):
                base = r * row_bytes + chunk * 384
                meta, lo0, lo1 = word(base + 4 * lane, 4), word(base + 128 + 8 * lane, 4), word(base + 132 + 8 * lane, 4)
                got = _kernel_decode(meta, lo0, lo1) if meta else [int(v) & 0xFFFF for v in packed.escapes[lo0]]
                seen += meta == 0
                values = torch.tensor(got, dtype=torch.int32)
                values = torch.where(values >= 0x8000, values - 0x10000, values).to(torch.int16).view(torch.bfloat16)
                want = w[r, 256 * chunk + 8 * lane:256 * chunk + 8 * lane + 8]
                assert torch.equal(values.float() * 2.0 ** -s, want.float()), (r, chunk, lane)
    assert seen > 0


def test_what_nf12_cannot_hold_is_refused():
    w = _weights(8, 256)
    with pytest.raises(ValueError):
        nf12.pack(w[:, :200].contiguous())  # not whole 256-value chunks
    with pytest.raises(ValueError):
        nf12.pack(w.float())
    with pytest.raises(ValueError):
        nf12.pack(w, (4, 2))  # parts that are not the matrix's rows
    sub = w.clone()
    sub.view(torch.int16)[0, 0] = 0x0001  # a subnormal: no exponent to move
    with pytest.raises(ValueError):
        nf12.pack(sub)


def test_the_kernels_segments_and_the_fallback():
    w = _weights(40, 256)
    assert nf12.checked(w).bounds == (40, 40)
    assert nf12.checked(w, (16, 24)).bounds == (16, 40)
    assert nf12.checked(w, (16, 8, 16)).bounds == (16, 24)
    sub = w.clone()
    sub.view(torch.int16)[0, 0] = 0x0001  # NF12 cannot hold it: no copy, the BF16 matrix serves its calls
    with pytest.warns(UserWarning):
        assert nf12.copy(sub) is None
    assert nf12.copy(w) is not None
