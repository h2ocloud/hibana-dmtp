"""tools/qwen4_from_gguf.py's pure pieces: the V-head order llama.cpp's conversion applies is undone exactly, and the
NVFP4 encoding is the layout the checkpoint stores (E2M1 codes rounded to nearest even, two a byte with the low nibble
first, E4M3 block scales of 16)."""
import importlib.util
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location("qwen4_from_gguf", Path(__file__).parents[2] / "tools" / "qwen4_from_gguf.py")
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)


def reorder_v(t, dim, head_dim, nk=16, nv=32):
    """llama.cpp's `_reorder_v_heads`: V heads grouped by K head -> tiled."""
    shape = list(t.shape)
    return t.reshape(*shape[:dim], nk, nv // nk, head_dim, *shape[dim + 1:]).transpose(dim, dim + 1).reshape(shape)


def test_unreorder_v_inverts_the_llama_cpp_reorder():
    rows = torch.randn(32 * 128, 8)
    assert torch.equal(conv.unreorder_v(reorder_v(rows, 0, 128), 0, 128), rows)
    cols = torch.randn(4, 32 * 128)
    assert torch.equal(conv.unreorder_v(reorder_v(cols, 1, 128), 1, 128), cols)
    heads = torch.randn(32, 1)
    assert torch.equal(conv.unreorder_v(reorder_v(heads, 0, 1), 0, 1), heads)
    assert not torch.equal(reorder_v(rows, 0, 128), rows)


def test_e2m1_rounds_ties_to_even():
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    assert conv.e2m1_codes(ties).tolist() == [0, 2, 2, 4, 4, 6, 6]
    assert conv.e2m1_codes(torch.tensor([-6.0, -0.5, 7.0])).tolist() == [15, 9, 7]


def test_nvfp4_round_trip_and_layout():
    g = torch.tensor(0.01)
    w = (conv.E2M1_VALUES[torch.arange(16)].repeat(4, 2) * g)  # every E2M1 value; each block tops out at 6
    packed, scale = conv.nvfp4_quantize(w, g)
    assert packed.dtype == torch.uint8 and packed.shape == (4, 16)
    assert scale.dtype == torch.float8_e4m3fn and scale.shape == (4, 2) and torch.all(scale.float() == 1)
    assert packed[0, 0].item() == 0x10 and packed[0, 3].item() == 0x76  # (0, 0.5) and (4, 6): the low nibble first
    assert torch.equal(conv.nvfp4_dequantize(packed, scale, g), w)

    torch.manual_seed(0)
    w = torch.randn(64, 256)
    g = w.abs().amax() / (6 * 448)
    err = lambda four_over_six: float((conv.nvfp4_dequantize(*conv.nvfp4_quantize(w, g, four_over_six), g) - w).norm() / w.norm())  # noqa: E731
    assert err(True) < 0.1 and err(True) <= err(False)
