"""NumPy / PyTorch decoder for LayerFit TCQ MLX checkpoints (trellis-coded linears, Sushi STQ "PAIR1" and "SPEC1" codes).

A TCQ linear is stored as three tensors next to each other:
  ``<module>.trellis``  uint32 ``[out_pad/32, in_pad/16, 2, n/2]``  (n/16 bits per weight; n listed per module
                        in config.json ``"trellis": {"<module>": n}``)
  ``<module>.suh``      float16 ``[in_pad]``  input-side signs/scales
  ``<module>.svh``      float16 ``[out_pad]`` output-side signs/scales
and the layer computes ``y = H(H(x * suh) @ C) * svh`` with ``H`` the orthonormal Hadamard transform in blocks
of 128 and ``C`` the trellis-decoded ``[in_pad, out_pad]`` matrix. The equivalent dense weight is therefore
``W = diag(svh) · H · C^T · H · diag(suh)`` (``[out_pad, in_pad]``, then cropped to the true shape).

Each 16x16 tile is one tail-biting bit stream of ``16 n`` bits (word 0 first, most significant bit first).
PAIR1 (the default): weight pair ``k`` (0..127) reads the 16-bit window that ends at bit ``(k + 1) * n / 8``
(wrapping to the end of the stream), multiplies it by a 32-bit constant and turns the product into two fp16
values. SPEC1 (config.json ``"trellis_codebook": "spec1-w16"``): every weight ``i`` (0..255) reads its own 16-bit
window, which ends at bit ``((i + 1) * n) >> 4``, and gets one fp16 value from the product.

This is a reference re-implementation of the decode step of ``glimmer_trellis.py`` (the Metal decoder shipped
in the model repos) for CPU evaluation. Trellis format and code constants: Sushi
(https://github.com/beamivalice/sushi), Copyright (c) 2026 Theinruj Toranavikrai, Copyright (c) 2026 David
Dalcu, MIT License. Trellis-coded quantization after QTIP (Tseng et al., NeurIPS 2024).
"""
# The PAIR1 and SPEC1 code constants below come from Sushi (https://github.com/beamivalice/sushi):
#
# MIT License
#
# Copyright (c) 2026 Theinruj Toranavikrai
# Copyright (c) 2026 David Dalcu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

_A, _B, _C, _D = (0x8F9A8E6E, 0x8E258FFE), (0x8E6E8F9A, 0x8E258FFE), (0x8ED78C13, 0x8ECE8C03), (0x8F408FA0, 0x8F118FC9)
# n -> (multiplier, rotate-left, mask for value a, mask for value b); n / 16 = bits per weight
PAIR1: dict[int, tuple[int, int, int, int]] = {
    24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03), 26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    28: (0x7AA2BE15, 3, *_C), 30: (0x7B229E11, 3, *_C), 32: (0x3B22BE15, 3, *_C),
    34: (0x46C63E17, 19, *_A), 36: (0x46C63E17, 19, *_A), 38: (0x46C63E17, 19, *_B), 40: (0x46C63E17, 19, *_A),
    **{n: (0xF75D60FF, 19, *_B) for n in range(42, 56, 2)},
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE), 58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    60: (0xE2C7FC0D, 19, *_D), 62: (0xE2C7FC0D, 19, *_D), 64: (0xE2C7FC0D, 19, *_D),
}
# n -> (multiplier, mask): every weight has its own 16-bit window (Sushi table spec1-w16, digest a8acacfc)
SPEC1: dict[int, tuple[int, int]] = {
    16: (0x84851707, 0x8FFE8AD0), 18: (0x7B7F1635, 0x8FFE8BD0), 20: (0x79A0E3C5, 0x8FFE8AC0), 22: (0x899D2319, 0x8FFE8BD8),
    24: (0x862D1C19, 0x8FEE8C30), 26: (0x862D1D37, 0x8FEE8C30), 28: (0x862D1D37, 0x8FFE8C10), 30: (0x842F1F37, 0x8FFC8D10),
    32: (0x840F1F67, 0x8FFC8D10), 34: (0x844F1F77, 0x8FFE8D40), 36: (0x840D1F37, 0x8FFE8E10), 38: (0x84091F33, 0x8FE88E00),
    40: (0x844D1F77, 0x8FE08E00), 42: (0x843C1FA7, 0x8FFE8E40), 44: (0x844C1F7F, 0x8FFC8F02), 46: (0x841C1FB9, 0x8FE88F04),
    48: (0x842C1FC7, 0x8FFE8FD0), 50: (0x83FC1FA3, 0x8FFE8FD0), 52: (0x83FC1FA3, 0x8FFE8FC1), 54: (0x83FC1FA3, 0x8FFE8FD0),
    56: (0x83FC1FA3, 0x8FEE8FC0), 58: (0x84061F77, 0x8FD08F80), 60: (0x84081F6F, 0x8FFE8FC0), 62: (0x84081F25, 0x8FFE8FE0),
    64: (0x83F81F6F, 0x8FF48FC0), 66: (0x83F81F6F, 0x8FF68FE0), 68: (0x83F81F6F, 0x8FEE8FE0), 70: (0x7E2BEFF9, 0x8FE18FE6),
    72: (0x84081F91, 0x8FFE8FD4), 74: (0x80081E93, 0x8FEA8FF0), 76: (0x84081FB7, 0x8FF28FFD), 78: (0x84069F27, 0x8FE48FD0),
    80: (0x80040719, 0x8FF08FF8), 82: (0xD0001BCF, 0x8FFA8FFC), 84: (0xD0001BCF, 0x8FF68FFC), 86: (0xB0001BEF, 0x8FDE8FF6),
    88: (0x80001B61, 0x8FFE8FFD), 90: (0x80001B9F, 0x8FFE8FF0), 92: (0x80001BCF, 0x8FDE8FFC), 94: (0x8000189F, 0x8FEE8FE0),
    96: (0xC0001B27, 0x8FF88FF4), 98: (0xD0001A91, 0x8FFE8FF0), 100: (0xB0001BEF, 0x8FFE8FE4), 102: (0xD0001871, 0x8FDC8FF8),
    104: (0xD0001871, 0x8FFE8FF8), 106: (0xD0001871, 0x8FFC8FFF), 108: (0xD0001871, 0x8FFC8FFF), 110: (0xB00018EF, 0x8FF48FFC),
    112: (0x30001867, 0x8FFE8FFE), 114: (0xB00018EF, 0x8FFA8FF8), 116: (0xB00018EF, 0x8FFE8FF8), 118: (0xB00018EF, 0x8FFE8FF9),
    120: (0xB00018EF, 0x8FFC8FF8), 122: (0xB00018EF, 0x8FFE8FF8), 124: (0x40001809, 0x8FFE8FFC), 126: (0xB00018BF, 0x8FFE8FFC),
    128: (0x80001871, 0x8FFC8FFA),
}
CODEBOOKS = {"pair1-w16": PAIR1, "spec1-w16": SPEC1}
DEFAULT_CODEBOOK = "pair1-w16"
TILE_SCALE = 4096.0


def _lane_layout() -> tuple[np.ndarray, np.ndarray]:
    """Row / column (inside a 16x16 tile) of the first value of each pair k = 4 * lane + j; the second value
    of the pair sits one row lower."""
    k = np.arange(128); lane, j = k // 4, k % 4
    return (lane % 4) * 2 + 8 * (j % 2), lane // 4 + 8 * (j // 2)


_ROW, _COL = _lane_layout()


def _windows(words: np.ndarray, n: int, per_tile: int = 128) -> np.ndarray:
    """16-bit trellis states ``[..., per_tile]`` of tile bit streams ``words [..., n/2]`` (uint32): one state
    per weight pair (128, PAIR1) or per weight (256, SPEC1). The last bit of weight i is ((i + 1) * n) >> 4."""
    nw = n // 2
    end = ((np.arange(per_tile, dtype=np.int64) + 1) * (256 // per_tile) * n) >> 4
    last = (end - 1) // 32
    prev = np.where(last > 0, last - 1, nw - 1)
    sh = (32 * (last + 1) - end).astype(np.uint64)
    w = words.astype(np.uint64)
    f = (w[..., prev] << np.uint64(32)) | w[..., last]
    return ((f >> sh) & np.uint64(0xFFFF)).astype(np.uint32)


def _half_pair(word: np.ndarray, mask: int) -> np.ndarray:
    """(lo16 as fp16) + (hi16 as fp16), added in fp16 like the Metal ``half2`` code."""
    v = (word & np.uint32(mask)).astype(np.uint32)
    lo = (v & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = (v >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return lo + hi


def decode_spec1(states: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Values of the even and the odd weights from the 256 states of a tile."""
    mult, mask = SPEC1[n]
    v = _half_pair(((states.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)).astype(np.uint32), mask)
    return v[..., 0::2], v[..., 1::2]


def decode_codes(states: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    mult, rot, m0, m1 = PAIR1[n]
    p = (states.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    p = p.astype(np.uint32)
    r = ((p << np.uint32(rot)) | (p >> np.uint32(32 - rot))).astype(np.uint32)
    return _half_pair(p, m0), _half_pair(r, m1)


def trellis_dense(trellis: np.ndarray, n: int | None = None, *, codebook: str = DEFAULT_CODEBOOK,
                  chunk: int = 16) -> np.ndarray:
    """Coded matrix ``C [in_pad, out_pad]`` (float32, tile scale applied) from ``trellis [OP, IT, 2, n/2]``.

    Equals ``dense()`` in glimmer_trellis.py (which returns it as float16)."""
    t = np.ascontiguousarray(trellis).view(np.uint32)
    op, it, two, nw = t.shape
    if two != 2:
        raise ValueError(f"trellis shape {t.shape}: third axis must be 2")
    n = 2 * nw if n is None else int(n)
    if codebook not in CODEBOOKS:
        raise ValueError(f"unknown TCQ codebook {codebook!r}; known: {sorted(CODEBOOKS)}")
    if n != 2 * nw or n not in CODEBOOKS[codebook]:
        raise ValueError(f"trellis n={n} does not match words per tile {nw} or has no {codebook} constants")
    out = np.empty((it * 16, op * 32), np.float32)

    def _decode(o0: int) -> None:                               # each chunk writes its own columns of ``out``
        blk = t[o0:o0 + chunk]                                  # [ob, IT, 2, nw]
        a, b = (decode_spec1(_windows(blk, n, 256), n) if codebook == "spec1-w16"
                else decode_codes(_windows(blk, n), n))         # [ob, IT, 2, 128] fp16
        a = (a * np.float16(TILE_SCALE)).astype(np.float32)
        b = (b * np.float16(TILE_SCALE)).astype(np.float32)
        ob = blk.shape[0]
        tile = np.zeros((ob, it, 2, 16, 16), np.float32)        # [.., row(in), col(out)]
        tile[..., _ROW, _COL] = a
        tile[..., _ROW + 1, _COL] = b
        # in = i*16 + row ; out = op*32 + p*16 + col
        out[:, o0 * 32:(o0 + ob) * 32] = tile.transpose(1, 3, 0, 2, 4).reshape(it * 16, ob * 32)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:   # numpy releases the GIL here
        list(pool.map(_decode, range(0, op, chunk)))
    return out


def _hadamard128(dtype=torch.float32) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / np.sqrt(128.0)).to(dtype)


def _had_last(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    s = x.shape
    return (x.reshape(*s[:-1], s[-1] // 128, 128) @ h).reshape(s)


def tcq_weight(trellis, suh, svh, *, n: int | None = None, codebook: str = DEFAULT_CODEBOOK,
               shape: tuple[int, int] | None = None,
               device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dense ``[out, in]`` weight of one TCQ linear (math in float32). ``shape`` crops the 128-padding."""
    to_np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    tr = to_np(trellis)
    if tr.dtype == np.int32:
        tr = tr.view(np.uint32)
    elif tr.dtype != np.uint32:
        raise TypeError(f"trellis codes must be uint32 (or int32), got {tr.dtype}")
    C = torch.from_numpy(trellis_dense(tr, n, codebook=codebook)).to(device)       # [in_pad, out_pad]
    f = lambda t: (t.detach().float() if isinstance(t, torch.Tensor) else torch.from_numpy(np.asarray(t, np.float32))).to(device)
    su, sv = f(suh).reshape(-1), f(svh).reshape(-1)
    if su.numel() != C.shape[0] or sv.numel() != C.shape[1]:
        raise ValueError(f"suh {su.numel()} / svh {sv.numel()} do not match coded matrix {tuple(C.shape)}")
    if C.shape[0] % 128 or C.shape[1] % 128:
        raise ValueError(f"coded matrix {tuple(C.shape)} is not padded to multiples of 128")
    if shape is not None and (shape[0] > C.shape[1] or shape[1] > C.shape[0]):
        raise ValueError(f"shape {tuple(shape)} exceeds the padded weight {(C.shape[1], C.shape[0])}")
    h = _hadamard128().to(device)
    # had(C.T).T = H C  ->  * suh (rows)  ->  had over out  ->  * svh  ->  transpose
    WT = _had_last((_had_last(C.T, h).T) * su[:, None], h) * sv
    W = WT.T
    if shape is not None:
        W = W[: shape[0], : shape[1]]
    return W.contiguous().to(dtype)
