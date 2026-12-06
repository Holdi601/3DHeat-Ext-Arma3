"""
Arma 3's textures (`.paa`, openly documented): read to an RGBA image at the size wanted, for the model pack's and
the levels' base colours.

Layout (little-endian): a 16-bit type (`0xFF01` DXT1, `0xFF02`-`0xFF05` DXT2-5, `0x4444` ARGB4444, `0x1555`
ARGB1555, `0x8888` ARGB8888, `0x8080` grey with alpha), tags (`GGAT` + a four-letter name read backwards, a 32-bit
length, the data: `CGVA` the average colour, `CXAM` the maximum, `GALF` flags, `SFFO` the mip offsets), a palette
(16-bit count, 3 bytes each), then the mip levels from the largest: 16-bit width and height, a 24-bit length and
the data. A DXT level whose width has the top bit set is LZO1X packed; another format's level is LZSS packed when
its length is not the plain size. Width and height 0 end the list.

`read_paa` picks the first level whose longest side is at most `max_side` (the levels are stored largest first, so
nothing larger is unpacked) and decodes it; anything inconsistent raises `PaaError`.
"""

from __future__ import annotations

import struct

import numpy as np

from .compress import CompressionError, lzo1x_decode, lzss_decode

DXT1, DXT5, ARGB4444, ARGB1555, ARGB8888, AI88 = 0xFF01, 0xFF05, 0x4444, 0x1555, 0x8888, 0x8080
_DXT = {0xFF01: 1, 0xFF02: 3, 0xFF03: 3, 0xFF04: 5, 0xFF05: 5}


class PaaError(ValueError):
    pass


def average_colour(data: bytes) -> tuple | None:
    """The `CGVA` tag's average colour (r, g, b, a in 0..1), or None."""
    i = data.find(b"GGATCGVA", 0, 512)
    if i < 0 or i + 16 > len(data):
        return None
    b, g, r, a = data[i + 12:i + 16]
    return (r / 255, g / 255, b / 255, a / 255)


def _mips(data: bytes):
    """(type, [(width, height, packed flag, data offset, length)])."""
    if len(data) < 8:
        raise PaaError("texture too short")
    kind = struct.unpack_from("<H", data, 0)[0]
    o = 2
    while data[o:o + 4] == b"GGAT":
        n = struct.unpack_from("<I", data, o + 8)[0]
        o += 12 + n
    if o + 2 > len(data):
        raise PaaError("texture ends in its tags")
    o += 2 + 3 * struct.unpack_from("<H", data, o)[0]
    out = []
    while o + 7 <= len(data):
        w, h = struct.unpack_from("<HH", data, o)
        if w == 0 or h == 0:
            break
        ln = int.from_bytes(data[o + 4:o + 7], "little")
        packed = bool(w & 0x8000)
        w &= 0x7FFF
        if o + 7 + ln > len(data):
            raise PaaError("a mip level runs off the end")
        out.append((w, h, packed, o + 7, ln))
        o += 7 + ln
    if not out:
        raise PaaError("texture without mip levels")
    return kind, out


def size_of(data: bytes) -> tuple[int, int]:
    """The largest level's width and height."""
    _k, m = _mips(data)
    return m[0][0], m[0][1]


def _565(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.uint32)
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return np.stack([(r * 527 + 23) >> 6, (g * 259 + 33) >> 6, (b * 527 + 23) >> 6], -1).astype(np.int32)


def _colour_blocks(blk: np.ndarray, dxt1: bool) -> np.ndarray:
    """(n, 8) colour blocks -> (n, 16, 4) RGBA."""
    c0 = blk[:, 0].astype(np.uint16) | (blk[:, 1].astype(np.uint16) << 8)
    c1 = blk[:, 2].astype(np.uint16) | (blk[:, 3].astype(np.uint16) << 8)
    p0, p1 = _565(c0), _565(c1)
    four = (c0 > c1) | (not dxt1)
    pal = np.empty((len(blk), 4, 4), np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, :, 3] = 255
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    pal[:, 3, 3] = np.where(four, 255, 0)
    bits = blk[:, 4:8].astype(np.uint32)
    idx = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    sel = (idx[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None]) & 3
    return np.take_along_axis(pal, sel[:, :, None].astype(np.int64).repeat(4, 2), 1)


def _alpha_blocks(blk: np.ndarray) -> np.ndarray:
    """(n, 8) DXT5 alpha blocks -> (n, 16) alpha."""
    a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
    k = np.arange(1, 7)[None]
    eight = a0 > a1
    pal = np.zeros((len(blk), 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    pal[:, 2:8] = np.where(eight[:, None], ((7 - k) * a0[:, None] + k * a1[:, None]) // 7, 0)
    k5 = np.arange(1, 5)[None]
    pal[:, 2:6] = np.where(eight[:, None], pal[:, 2:6], ((5 - k5) * a0[:, None] + k5 * a1[:, None]) // 5)
    pal[:, 6] = np.where(eight, pal[:, 6], 0)
    pal[:, 7] = np.where(eight, pal[:, 7], 255)
    bits = np.zeros(len(blk), np.uint64)
    for i in range(6):
        bits |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    sel = (bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))[None]) & np.uint64(7)
    return np.take_along_axis(pal, sel.astype(np.int64), 1)


def decode_dxt(raw: bytes, w: int, h: int, kind: int) -> np.ndarray:
    """A DXT1/3/5 level -> (h, w, 4) uint8."""
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    size = 8 if kind == 1 else 16
    if len(raw) < bw * bh * size:
        raise PaaError(f"DXT data short: {len(raw):,} of {bw * bh * size:,} bytes")
    b = np.frombuffer(raw, np.uint8, bw * bh * size).reshape(-1, size)
    if kind == 1:
        px = _colour_blocks(b, True)
    else:
        px = _colour_blocks(b[:, 8:], False)
        if kind == 5:
            px[:, :, 3] = _alpha_blocks(b[:, :8])
        else:  # DXT3: explicit 4-bit alpha
            a = b[:, :8]
            nib = np.stack([a & 15, a >> 4], -1).reshape(-1, 16).astype(np.int32)
            px[:, :, 3] = nib * 17
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def _plain(raw: bytes, w: int, h: int, kind: int) -> np.ndarray:
    n = w * h
    if kind == ARGB8888:
        a = np.frombuffer(raw, np.uint8, n * 4).reshape(h, w, 4)
        return a[:, :, [2, 1, 0, 3]].copy()
    if kind == AI88:
        a = np.frombuffer(raw, np.uint8, n * 2).reshape(h, w, 2)
        return np.dstack([a[:, :, 0], a[:, :, 0], a[:, :, 0], a[:, :, 1]])
    v = np.frombuffer(raw, "<u2", n).reshape(h, w).astype(np.uint32)
    if kind == ARGB4444:
        ch = [(v >> s) & 15 for s in (8, 4, 0, 12)]
        return (np.dstack(ch) * 17).astype(np.uint8)
    if kind == ARGB1555:
        ch = [((v >> s) & 31) * 255 // 31 for s in (10, 5, 0)] + [((v >> 15) & 1) * 255]
        return np.dstack(ch).astype(np.uint8)
    raise PaaError(f"texture type {kind:#06x} not read")


def read_paa(data: bytes, max_side: int = 1024) -> np.ndarray:
    """The texture as (h, w, 4) uint8 RGBA, at its first level no larger than `max_side` (the smallest if none is)."""
    kind, mips = _mips(data)
    pick = next((m for m in mips if max(m[0], m[1]) <= max_side), mips[-1])
    w, h, packed, at, ln = pick
    dxt = _DXT.get(kind)
    if dxt:
        want = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if dxt == 1 else 16)
        try:
            raw = lzo1x_decode(data, want, at)[0] if packed else data[at:at + ln]
        except CompressionError as exc:
            raise PaaError(f"mip {w}x{h}: {exc}") from None
        return decode_dxt(raw, w, h, dxt)
    bpp = 4 if kind == ARGB8888 else 2
    want = w * h * bpp
    raw = data[at:at + ln]
    if ln != want:
        try:
            raw = lzss_decode(data, want, at)[0]
        except CompressionError as exc:
            raise PaaError(f"mip {w}x{h}: {exc}") from None
    return _plain(raw, w, h, kind)
