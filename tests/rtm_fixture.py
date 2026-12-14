"""A made-up binarised animation (`BMTR` version 5) for the tests: written the way `rtm.py` reads one, no game file in
it. A pose is (quaternion x y z w, translation), stored as the game stores it (16384 = 1, half floats)."""

from __future__ import annotations

import struct

import numpy as np

from heat3d_ext_arma3.compress import lzo1x_literal


def _z(s: str) -> bytes:
    return s.encode() + b"\0"


def _poses(poses) -> bytes:
    out = b""
    for q, t in poses:
        out += struct.pack("<4h", *(int(round(x * 16384)) for x in q))
        out += np.array(t, "<f2").tobytes()
    return out


def build_rtm(bones, phases, times=None, events=(), step=(0.0, 0.0, 0.0), lzo=(), version=5) -> bytes:
    """`phases`: per phase one pose per bone; `lzo`: the phases stored LZO-packed; `events`: (name, phase)."""
    times = list(times if times is not None else np.linspace(0.0, 1.0, len(phases)))
    out = b"BMTR" + struct.pack("<IB3f", version, 1, *step) + struct.pack("<III", len(phases), 0, len(bones))
    out += struct.pack("<I", len(bones)) + b"".join(_z(b) for b in bones)
    out += struct.pack("<II", 0, len(events))
    for name, phase in events:
        out += struct.pack("<I", 0) + _z(name) + struct.pack("<f", phase) + _z("")
    out += struct.pack("<IB", len(times), 0) + struct.pack(f"<{len(times)}f", *times)
    for k, poses in enumerate(phases):
        data = _poses(poses)
        if k in lzo:
            out += struct.pack("<IB", len(poses), 2) + lzo1x_literal(data)
        else:
            out += struct.pack("<IB", len(poses), 0) + data
    return out
