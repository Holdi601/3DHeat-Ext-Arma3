"""
Binarised animations (`.rtm` as Arma 3 ships them, signature `BMTR`): the bones an animation moves and, per phase,
each bone's pose - what posing a soldier's model needs.

Layout as read here (little-endian; `z` a zero-terminated string; a *compressed array* as in `odol.py`: a 32-bit
count, then, when the count is not zero, a flag byte - 0 raw, 2 an LZO1X stream of count x element bytes):

* head: `BMTR`, version (3 to 5), a flag byte, the step (three floats: how far one cycle moves the man), the phase
  count, one more number, the bone count;
* the bone names: a count, then the names;
* a count (always 0 in the game's files) and the events: per event a number, its name (`StepSound`), its phase and
  a parameter string;
* the phases' times (a compressed array of floats, 0 to 1);
* per phase a compressed array of 14-byte poses, one per bone: a rotation quaternion (x, y, z, w; four signed 16-bit
  numbers, 16384 = 1) and a translation (three 16-bit half floats, metres).

A pose is the bone's move from the model's rest pose in the model's own frame, not from its parent's: a vertex at
`p` (model frame, the binariser's centre added back) that follows the bone goes to `R p + t`.
Everything is checked as it is read; an animation that does not read raises `RtmError`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from .compress import CompressionError, lzo1x_decode

#: The quaternions' fixed-point scale.
QUAT_ONE = 16384.0
POSE_BYTES = 14


class RtmError(ValueError):
    pass


@dataclass
class Event:
    kind: int
    name: str
    phase: float
    param: str


@dataclass
class Animation:
    version: int
    step: tuple[float, float, float]
    bones: list[str]  # lower case
    times: np.ndarray  # (phases,) float32
    rotations: np.ndarray  # (phases, bones, 4) float64, x y z w, unit length
    translations: np.ndarray  # (phases, bones, 3) float64
    events: list[Event] = field(default_factory=list)

    def bone(self, name: str) -> int:
        n = name.lower()
        for i, b in enumerate(self.bones):
            if b == n:
                return i
        return -1

    def phase_at(self, t: float) -> int:
        """The phase nearest to time `t` (0 to 1)."""
        if not len(self.times):
            raise RtmError("an animation without phases")
        return int(np.argmin(np.abs(self.times - t)))

    def matrices(self, phase: int = 0) -> dict[str, np.ndarray]:
        """Per bone (by its lower-case name) the 3x4 matrix [R | t] it moves its vertices by at a phase."""
        out = {}
        for i, b in enumerate(self.bones):
            m = np.zeros((3, 4))
            m[:, :3] = quat_matrix(self.rotations[phase, i])
            m[:, 3] = self.translations[phase, i]
            out[b] = m
        return out


def quat_matrix(q) -> np.ndarray:
    """The rotation of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.d = data
        self.o = 0

    def take(self, fmt: str):
        try:
            v = struct.unpack_from("<" + fmt, self.d, self.o)
        except struct.error:
            raise RtmError(f"animation ends early at {self.o:,}") from None
        self.o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def count(self, limit: int) -> int:
        c = self.take("I")
        if c > limit:
            raise RtmError(f"implausible count {c:,} at {self.o - 4:,}")
        return c

    def z(self) -> str:
        e = self.d.find(b"\0", self.o)
        if e < 0:
            raise RtmError(f"string runs off the end at {self.o:,}")
        v = self.d[self.o:e].decode("utf-8", "replace")
        self.o = e + 1
        return v

    def array(self, size: int, limit: int) -> tuple[int, bytes]:
        c = self.count(limit)
        if not c:
            return 0, b""
        flag = self.take("B")
        n = c * size
        if flag == 0:
            if self.o + n > len(self.d):
                raise RtmError(f"animation ends early at {self.o:,} ({n:,} bytes wanted)")
            out = self.d[self.o:self.o + n]
            self.o += n
            return c, out
        if flag == 2:
            try:
                out, used = lzo1x_decode(self.d, n, self.o)
            except CompressionError as exc:
                raise RtmError(f"array at {self.o:,}: {exc}") from None
            self.o += used
            return c, out
        raise RtmError(f"unknown array packing {flag} at {self.o - 1:,}")


def read_rtm(data: bytes) -> Animation:
    if data[:4] != b"BMTR":
        raise RtmError("not a binarised animation (BMTR)" + (": a text animation (RTM_)" if data[:4] == b"RTM_" else ""))
    r = _Reader(data)
    r.o = 4
    version = r.take("I")
    if not 3 <= version <= 5:
        raise RtmError(f"animation version {version} not read (5 is Arma 3's)")
    r.take("B")
    step = tuple(float(x) for x in r.take("3f"))
    phases = r.count(100_000)
    r.take("I")
    nbones = r.count(4096)
    nnames = r.count(4096)
    if nnames != nbones:
        raise RtmError(f"{nnames} bone names for {nbones} bones")
    bones = [r.z().lower() for _ in range(nnames)]
    extra = r.take("I")
    if extra:
        raise RtmError(f"{extra} unknown entries before the events")
    events = []
    for _ in range(r.count(10_000)):
        kind = r.take("I")
        name = r.z()
        phase = r.take("f")
        events.append(Event(kind, name, float(phase), r.z()))
    nt, raw = r.array(4, 100_000)
    if nt != phases:
        raise RtmError(f"{nt} phase times for {phases} phases")
    times = np.frombuffer(raw, "<f4").astype(np.float32) if nt else np.zeros(0, np.float32)
    rot = np.zeros((phases, nbones, 4))
    tra = np.zeros((phases, nbones, 3))
    rot[:, :, 3] = 1.0
    for p in range(phases):
        c, raw = r.array(POSE_BYTES, 4096)
        if c == 0:
            continue
        if c != nbones:
            raise RtmError(f"phase {p}: {c} poses for {nbones} bones")
        a = np.frombuffer(raw, np.uint8).reshape(c, POSE_BYTES)
        q = a[:, :8].copy().view("<i2").astype(np.float64) / QUAT_ONE
        norm = np.linalg.norm(q, axis=1)
        if (np.abs(norm - 1.0) > 0.01).any():
            raise RtmError(f"phase {p}: a rotation that is no unit quaternion")
        rot[p] = q / norm[:, None]
        tra[p] = a[:, 8:].copy().view("<f2").astype(np.float64)
    if r.o != len(data):
        raise RtmError(f"animation ends at {r.o:,}, the file at {len(data):,}")
    if not np.isfinite(tra).all():
        raise RtmError("a translation that is no number")
    return Animation(version, step, bones, times, rot, tra, events)
