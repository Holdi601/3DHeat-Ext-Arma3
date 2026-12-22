"""
A terrain's placed objects drawn as themselves, in their textures, and the level `.glb` that holds them.

Each placed model is read once (`odol.py`, its faces as the model pack reads them: `models._geometry`, with the
proxies that are part of it) at one of its own visual levels of detail and drawn wherever the terrain places it,
as a glTF mesh many nodes share (each node `structure:<model>`, its placement as the node's matrix). The level of
detail is the finest within a triangle budget: TREE_TRIS for vegetation (a tree's far levels are crossed cards cut
out by their alpha), BIG_TRIS for models over BIG metres across (buildings), SMALL_TRIS for the rest; a model with
no level within it is drawn at its coarsest. A whole island would hold far more than a browser draws, so the
budgets shrink together (halving, `ObjectModels.plan`) until the placed models' triangles add up to LEVEL_TRIS at
most (estimated from the levels' sizes in the file, before any is decoded) - buildings and other objects first,
vegetation in what they leave; at MIN_SCALE the smallest placed models of a group are left out until they fit,
and past MAX_PLACED placements too. A model that does not read is drawn as its box, as before, and counted.

Looks as `looks.py` resolves them: images at most IMAGE_SIDE a side (256 when a level has more than
MANY_TEXTURES of them, so they fit the viewer's one atlas), one image per texture however often it is drawn, JPEG,
or PNG where its alpha cuts it out (foliage, fences, nets: glTF MASK); glass BLEND. Every primitive carries COLOR_0
(the look's colour, sRGB bytes) and, with an image, TEXCOORD_0 (repeating: a wall's UVs may run past 0..1). A
textured material's `baseColorFactor` is white. Where the model's rvmat has them on the same UVs, a textured
material also carries its normal map and metal/roughness (+ occlusion) image, MAP_SIDE at most, MAP_BUDGET in all.

The ground keeps its colour map (POSITION, NORMAL, TEXCOORD_0 and one JPEG), the sea and roads their flat colours.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .looks import Images, Looks
from .odol import OdolError, read_model

TREE_TRIS = 400
BIG_TRIS = 6000
SMALL_TRIS = 1200
BIG = 8.0
#: The placed models' triangles in all, at most (`plan`), and the smallest budget share before small models go.
LEVEL_TRIS = 12_000_000
MIN_SCALE = 1 / 16
#: The most placements (glTF nodes) a level holds; past it the smallest placed models are left out.
MAX_PLACED = 300_000
IMAGE_SIDE = 512
MANY_TEXTURES = 400
#: The level's images together, at most (the least-covering textures shrink first).
IMAGE_BUDGET = 150_000_000
#: Placed models' normal and metal/roughness images: at most this a side, and in all per level.
MAP_SIDE = 256
MAP_BUDGET = 50_000_000
#: A visual level's bytes in the file per triangle, about (for the plan, before a level is decoded).
BYTES_PER_TRI = 33
#: Placed models as instanced kinds (the default, `write_level_glb(instanced=True)`): each model once in its chain of
#: the game's visual levels - from the finest with at most KIND_FINEST triangles, each next one kept when it has at
#: most KIND_STEP of the one before, KIND_SHAPES at most - and every placement an instance. A shape hands over to the
#: next where the model would stand SWITCH_PX[i] pixels across on the reference screen (LOD_FOCAL_PX: 1080 lines,
#: 60 degrees high), as the game swaps a model's levels by its size on screen.
KIND_FINEST = 40_000
KIND_STEP = 0.8
KIND_SHAPES = 5
SWITCH_PX = (240.0, 100.0, 40.0, 16.0)
LOD_FOCAL_PX = 540.0 / np.tan(np.pi / 6)
VEGETATION = re.compile(r"\\(plants|vegetation|tree|bush|plants_f|vegetation_f|plants2)(\\|_)|\\t_|\\b_", re.I)
F = np.array([1.0, 1.0, -1.0])  # Arma's world (x east, y up, z north) -> the level's (z south)


@dataclass
class Placed:
    model: int  # the terrain's model number
    m: np.ndarray  # (4, 3): aside, up, direction, position (Arma's world frame)
    size: float  # across, metres (the model's box diagonal times its placement's scale)


@dataclass
class Mesh:
    v: np.ndarray  # (n, 3) float32, the model's binarised frame
    t: np.ndarray  # (m, 3)
    c: np.ndarray  # (n, 4) uint8
    uv: np.ndarray  # (n, 2) float32
    look: np.ndarray  # (m,) look per triangle


class ObjectModels:
    """Placed models read at their chosen level of detail, cached; `report` counts what was read and what not."""

    def __init__(self, fs, paths: list[str], looks: Looks, boxes: dict | None = None) -> None:
        self.fs = fs
        self.boxes = boxes or {}
        self.paths = paths
        self.looks = looks
        self.report: dict[str, int] = {}
        self.scale = 1.0
        self.veg_scale = 1.0
        self._tris: dict[int, list[int]] = {}
        self._mesh: dict[int, Mesh | None] = {}
        self._chain: dict[int, list[Mesh]] = {}
        self._proxies: dict[str, object] = {}

    def _note(self, k: str, n: int = 1) -> None:
        self.report[k] = self.report.get(k, 0) + n

    def _read(self, mi: int):
        return read_model(self.fs.read(self.paths[mi].lstrip("\\")))

    def lod_tris(self, mi: int) -> list[int]:
        """Estimated triangles of each visual level, finest first (from their sizes in the file)."""
        if mi not in self._tris:
            try:
                m = self._read(mi)
                self._tris[mi] = [max(1, (m.ends[i] - m.starts[i]) // BYTES_PER_TRI) for i in m.visual()]
            except Exception:  # noqa: BLE001 - a model that does not read is left out
                self._tris[mi] = []
        return self._tris[mi]

    def vegetation(self, mi: int) -> bool:
        return bool(VEGETATION.search(self.paths[mi]))

    def budget(self, mi: int, size: float) -> int:
        veg = self.vegetation(mi)
        base = TREE_TRIS if veg else BIG_TRIS if size >= BIG else SMALL_TRIS
        return max(1, int(base * (self.veg_scale if veg else self.scale)))

    def _pick(self, mi: int, size: float) -> int:
        c = self.lod_tris(mi)
        b = self.budget(mi, size)
        return next((k for k, x in enumerate(c) if x <= b), len(c) - 1)

    def _cost(self, p: Placed) -> int:
        c = self.lod_tris(p.model)
        return c[self._pick(p.model, p.size)] if c else 12

    def _plan_group(self, placed: list[Placed], total: int, most: int, attr: str, what: str) -> tuple[list, int]:
        setattr(self, attr, 1.0)
        while True:
            n = sum(self._cost(p) for p in placed)
            if n <= total or getattr(self, attr) <= MIN_SCALE:
                break
            setattr(self, attr, getattr(self, attr) / 2)
        kept = placed
        if n > total or len(placed) > most:
            kept, n = [], 0
            for p in sorted(placed, key=lambda q: -q.size):
                c = self._cost(p)
                if n + c > total or len(kept) >= most:
                    break
                kept.append(p)
                n += c
            smallest = min((p.size for p in kept), default=0.0)
            self._note(f"{what} smaller than {smallest:.1f} m across (the level's budget)", len(placed) - len(kept))
        return kept, n

    def plan(self, placed: list[Placed], total: int = LEVEL_TRIS, most: int = MAX_PLACED) -> list[Placed]:
        """Buildings and other objects first, then vegetation in what is left: per group the largest budget share
        (1, 1/2, ... down to MIN_SCALE) whose levels keep the placed models' triangles within the budget; past
        that the group's smallest placed models are left out until they fit (and the placements stay within
        `most`). Returns those kept."""
        placed = [p for p in placed if self.lod_tris(p.model) or self.boxes.get(p.model) is not None]
        veg = [p for p in placed if self.vegetation(p.model)]
        rest = [p for p in placed if not self.vegetation(p.model)]
        kept, n = self._plan_group(rest, total, most, "scale", "objects")
        kept_v, n_v = self._plan_group(veg, max(0, total - n), max(0, most - len(kept)), "veg_scale", "vegetation")
        self.report["placed model triangles (planned)"] = n + n_v
        return kept + kept_v

    def _load_proxy(self, path: str):
        from .models import shape_path

        sp = shape_path(path)
        if sp not in self._proxies:
            try:
                self._proxies[sp] = read_model(self.fs.read(sp)) if self.fs.index.get(sp) is not None else None
            except Exception:  # noqa: BLE001 - a proxy that does not read is left out
                self._proxies[sp] = None
            if len(self._proxies) > 256:
                self._proxies.pop(next(iter(self._proxies)))
        return self._proxies[sp]

    def chain(self, mi: int) -> list[Mesh]:
        """The model's shapes for an instanced kind, finest first (see KIND_FINEST): each in its binarised frame,
        wound as stored. A model that does not read is its box; one that has nothing at all, no shape."""
        if mi in self._chain:
            return self._chain[mi]
        from .models import _geometry, _visual

        out: list[Mesh] = []
        try:
            model = self._read(mi)
            vis = _visual(model)
            est = [max(1, (model.ends[i] - model.starts[i]) // BYTES_PER_TRI) for i in vis]
            first = next((k for k, x in enumerate(est) if x <= KIND_FINEST), len(est) - 1)
            ks = [first]
            for k in range(first + 1, len(est)):
                if est[k] <= est[ks[-1]] * KIND_STEP:
                    ks.append(k)
            if len(ks) > KIND_SHAPES:
                ks = ks[: KIND_SHAPES - 1] + ks[-1:]
            for k in ks:
                geo = _geometry(model, vis[k], {}, self.looks, {}, set(), self._load_proxy, k)
                if not len(geo.t):
                    continue
                used, inv = np.unique(geo.t.reshape(-1), return_inverse=True)
                out.append(Mesh(geo.v[used].astype(np.float32), inv.reshape(-1, 3), geo.c[used],
                                geo.uv[used].astype(np.float32), geo.look.astype(np.int64)))
            if not out:
                self._note("model with nothing drawn at rest")
        except Exception as exc:  # noqa: BLE001 - one model never stops the level
            self._note(f"model not read ({type(exc).__name__})")
            out = []
        if not out and self.boxes.get(mi) is not None:
            out = [box_mesh(*self.boxes[mi])]
            self._note("models drawn as their box (not read)")
        self._chain[mi] = out
        return out

    def mesh(self, mi: int, size: float) -> Mesh | None:
        """The model's faces at its planned level, in its binarised frame, wound as stored (outward positive)."""
        if mi in self._mesh:
            return self._mesh[mi]
        from .models import _geometry, _visual

        out = None
        try:
            model = self._read(mi)
            vis = _visual(model)
            k = min(self._pick(mi, size), len(vis) - 1)
            geo = _geometry(model, vis[k], {}, self.looks, {}, set(), self._load_proxy, k)
            if len(geo.t):
                used, inv = np.unique(geo.t.reshape(-1), return_inverse=True)
                out = Mesh(geo.v[used].astype(np.float32), inv.reshape(-1, 3), geo.c[used], geo.uv[used].astype(np.float32),
                           geo.look.astype(np.int64))
            else:
                self._note("model with nothing drawn at rest")
        except (OdolError, KeyError, ValueError, IndexError, struct.error) as exc:
            self._note(f"model not read ({type(exc).__name__})")
        except Exception as exc:  # noqa: BLE001 - one model never stops the level
            self._note(f"model not read ({type(exc).__name__})")
        if out is None and self.boxes.get(mi) is not None:
            out = box_mesh(*self.boxes[mi])
            self._note("models drawn as their box (not read)")
        self._mesh[mi] = out
        return out


#: A box's outward faces (corner i is (x, y, z) = bits (i & 1, i & 2, i & 4)), wound as a model's own faces.
_BOX = np.array([[0, 4, 6], [0, 6, 2], [1, 7, 5], [1, 3, 7], [0, 1, 5], [0, 5, 4],
                 [2, 7, 3], [2, 6, 7], [0, 2, 3], [0, 3, 1], [4, 7, 6], [4, 5, 7]], dtype=np.int64)
BOX_COLOUR = (191, 189, 179, 255)


def box_mesh(lo, hi) -> Mesh:
    """A model's box (its binarised frame), plain grey, for a model that does not read."""
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    bits = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)], np.float32)
    v = (lo + bits * (hi - lo)).astype(np.float32)
    return Mesh(v, _BOX.copy(), np.tile(np.array(BOX_COLOUR, np.uint8), (8, 1)), np.zeros((8, 2), np.float32),
                np.full(12, -1, np.int64))


def node_matrix(m: np.ndarray) -> list[float]:
    """glTF column-major matrix of a placement: the model's binarised frame -> the level's (x east, y up, z south)."""
    a, u, d, p = (np.asarray(m[i], np.float64) * F for i in range(4))
    return [round(float(x), 6) for x in (*a, 0.0, *u, 0.0, *d, 0.0, *p, 1.0)]


G = np.array([-1.0, 1.0, 1.0])  # a mirrored placement's kind: its shapes mirrored once more, along x


def kind_placements(ms: np.ndarray, mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    """Placements (n, 4, 3: aside, up, direction, position, Arma's world) as instances of a kind whose shapes are the
    model's frame with z negated (and x too for a `mirrored` kind): A (n, 3, 3, det > 0, column vectors) and the
    translation (n, 3), both in the level's frame."""
    ms = np.asarray(ms, np.float64)
    a = np.transpose(ms[:, :3, :], (0, 2, 1)) * F[None, :, None] * F[None, None, :]
    if mirrored:
        a = a * G[None, None, :]
    return a, ms[:, 3, :] * F


def kind_shape(v: np.ndarray, t: np.ndarray, mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    """A model's faces (binarised frame, wound as stored) in its kind's frame: z negated (x too when mirrored), the
    faces turned back where one mirror turned them."""
    v = np.asarray(v, np.float32) * F.astype(np.float32)
    if mirrored:
        return v * G.astype(np.float32), np.asarray(t)
    return v, np.asarray(t)[:, ::-1]


def _quaternions(r: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3), column vectors, as unit quaternions x y z w."""
    n = len(r)
    q = np.zeros((n, 4))
    tr = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
    case = np.stack([tr, r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]], 1).argmax(1)
    for c in range(4):
        s = case == c
        if not s.any():
            continue
        x = r[s]
        if c == 0:
            k = np.sqrt(np.maximum(tr[s] + 1.0, 1e-12)) * 2
            q[s] = np.stack([(x[:, 2, 1] - x[:, 1, 2]) / k, (x[:, 0, 2] - x[:, 2, 0]) / k,
                             (x[:, 1, 0] - x[:, 0, 1]) / k, 0.25 * k], 1)
        elif c == 1:
            k = np.sqrt(np.maximum(1.0 + x[:, 0, 0] - x[:, 1, 1] - x[:, 2, 2], 1e-12)) * 2
            q[s] = np.stack([0.25 * k, (x[:, 0, 1] + x[:, 1, 0]) / k, (x[:, 0, 2] + x[:, 2, 0]) / k,
                             (x[:, 2, 1] - x[:, 1, 2]) / k], 1)
        elif c == 2:
            k = np.sqrt(np.maximum(1.0 + x[:, 1, 1] - x[:, 0, 0] - x[:, 2, 2], 1e-12)) * 2
            q[s] = np.stack([(x[:, 0, 1] + x[:, 1, 0]) / k, 0.25 * k, (x[:, 1, 2] + x[:, 2, 1]) / k,
                             (x[:, 0, 2] - x[:, 2, 0]) / k], 1)
        else:
            k = np.sqrt(np.maximum(1.0 + x[:, 2, 2] - x[:, 0, 0] - x[:, 1, 1], 1e-12)) * 2
            q[s] = np.stack([(x[:, 0, 2] + x[:, 2, 0]) / k, (x[:, 1, 2] + x[:, 2, 1]) / k, 0.25 * k,
                             (x[:, 1, 0] - x[:, 0, 1]) / k], 1)
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def nearest_trs(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each A (n, 3, 3, det > 0): the nearest rotation as a quaternion, the size along the model's axes, and
    whether rotation times size gives A exactly (to 1e-4 of its size; a placement leaning with the ground is sheared
    and is written as its rows)."""
    u, _s, vt = np.linalg.svd(a)
    r = u @ vt
    bad = np.linalg.det(r) < 0
    if bad.any():
        u[bad, :, -1] *= -1
        r = u @ vt
    s = np.einsum("nji,nji->ni", r, a)
    s = np.where(np.abs(s) > 1e-9, s, 1e-9)
    err = np.abs(r * s[:, None, :] - a).max((1, 2))
    return _quaternions(r), s, err <= 1e-4 * np.maximum(np.abs(a).max((1, 2)), 1e-9)


def kind_distances(size: float, shapes: int) -> list[float]:
    """Where each shape but the last hands over to the next (level metres at LOD_FOCAL_PX), for a model `size`
    metres across."""
    return [round(float(size * LOD_FOCAL_PX / SWITCH_PX[min(i, len(SWITCH_PX) - 1)]), 2) for i in range(shapes - 1)]


def placements(wrp, keep: np.ndarray, boxes: dict) -> list[Placed]:
    objs = wrp.objects[keep]
    out = []
    ms = objs["m"].reshape(-1, 4, 3).astype(np.float64)
    for mi, m in zip(objs["model"].tolist(), ms):
        lo, hi = boxes[int(mi)]
        scale = abs(np.linalg.det(m[:3])) ** (1 / 3)
        out.append(Placed(int(mi), m, float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) * scale))
    return out


class _Bin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, b: bytes, target: int | None) -> int:
        self.data.extend(b"\0" * ((-len(self.data)) % 4))
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(b)}
        if target:
            v["target"] = target
        self.data.extend(b)
        self.views.append(v)
        return len(self.views) - 1

    def acc(self, arr: np.ndarray, kind: str, comp: int, *, normalized: bool = False, minmax: bool = False,
            target: int = 34962) -> int:
        a = {"bufferView": self.view(np.ascontiguousarray(arr).tobytes(), target), "componentType": comp,
             "count": len(arr), "type": kind}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        self.accessors.append(a)
        return len(self.accessors) - 1

    def indices(self, t: np.ndarray, nverts: int) -> int:
        dt = np.uint16 if nverts < 65536 else np.uint32
        return self.acc(np.ascontiguousarray(t.reshape(-1), dt), "SCALAR", 5123 if dt == np.uint16 else 5125,
                        target=34963)


def _srgb_u8(col) -> np.ndarray:
    return np.array([int(round(min(1.0, max(0.0, float(x))) * 255)) for x in col[:4]] + [255] * (4 - len(col[:4])),
                    np.uint8)


def write_level_glb(path: Path, positions: np.ndarray, uvs: np.ndarray, parts: list, objects: list[Placed],
                    models: ObjectModels | None, looks: Looks | None, extras: dict, log=print,
                    instanced: bool = True) -> dict:
    """The level file: the base parts (ground with its colour map, water, roads: `heat3d_gamefiles.glb.Part`s over
    `positions`), then the placed models: with `instanced` each model once in its chain of the game's levels as an
    instanced kind (`EXT_mesh_gpu_instancing`, `props:<model>` or `plants:<model>`, `extras.lods`,
    `extras.lodDistances`), every placement an instance; else each model's mesh once at its planned level and a node
    per placement. Returns counts."""
    from heat3d_gamefiles.glb import compute_normals

    from .looks import encode

    b = _Bin()
    nodes: list[dict] = []
    meshes: list[dict] = []
    gl_mats: list[dict] = []
    extra_images: list[tuple[bytes, str]] = []
    # base parts
    for part in parts:
        f = np.asarray(part.faces, np.int64)
        if not len(f):
            continue
        used, inv = np.unique(f.reshape(-1), return_inverse=True)
        pv = positions[used].astype(np.float32)
        attrs = {"POSITION": b.acc(pv, "VEC3", 5126, minmax=True)}
        nrm = compute_normals(pv.astype(np.float64), inv.reshape(-1, 3)).astype(np.float32)
        attrs["NORMAL"] = b.acc(nrm, "VEC3", 5126)
        col = part.colour or (0.5, 0.5, 0.5)
        if part.texture is not None:
            col = part.texture.reshape(-1, part.texture.shape[2])[:, :3].mean(0) / 255
        c = np.tile(_srgb_u8(col), (len(pv), 1))
        attrs["COLOR_0"] = b.acc(c, "VEC4", 5121, normalized=True)
        mat: dict = {"name": part.name, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                  "metallicFactor": 0.0, "roughnessFactor": 1.0}}
        if part.texture is not None:
            attrs["TEXCOORD_0"] = b.acc(np.ascontiguousarray(uvs[used], np.float32), "VEC2", 5126)
            img = part.texture if part.texture.shape[2] == 4 else np.dstack(
                [part.texture, np.full(part.texture.shape[:2], 255, np.uint8)])
            extra_images.append(encode(img, False, 90))
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": -len(extra_images)}  # fixed below
        gl_mats.append(mat)
        meshes.append({"primitives": [{"attributes": attrs, "indices": b.indices(inv.reshape(-1, 3), len(pv)),
                                       "material": len(gl_mats) - 1, "mode": 4}]})
        nodes.append({"name": part.name, "mesh": len(meshes) - 1})
    # placed models
    counts = {"placed": 0, "models": 0, "triangles": 0}
    images = None
    if objects and models is not None and looks is not None and instanced:
        images = Images(looks, IMAGE_SIDE, map_side=MAP_SIDE)
        base_mat = len(gl_mats)
        _write_kinds(b, nodes, meshes, objects, models, images, base_mat, counts, log)
        if len(images.textures) > MANY_TEXTURES:
            images.side = IMAGE_SIDE // 2
        gl_mats += images.materials
    elif objects and models is not None and looks is not None:
        distinct = {p.model for p in objects}
        side = IMAGE_SIDE
        images = Images(looks, side, map_side=MAP_SIDE)
        mesh_of: dict[tuple[int, bool], int] = {}
        base_mat = len(gl_mats)
        for n, p in enumerate(objects):
            mirrored = np.linalg.det(p.m[:3]) < 0  # the level's frame turns the model over; a mirrored one twice
            key = (p.model, bool(mirrored))
            if key not in mesh_of:
                me = models.mesh(p.model, p.size)
                if me is None:
                    mesh_of[key] = -1
                else:
                    t = me.t if mirrored else me.t[:, ::-1]
                    prims = []
                    for lk in np.unique(me.look):
                        sel = t[me.look == lk]
                        used, inv = np.unique(sel.reshape(-1), return_inverse=True)
                        pv = me.v[used]
                        attrs = {"POSITION": b.acc(pv, "VEC3", 5126, minmax=True),
                                 "COLOR_0": b.acc(me.c[used], "VEC4", 5121, normalized=True)}
                        prim: dict = {"attributes": attrs, "indices": b.indices(inv.reshape(-1, 3), len(pv)), "mode": 4}
                        if lk >= 0:
                            mi_ = images.material(int(lk), float(len(sel)))
                            if "baseColorTexture" in images.materials[mi_]["pbrMetallicRoughness"]:
                                attrs["TEXCOORD_0"] = b.acc(me.uv[used], "VEC2", 5126)
                            prim["material"] = base_mat + mi_
                        prims.append(prim)
                    meshes.append({"name": models.paths[p.model].rsplit("\\", 1)[-1][:64], "primitives": prims})
                    mesh_of[key] = len(meshes) - 1
                    counts["models"] += 1
                    if counts["models"] % 200 == 0 and log:
                        log(f"  {counts['models']:,} of {len(distinct):,} models read")
            k = mesh_of[key]
            if k < 0:
                continue
            nodes.append({"name": f"structure:{models.paths[p.model].rsplit(chr(92), 1)[-1].removesuffix('.p3d')}",
                          "mesh": k, "matrix": node_matrix(p.m)})
            counts["placed"] += 1
            counts["triangles"] += sum(b.accessors[q["indices"]]["count"] // 3 for q in meshes[k]["primitives"])
        if len(images.textures) > MANY_TEXTURES:
            images.side = IMAGE_SIDE // 2
        gl_mats += images.materials
    gltf: dict = {"asset": {"version": "2.0", "generator": extras.get("source", ""), "extras": extras}, "scene": 0,
                  "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
                  "materials": gl_mats}
    if any("extensions" in n for n in nodes):
        # Not required: a reader without it still shows each kind's finest shape once.
        gltf["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]
    enc = list(extra_images)
    if images is not None:
        obj = images.finish(IMAGE_BUDGET, MAP_BUDGET)
        enc += obj
    if enc:
        gltf["images"] = [{"bufferView": b.view(data, None), "mimeType": mime} for data, mime in enc]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},
                            {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        tex = [{"source": i, "sampler": 1 if i < len(extra_images) else 0} for i in range(len(enc))]
        gltf["textures"] = tex
        for m in gl_mats[:len(gl_mats) - (len(images.materials) if images is not None else 0)]:
            t = m["pbrMetallicRoughness"].get("baseColorTexture")
            if t and t["index"] < 0:
                t["index"] = -t["index"] - 1
        if images is not None:
            for m in images.materials:
                pbr = m["pbrMetallicRoughness"]
                for t in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), m.get("normalTexture"),
                          m.get("occlusionTexture")):
                    if t:
                        t["index"] += len(extra_images)
    gltf["buffers"] = [{"byteLength": len(b.data)}]
    gltf["bufferViews"] = b.views
    gltf["accessors"] = b.accessors
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    body = bytes(b.data) + b"\0" * ((-len(b.data)) % 4)
    total = 12 + 8 + len(js) + 8 + len(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".glb.part")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(body), 0x004E4942) + body)
    tmp.replace(path)
    counts["images"] = len(enc)
    counts["image bytes"] = sum(len(d) for d, _m in enc)
    counts["bytes"] = total
    counts["texture failures"] = len(looks.failed) if looks is not None else 0
    return counts


def _write_kinds(b: _Bin, nodes: list, meshes: list, objects: list[Placed], models: ObjectModels, images,
                 base_mat: int, counts: dict, log) -> None:
    """The placed models as instanced kinds: per model and handedness one node over its finest shape, its coarser
    shapes' meshes in `extras.lods`, each placement an instance (translation, rotation, scale; `_ROW0`..`_ROW2` the
    exact rows where those do not say it)."""
    groups: dict[tuple[int, bool], list[Placed]] = {}
    for p in objects:
        groups.setdefault((p.model, bool(np.linalg.det(p.m[:3]) < 0)), []).append(p)
    counts.update(kinds=0, trianglesFinest=0, trianglesCoarsest=0, shapes=0, models=len({m for m, _ in groups}))
    done = 0
    for (mi, mirrored), placed in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        chain = models.chain(mi)
        done += 1
        if log and done % 200 == 0:
            log(f"  {done:,} of {len(groups):,} kinds read")
        if not chain:
            continue
        ids, tris = [], []
        for si, me in enumerate(chain):
            v, t = kind_shape(me.v, me.t, mirrored)
            prims = []
            for lk in np.unique(me.look):
                sel = t[me.look == lk]
                used, inv = np.unique(sel.reshape(-1), return_inverse=True)
                pv = np.ascontiguousarray(v[used], np.float32)
                attrs = {"POSITION": b.acc(pv, "VEC3", 5126, minmax=True),
                         "COLOR_0": b.acc(me.c[used], "VEC4", 5121, normalized=True)}
                prim: dict = {"attributes": attrs, "indices": b.indices(inv.reshape(-1, 3), len(pv)), "mode": 4}
                if lk >= 0:
                    mi_ = images.material(int(lk), float(len(sel) * len(placed)), maps=si == 0)
                    if "baseColorTexture" in images.materials[mi_]["pbrMetallicRoughness"]:
                        attrs["TEXCOORD_0"] = b.acc(np.ascontiguousarray(me.uv[used], np.float32), "VEC2", 5126)
                    prim["material"] = base_mat + mi_
                prims.append(prim)
            name = models.paths[mi].rsplit("\\", 1)[-1].removesuffix(".p3d")[:64]
            meshes.append({"name": name if si == 0 else f"{name} lod{si}", "primitives": prims})
            ids.append(len(meshes) - 1)
            tris.append(int(len(me.t)))
        ms = np.stack([p.m for p in placed])
        a, tt = kind_placements(ms, mirrored)
        q, sc, exact = nearest_trs(a)
        attrs = {"TRANSLATION": b.acc(tt.astype(np.float32), "VEC3", 5126, minmax=True, target=0),
                 "ROTATION": b.acc(q.astype(np.float32), "VEC4", 5126, target=0),
                 "SCALE": b.acc(sc.astype(np.float32), "VEC3", 5126, target=0)}
        if not exact.all():
            rows = np.concatenate([a, tt[:, :, None]], 2).astype(np.float32)
            for r in range(3):
                attrs[f"_ROW{r}"] = b.acc(np.ascontiguousarray(rows[:, r, :]), "VEC4", 5126, target=0)
        v0 = kind_shape(chain[0].v, chain[0].t, mirrored)[0].astype(np.float64)
        top = float(np.max(v0 @ a[:, 1, :].T)) if len(v0) else 0.0
        lo, hi = v0.min(0), v0.max(0)
        veg = models.vegetation(mi)
        name = models.paths[mi].rsplit("\\", 1)[-1].removesuffix(".p3d")
        label = f"{'plants' if veg else 'props'}:{name}" + (" mirrored" if mirrored else "")
        ex = {"kind": name, "family": "trees" if veg else "buildings", "lods": ids[1:],
              "levels": [f"lod{i}" for i in range(len(ids))], "triangles": tris, "count": len(placed),
              "height": round(max(top, 0.0), 3)}
        if len(ids) > 1:
            ex["lodDistances"] = kind_distances(float(np.linalg.norm(hi - lo)), len(ids))
        if not veg:
            ex["drawAs"] = "structure"
        nodes.append({"name": label, "mesh": ids[0], "extensions": {"EXT_mesh_gpu_instancing": {"attributes": attrs}},
                      "extras": ex})
        counts["kinds"] += 1
        counts["placed"] += len(placed)
        counts["shapes"] += len(ids)
        counts["trianglesFinest"] += tris[0] * len(placed)
        counts["trianglesCoarsest"] += tris[-1] * len(placed)
        counts["triangles"] += tris[0] * len(placed)
