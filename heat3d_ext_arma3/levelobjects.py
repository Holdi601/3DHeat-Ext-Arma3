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
                    models: ObjectModels | None, looks: Looks | None, extras: dict, log=print) -> dict:
    """The level file: the base parts (ground with its colour map, water, roads: `heat3d_gamefiles.glb.Part`s over
    `positions`), then each placed model's mesh once and a node per placement. Returns counts."""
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
    if objects and models is not None and looks is not None:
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
