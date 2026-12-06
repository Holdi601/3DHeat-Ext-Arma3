"""
What a model's faces look like: per section its texture (the base colour, `_co`/`_ca` `.paa`, or a procedural
`#(argb,8,8,3)color(r,g,b,a)`) and its material (`.rvmat`, as the binarised model keeps it), as glTF materials with
their images, for the model pack and the levels.

* `Looks.key(texture, material)` gives a look a number (the same texture and material: the same number);
* `Looks.colour(n)` is its plain colour (the texture's `AVGC` average, a procedural texture's colour, else the
  material's diffuse colour) - what COLOR_0 carries;
* how it is drawn: glass (`BLEND`, kind `glass`) when the texture or material is a glass one or a procedural colour
  is partly see-through; alpha tested (`MASK`, cutoff 0.5) for a texture with alpha (`_ca`) whose image uses it -
  nets, grilles, foliage, decals with holes; the class's own camouflage textures are kind `paint`;
* `Looks.image(n, side)` decodes the texture at its first stored level no larger than `side` (`paa.read_paa`); a
  texture that is missing or does not read is logged and counted (`failed`), and the look keeps its colour only.

`Images` gathers a file's images: each texture once (shared by all levels of detail), JPEG (quality 85) when it is
opaque, PNG when its alpha is used, shrunk (halved, from the texture's own smaller levels) until the file's images
fit their budget, the textures covering least of the model first.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import numpy as np

from .paa import PaaError, average_colour, read_paa

_PROC = re.compile(r"#\((\w+),\d+,\d+,\d+\)color\(([^)]*)\)", re.I)
GLASS = re.compile(r"glass|sklo|skla|okno|window|canopy|kabina_ca", re.I)
LIGHT = re.compile(r"\\lights?\\|_light|svetlo|reflector|beacon", re.I)


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


@dataclass
class Look:
    texture: str  # the .paa path ("" none; a procedural texture is a colour)
    material: str  # the .rvmat path ("" none)
    colour: tuple  # r, g, b, a in 0..1 (sRGB as stored)
    alpha: str  # OPAQUE, MASK, BLEND
    kind: str  # "" or paint, glass, light, track, decal
    image: bool  # a texture to decode


def _paa_path(tex: str) -> str:
    t = tex.strip().lstrip("\\").lower()
    if t and not t.endswith(".paa") and "." in t.rsplit("\\", 1)[-1]:
        t = t.rsplit(".", 1)[0] + ".paa"  # .tga / .png sources are binarised to .paa
    return t


class Looks:
    def __init__(self, fs, log=None) -> None:
        self.fs = fs
        self.log = log
        self.looks: list[Look] = []
        self._ids: dict[tuple, int] = {}
        self._avg: dict[str, tuple | None] = {}
        self._img: dict[tuple, np.ndarray | None] = {}
        self._alpha_used: dict[str, bool] = {}
        self.failed: dict[str, str] = {}

    # ---- plain colours (also what the old model packs used) ----
    def __call__(self, tex: str) -> tuple | None:
        t = (tex or "").strip().lower()
        if not t:
            return None
        m = _PROC.match(t)
        if m:
            parts = [p.strip() for p in m.group(2).split(",")]
            try:
                r, g, b = (float(parts[i]) for i in range(3))
                a = float(parts[3]) if len(parts) > 3 else 1.0
                return (r, g, b, a)
            except (ValueError, IndexError):
                return None
        p = _paa_path(t)
        if p not in self._avg:
            self._avg[p] = average_colour(self._head(p)) if p else None
        return self._avg[p]

    def _head(self, path: str) -> bytes:
        found = self.fs.index.get(path)
        if found is None:
            return b""
        pbo, key = found
        e = pbo.entries[key]
        if e.packed or e.encrypted:
            try:
                return pbo.read(key)[:512]
            except Exception:  # noqa: BLE001 - a colour is a nicety
                return b""
        with pbo.path.open("rb") as fh:
            fh.seek(e.offset)
            return fh.read(min(512, e.size))

    # ---- looks ----
    def key(self, tex: str, material=None, paint: bool = False, layer: int = -1) -> int:
        """The look of a section: its texture path and its material (an `odol.Material` or None). A section with no
        texture of its own takes its material's first stage when that is a colour texture (`_co`, `_ca`)."""
        t = (tex or "").strip().lower()
        mname = (getattr(material, "name", "") or "").strip().lstrip("\\").lower()
        if not t and layer < 0 and material is not None and getattr(material, "stages", None):
            s0 = material.stages[0].strip().lower()
            if re.search(r"_c[oa]\.paa$|_co\)$|,co\)$", s0):
                t = s0
        k = (t, mname, paint)
        if k in self._ids:
            return self._ids[k]
        col = self(t)
        has_image = False
        if t and not t.startswith("#"):
            p = _paa_path(t)
            has_image = p in self.fs.index if hasattr(self.fs, "index") else False
            if not has_image:
                self.failed.setdefault(p, "not in the install")
            t = p
        if col is None and material is not None:
            d = tuple(getattr(material, "diffuse", (0.5, 0.5, 0.5, 1.0)))
            col = d if d[:3] != (1.0, 1.0, 1.0) else None
        if col is None:
            col = (0.45, 0.45, 0.42, 1.0)
        both = f"{t} {mname}"
        kind = "paint" if paint else ""
        alpha = "OPAQUE"
        if t.startswith("#"):
            if 0.05 <= col[3] < 0.99:
                alpha, kind = "BLEND", "glass"
        elif GLASS.search(both) and (t.endswith("_ca.paa") or "glass" in mname):
            alpha, kind = "BLEND", "glass"
        elif t.endswith("_ca.paa"):
            alpha = "MASK"
        if not kind and LIGHT.search(both):
            kind = "light"
        self.looks.append(Look(t, mname, tuple(float(x) for x in col), alpha, kind, has_image))
        self._ids[k] = len(self.looks) - 1
        return len(self.looks) - 1

    # ---- materials whose colour is in their stages ----
    @staticmethod
    def is_multi(material) -> bool:
        """A multimaterial (four layers blended by a mask): stages 0-3 the layers, stage 4 the mask."""
        st = getattr(material, "stages", None) or []
        return len(st) >= 5 and ("_mask" in st[4].lower() or st[4].lower().rstrip(")").endswith(",mask"))

    def stage_uv(self, material, k: int, uv0: np.ndarray, uv1: np.ndarray | None) -> np.ndarray:
        """UVs (..., 2) for stage `k`: its TexGen's source (the first or second UV set) and transform."""
        gens = getattr(material, "texgens", None) or []
        sg = getattr(material, "stage_gen", None) or []
        g = gens[sg[k]] if k < len(sg) and 0 <= sg[k] < len(gens) else (1, (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0))
        src, m = g
        base = uv1 if src == 5 and uv1 is not None else uv0
        u, v = base[..., 0], base[..., 1]
        return np.stack([m[0] * u + m[3] * v + m[9], m[1] * u + m[4] * v + m[10]], -1).astype(np.float32)

    def _mask_img(self, path: str) -> np.ndarray | None:
        t = path.strip().lower()
        m = _PROC.match(t)
        if m:
            try:
                vals = [float(x) for x in m.group(2).split(",")[:4]]
            except ValueError:
                return None
            return (np.array(vals[:3] + [1.0], np.float32) * 255).reshape(1, 1, 4).astype(np.uint8)
        k = ("mask", t)
        if k not in self._img:
            try:
                self._img[k] = read_paa(self.fs.read(_paa_path(t)), 256)
            except Exception as exc:  # noqa: BLE001 - no mask: the first layer everywhere
                self.failed[_paa_path(t)] = str(exc) or type(exc).__name__
                self._img[k] = None
        return self._img[k]

    def multi(self, material, uv0: np.ndarray, uv1: np.ndarray | None, paint: bool = False):
        """Per triangle of a multimaterial section ((m, 3, 2) UVs of its corners, both sets): the layer its mask
        gives most of it (black the first, red the second, green the third, blue the fourth) as a look, and its
        corners' UVs for that layer's texture (tiling). Returns (looks (m,), uv (m, 3, 2))."""
        st = material.stages
        mask = self._mask_img(st[4])
        muv = self.stage_uv(material, 4, uv0, uv1)
        m = len(uv0)
        if mask is None:
            layer = np.zeros(m, np.int64)
        else:
            h, w = mask.shape[:2]
            pts = np.concatenate([muv, muv.mean(axis=1, keepdims=True)], axis=1)  # corners and centre
            x = (np.mod(pts[..., 0], 1.0) * (w - 1)).round().astype(np.int64)
            y = (np.mod(pts[..., 1], 1.0) * (h - 1)).round().astype(np.int64)
            px = mask[y, x, :3].astype(np.float32).mean(axis=1) / 255  # (m, 3) r, g, b
            wts = np.concatenate([np.clip(1 - px.sum(axis=1, keepdims=True), 0, 1), px], axis=1)
            layer = np.argmax(wts, axis=1)
        ids = np.array([self.key(st[k], material, paint, layer=k) for k in range(4)], np.int64)
        uv = np.empty_like(uv0)
        for k in range(4):
            sel = layer == k
            if sel.any():
                uv[sel] = self.stage_uv(material, k, uv0[sel], uv1[sel] if uv1 is not None else None)
        return ids[layer], uv

    def colour(self, n: int) -> tuple:
        return self.looks[n].colour

    def image(self, n: int, side: int) -> np.ndarray | None:
        """The look's texture as RGBA (h, w, 4) uint8 at most `side` pixels a side, or None."""
        lk = self.looks[n]
        if not lk.image:
            return None
        k = (lk.texture, side)
        if k not in self._img:
            img = None
            try:
                img = read_paa(self.fs.read(lk.texture), side)
            except (PaaError, KeyError, ValueError, OSError) as exc:
                self.failed[lk.texture] = str(exc) or type(exc).__name__
                if self.log:
                    self.log(f"  texture {lk.texture}: {exc}")
            except Exception as exc:  # noqa: BLE001 - a texture that does not read leaves the colour
                self.failed[lk.texture] = f"{type(exc).__name__}: {exc}"
            if len(self._img) > 96:  # a bounded cache: levels read thousands of textures
                self._img.pop(next(iter(self._img)))
            self._img[k] = img
        return self._img[k]

    def alpha_used(self, n: int) -> bool:
        """Whether a MASK look's image really has holes (some alpha under the cutoff)."""
        lk = self.looks[n]
        if lk.texture not in self._alpha_used:
            img = self.image(n, 64)
            self._alpha_used[lk.texture] = img is not None and bool((img[:, :, 3] < 128).any())
        return self._alpha_used[lk.texture]


def encode(img: np.ndarray, alpha: bool, quality: int = 85) -> tuple[bytes, str]:
    from PIL import Image

    buf = io.BytesIO()
    if alpha:
        Image.fromarray(np.ascontiguousarray(img), "RGBA").save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png"
    Image.fromarray(np.ascontiguousarray(img[:, :, :3]), "RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue(), "image/jpeg"


class Images:
    """A glb's materials and images: `material(look)` gives the glTF material number of a look (images added once
    per texture); `finish(budget)` encodes them, shrinking the least-covering textures until the images fit."""

    def __init__(self, looks: Looks, side: int = 1024, mask_side: int | None = None) -> None:
        self.looks = looks
        self.side = side
        self.mask_side = mask_side or side
        self.materials: list[dict] = []
        self._mat: dict[int, int] = {}
        self._tex: dict[str, int] = {}  # texture path -> image number
        self.textures: list[str] = []
        self.area: dict[str, float] = {}
        self.encoded: list[tuple[bytes, str]] = []

    def material(self, n: int, area: float = 0.0) -> int:
        lk = self.looks.looks[n]
        if n in self._mat:
            if lk.image and lk.texture in self.area:
                self.area[lk.texture] += area
            return self._mat[n]
        r, g, b, a = lk.colour
        alpha = lk.alpha
        tex = None
        if lk.image and self.looks.image(n, 16) is not None:
            if alpha == "MASK" and not self.looks.alpha_used(n):
                alpha = "OPAQUE"
            if lk.texture not in self._tex:
                self._tex[lk.texture] = len(self.textures)
                self.textures.append(lk.texture)
                self.area[lk.texture] = 0.0
            self.area[lk.texture] += area
            tex = self._tex[lk.texture]
        if tex is not None:
            factor = [1.0, 1.0, 1.0, 1.0]
        else:
            factor = [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a]
            if alpha == "MASK":
                alpha = "OPAQUE"
        m: dict = {"name": (lk.texture or lk.material or "colour").rsplit("\\", 1)[-1][:64],
                   "pbrMetallicRoughness": {"baseColorFactor": [round(x, 5) for x in factor], "metallicFactor": 0.0,
                                            "roughnessFactor": 0.9}}
        if tex is not None:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex}
        if alpha == "MASK":
            m["alphaMode"], m["alphaCutoff"], m["doubleSided"] = "MASK", 0.5, True
        elif alpha == "BLEND":
            m["alphaMode"], m["doubleSided"] = "BLEND", True
        if lk.kind:
            m["extras"] = {"kind": lk.kind}
        self.materials.append(m)
        self._mat[n] = len(self.materials) - 1
        return self._mat[n]

    def _alpha_of(self, path: str) -> bool:
        return any(m.get("alphaMode") in ("MASK", "BLEND") and
                   m["pbrMetallicRoughness"].get("baseColorTexture", {}).get("index") == self._tex[path]
                   for m in self.materials)

    def finish(self, budget: int | None = None) -> list[tuple[bytes, str]]:
        """The images in order, encoded; with `budget` (bytes) the least-covering textures are halved until they fit."""
        sides = []
        for p in self.textures:
            sides.append(min(self.side, self.mask_side) if self._alpha_of(p) else self.side)
        tex_look = {lk.texture: i for i, lk in enumerate(self.looks.looks) if lk.image}

        def enc(k: int) -> tuple[bytes, str]:
            img = self.looks.image(tex_look[self.textures[k]], sides[k])
            if img is None:  # vanished between the first look and now: a grey pixel keeps the reference valid
                img = np.full((4, 4, 4), 128, np.uint8)
            sides[k] = max(img.shape[:2])  # the level the texture has, which may be under the side asked for
            return encode(img, self._alpha_of(self.textures[k]))

        out = [enc(k) for k in range(len(self.textures))]
        if budget:
            total = sum(len(b) for b, _m in out)
            tries = 0
            while total > budget and tries < 64:
                tries += 1
                cand = [k for k in range(len(out)) if sides[k] > 64]
                if not cand:
                    break
                k = max(cand, key=lambda i: len(out[i][0]) / max(1e-6, self.area.get(self.textures[i], 0.0)) ** 0.5)
                sides[k] //= 2
                total -= len(out[k][0])
                out[k] = enc(k)
                total += len(out[k][0])
        self.encoded = out
        return out
