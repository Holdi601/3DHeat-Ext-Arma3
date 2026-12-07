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

With `map_side` the materials also carry the super shader's maps where they lie on the base colour's UVs (stage
texgen: the first UV set, untransformed): `normalTexture` from `_nohq` (x in alpha or red, y in green, +Y up as glTF,
z rebuilt), `metallicRoughnessTexture` from `_smdi` (roughness and metal from specular and gloss, `smdi_to_rm`) with
the `_as` ambient shadow in red (then also `occlusionTexture`); JPEG q 90, at most `map_side` a side, the largest
halved until they fit their own budget. A procedural `smdi` colour gives the roughness and metallic factors.
Multimaterial layers carry no maps.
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
    nohq: str = ""  # the material's normal map (`_nohq.paa`) on the base colour's UVs, "" none
    smdi: str = ""  # its specular/gloss map (`_smdi.paa`, or a procedural colour), "" none
    ao: str = ""  # its ambient shadow map (`_as.paa`), "" none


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
        maps = self.map_stages(material) if layer < 0 and material is not None and not self.is_multi(material) else {}
        self.looks.append(Look(t, mname, tuple(float(x) for x in col), alpha, kind, has_image, **maps))
        self._ids[k] = len(self.looks) - 1
        return len(self.looks) - 1

    # ---- the material's normal, specular/gloss and ambient shadow stages ----
    def same_uv(self, material, k: int) -> bool:
        """Whether stage `k` reads the first UV set untransformed (as the base colour does)."""
        gens = getattr(material, "texgens", None) or []
        sg = getattr(material, "stage_gen", None) or []
        if not (k < len(sg) and 0 <= sg[k] < len(gens)):
            return True
        src, m = gens[sg[k]]
        return src == 1 and all(abs(m[i] - e) < 1e-4 for i, e in ((0, 1), (1, 0), (3, 0), (4, 1), (9, 0), (10, 0)))

    def map_stages(self, material) -> dict:
        """The super shader's maps of a material that lie on the base colour's UVs: `nohq` (normal), `smdi`
        (specular in green, gloss in blue; a texture or a procedural colour) and `ao` (ambient shadow, green)."""
        out: dict[str, str] = {}
        for k, st in enumerate(getattr(material, "stages", None) or []):
            s = st.strip().lower()
            if not s or not self.same_uv(material, k):
                continue
            proc = s.startswith("#")
            tag = s.rstrip(")").rsplit(",", 1)[-1] if proc else ""
            if s.endswith("_nohq.paa") and "nohq" not in out:
                out["nohq"] = _paa_path(s)
            elif (s.endswith("_smdi.paa") or tag == "smdi") and "smdi" not in out:
                out["smdi"] = s if proc else _paa_path(s)
            elif s.endswith("_as.paa") and "ao" not in out:
                out["ao"] = _paa_path(s)
        for k in ("nohq", "ao", "smdi"):
            if k in out and not out[k].startswith("#") and hasattr(self.fs, "index") and out[k] not in self.fs.index:
                del out[k]
        return out

    def map_image(self, path: str, side: int) -> np.ndarray | None:
        """A map texture (normal, specular/gloss, ambient shadow) as stored, RGBA at most `side` a side, or None."""
        k = ("map", path, side)
        if k not in self._img:
            img = None
            try:
                img = read_paa(self.fs.read(path), side)
            except Exception as exc:  # noqa: BLE001 - a map that does not read is left out, the colour stays
                self.failed[path] = f"{type(exc).__name__}: {exc}"
            if len(self._img) > 96:
                self._img.pop(next(iter(self._img)))
            self._img[k] = img
        return self._img[k]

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


def normal_rgb(img: np.ndarray) -> np.ndarray:
    """A `_nohq` texture (RGBA as decoded) as a glTF normal map (h, w, 3) uint8. The game stores x in alpha and y in
    green (DXT5, red empty) or x in red; y is +Y up as glTF has it (checked on the game's maps: their normals are
    curl-free with green as stored); z is rebuilt."""
    r = img[..., 0].astype(np.int16)
    xa = int(r.max()) - int(r.min()) <= 4 and abs(float(r.mean()) - 128) > 32
    x = (img[..., 3] if xa else img[..., 0]).astype(np.float32) / 127.5 - 1
    y = img[..., 1].astype(np.float32) / 127.5 - 1
    q = x * x + y * y
    big = q > 1
    if big.any():
        k = 1 / np.sqrt(q[big])
        x[big] *= k
        y[big] *= k
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    return np.clip(np.round((np.stack([x, y, z], -1) + 1) * 127.5), 0, 255).astype(np.uint8)


def smdi_to_rm(spec, gloss):
    """Arma's specular (green) and gloss (blue) as glTF roughness and metalness, 0..1: a part the game draws with
    little specular stays rough however glossy (roughness = 1 - gloss * min(1, sqrt(specular / 0.2))), only strong
    specular reads as metal (metallic = (specular - 0.5) / 0.4, clamped)."""
    spec = np.asarray(spec, np.float32)
    gloss = np.asarray(gloss, np.float32)
    rough = np.clip(1 - gloss * np.clip(np.sqrt(np.maximum(spec, 0) / 0.2), 0, 1), 0.05, 1)
    metal = np.clip((spec - 0.5) / 0.4, 0, 1)
    return rough, metal


def smdi_const(path: str) -> tuple | None:
    """A procedural `#(argb,8,8,3)color(r,g,b,a,smdi)`: (specular, gloss), or None."""
    m = _PROC.match(path.strip().lower())
    if not m:
        return None
    try:
        parts = [float(x) for x in m.group(2).split(",")[:3]]
        return (parts[1], parts[2])
    except (ValueError, IndexError):
        return None


def mr_rgb(smdi: np.ndarray | None, ao: np.ndarray | None, const: tuple | None) -> np.ndarray:
    """The glTF metal/roughness image: red the ambient shadow (its green; 255 none), green roughness, blue metal."""
    from PIL import Image

    shapes = [x.shape[:2] for x in (smdi, ao) if x is not None]
    h, w = max(shapes, key=lambda s: s[0] * s[1]) if shapes else (4, 4)

    def fit(x):
        if x.shape[:2] == (h, w):
            return x
        return np.asarray(Image.fromarray(np.ascontiguousarray(x[..., :3])).resize((w, h), Image.BILINEAR))

    if smdi is not None:
        s = fit(smdi).astype(np.float32) / 255
        rough, metal = smdi_to_rm(s[..., 1], s[..., 2])
    else:
        sp, gl = const if const else (0.0, 0.1)
        rough, metal = (np.full((h, w), v, np.float32) for v in smdi_to_rm(sp, gl))
    red = fit(ao)[..., 1] if ao is not None else np.full((h, w), 255, np.uint8)
    return np.stack([red, np.round(rough * 255).astype(np.uint8), np.round(metal * 255).astype(np.uint8)], -1)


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

    def __init__(self, looks: Looks, side: int = 1024, mask_side: int | None = None, map_side: int = 0) -> None:
        self.looks = looks
        self.side = side
        self.mask_side = mask_side or side
        self.map_side = map_side  # normal and metal/roughness images at most this a side (0: none written)
        self.maps: list[tuple] = []  # ("normal", path) or ("mr", smdi path, ambient shadow path, constants)
        self._mapi: dict[tuple, int] = {}
        self._refs: list[tuple[dict, int]] = []  # texture references to map images, numbered in `finish`
        self.materials: list[dict] = []
        self._mat: dict[tuple, int] = {}  # (look, with maps) -> material
        self._tex: dict[str, int] = {}  # texture path -> image number
        self.textures: list[str] = []
        self.area: dict[str, float] = {}
        self.encoded: list[tuple[bytes, str]] = []

    def material(self, n: int, area: float = 0.0, maps: bool = True) -> int:
        """The glTF material of look `n`; `maps` False leaves its normal and metal/roughness images out (the far
        levels of detail draw with vertex normals and the material's factors)."""
        lk = self.looks.looks[n]
        mk = (n, bool(maps and self.map_side and (lk.nohq or lk.smdi or lk.ao)))
        if mk in self._mat:
            if lk.image and lk.texture in self.area:
                self.area[lk.texture] += area
            return self._mat[mk]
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
        if lk.smdi.startswith("#"):
            c = smdi_const(lk.smdi)
            if c:
                rough, metal = smdi_to_rm(*c)
                m["pbrMetallicRoughness"].update(roughnessFactor=round(float(rough), 4), metallicFactor=round(float(metal), 4))
        if tex is not None and mk[1]:
            self._add_maps(m, lk)
        self.materials.append(m)
        self._mat[mk] = len(self.materials) - 1
        return self._mat[mk]

    def _map(self, key: tuple) -> int:
        if key not in self._mapi:
            self._mapi[key] = len(self.maps)
            self.maps.append(key)
        return self._mapi[key]

    def _ref(self, key: tuple, **extra) -> dict:
        ref = {"index": 0, **extra}
        self._refs.append((ref, self._map(key)))
        return ref

    def _add_maps(self, m: dict, lk: Look) -> None:
        """The look's normal map and its metal/roughness image (ambient shadow in red, also the occlusion)."""
        ok = lambda p: bool(p) and not p.startswith("#") and self.looks.map_image(p, 16) is not None  # noqa: E731
        if ok(lk.nohq):
            m["normalTexture"] = self._ref(("normal", lk.nohq), texCoord=0, scale=1.0)
        smdi = lk.smdi if ok(lk.smdi) else ""
        ao = lk.ao if ok(lk.ao) else ""
        if smdi or ao:
            const = smdi_const(lk.smdi) if lk.smdi.startswith("#") else None
            key = ("mr", smdi, ao, const)
            pbr = m["pbrMetallicRoughness"]
            pbr["metallicRoughnessTexture"] = self._ref(key)
            pbr["roughnessFactor"], pbr["metallicFactor"] = 1.0, 1.0
            if ao:
                m["occlusionTexture"] = self._ref(key)

    def _alpha_of(self, path: str) -> bool:
        return any(m.get("alphaMode") in ("MASK", "BLEND") and
                   m["pbrMetallicRoughness"].get("baseColorTexture", {}).get("index") == self._tex[path]
                   for m in self.materials)

    def finish(self, budget: int | None = None, map_budget: int | None = None) -> list[tuple[bytes, str]]:
        """The images in order, encoded (base colours, then the normal and metal/roughness maps); with `budget`
        (bytes) the least-covering textures are halved until they fit, with `map_budget` the largest maps."""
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
        out += self._finish_maps(map_budget, len(out))
        self.encoded = out
        return out

    def _finish_maps(self, budget: int | None, first: int) -> list[tuple[bytes, str]]:
        """The normal and metal/roughness images (JPEG q 90), halved from the largest until they fit `budget`; the
        materials' references to them numbered after the `first` base colour images."""
        if not self.maps:
            return []
        sides = [self.map_side] * len(self.maps)

        def enc(k: int) -> tuple[bytes, str]:
            key = self.maps[k]
            if key[0] == "normal":
                img = self.looks.map_image(key[1], sides[k])
                rgb = normal_rgb(img) if img is not None else np.full((4, 4, 3), (128, 128, 255), np.uint8)
            else:
                smdi = self.looks.map_image(key[1], sides[k]) if key[1] else None
                ao = self.looks.map_image(key[2], sides[k]) if key[2] else None
                rgb = mr_rgb(smdi, ao, key[3])
            sides[k] = max(rgb.shape[:2])
            return encode(rgb, False, 90)

        out = [enc(k) for k in range(len(self.maps))]
        if budget:
            total = sum(len(b) for b, _m in out)
            for _ in range(64):
                if total <= budget:
                    break
                cand = [k for k in range(len(out)) if sides[k] > 32]
                if not cand:
                    break
                k = max(cand, key=lambda i: len(out[i][0]))
                sides[k] //= 2
                total -= len(out[k][0])
                out[k] = enc(k)
                total += len(out[k][0])
        for ref, j in self._refs:
            ref["index"] = first + j
        return out
