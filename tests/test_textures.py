"""Textures and materials: the `.paa` reader, UV sets, looks, the unit files' images and the levels' placed models in
their textures - all on made-up data (no game file)."""
import json
import struct

import numpy as np
import pytest

from heat3d_ext_arma3 import cli, levelobjects, looks, odol, paa, pbo, wrp
from heat3d_ext_arma3.compress import lzss_encode
from heat3d_ext_arma3.library import ensure

from .odol_fixture import build_model, build_paa
from .test_cli import _run
from .test_formats import _object
from .test_models import _glb, _model_install


# ---- .paa ---------------------------------------------------------------------------------------------------------
def test_paa_dxt1_levels_packed_and_plain():
    data = build_paa((200, 100, 50, 255), sizes=(8, 4))
    img = paa.read_paa(data)
    assert img.shape == (8, 8, 4) and np.abs(img[..., :3].astype(int) - [200, 100, 50]).max() <= 4
    assert (img[..., 3] == 255).all()
    assert paa.read_paa(data, max_side=4).shape == (4, 4, 4)  # the first level no larger than asked
    assert paa.read_paa(data, max_side=2).shape == (4, 4, 4)  # none is: the smallest
    assert paa.read_paa(build_paa(sizes=(8,), packed=False)).shape == (8, 8, 4)
    assert paa.average_colour(data) == pytest.approx((200 / 255, 100 / 255, 50 / 255, 1.0))
    assert paa.size_of(data) == (8, 8)


def test_paa_dxt5_alpha_and_dxt1_cut_out():
    # DXT5: alpha end points 255 and 0, the first pixel index 0 (255), every other index 1 (0)
    bits = sum(1 << (3 * i) for i in range(1, 16))
    alpha = bytes([255, 0]) + bits.to_bytes(6, "little")
    colour = struct.pack("<HHI", 0xFFFF, 0xFFFF, 0)
    data = struct.pack("<HH", 0xFF05, 0) + struct.pack("<HH", 4, 4) + (16).to_bytes(3, "little") + alpha + colour
    img = paa.read_paa(data + b"\0\0\0\0")
    assert img[0, 0, 3] == 255 and (img.reshape(-1, 4)[1:, 3] == 0).all() and (img[..., :3] == 255).all()
    # DXT1 with c0 <= c1: index 3 is transparent black
    block = struct.pack("<HHI", 0, 0xFFFF, 0xFFFFFFFF)
    data = struct.pack("<HH", 0xFF01, 0) + struct.pack("<HH", 4, 4) + (8).to_bytes(3, "little") + block
    img = paa.read_paa(data + b"\0\0\0\0")
    assert (img[..., 3] == 0).all() and (img[..., :3] == 0).all()


def test_paa_argb8888_lzss_and_errors():
    raw = bytes([10, 20, 30, 40]) * 64  # stored b, g, r, a
    packed = lzss_encode(raw)
    data = struct.pack("<HH", 0x8888, 0) + struct.pack("<HH", 8, 8) + len(packed).to_bytes(3, "little") + packed
    img = paa.read_paa(data + b"\0\0\0\0")
    assert img.shape == (8, 8, 4) and tuple(img[3, 3]) == (30, 20, 10, 40)
    with pytest.raises(paa.PaaError):
        paa.read_paa(b"\x01\xff")
    with pytest.raises(paa.PaaError):  # a level that runs off the end
        paa.read_paa(struct.pack("<HH", 0xFF01, 0) + struct.pack("<HH", 64, 64) + (2048).to_bytes(3, "little") + b"\0" * 10)


# ---- UV sets --------------------------------------------------------------------------------------------------------
def test_decode_uv_spans_the_box():
    raw = struct.pack("<6h", -32767, -32767, 32767, 32767, 0, 0)
    uv = odol.decode_uv(raw, (0.0, -1.0, 2.0, 1.0), 3)
    assert uv.ravel().tolist() == pytest.approx([0.0, -1.0, 2.0, 1.0, 1.0, 0.0], abs=1e-4)
    assert odol.decode_uv(raw, (0, 0, 1, 1), 4) is None  # not one pair per vertex


def test_read_model_keeps_uv_and_stage_texgens():
    m = odol.read_model(build_model())
    lod = m.lod(m.visual()[0])
    assert lod.uv is not None and lod.uv.shape == (len(lod.vertices), 2)
    mat = lod.materials[0]
    assert mat.stages[0].endswith("body_nohq.paa") and mat.stage_gen[0] == 0 and len(mat.texgens) == 1


# ---- looks ----------------------------------------------------------------------------------------------------------
class _FS:
    def __init__(self, files):
        self.files = {k.lower(): v for k, v in files.items()}
        self.index = {k: None for k in self.files}

    def read(self, path):
        return self.files[path.lower().lstrip("\\")]


class _Mat:
    def __init__(self, name, stages, gens=(), texgens=(), diffuse=(1, 1, 1, 1)):
        self.name, self.stages, self.diffuse = name, list(stages), diffuse
        self.stage_gen, self.texgens = list(gens), list(texgens)


def test_looks_kinds_and_alpha():
    fs = _FS({"a\\body_co.paa": build_paa((90, 100, 60, 255)), "a\\net_ca.paa": build_paa((60, 70, 40, 128)),
              "a\\glass_ca.paa": build_paa((40, 40, 40, 120))})
    lk = looks.Looks(fs)
    body = lk.key("a\\body_co.paa", paint=True)
    assert lk.looks[body].kind == "paint" and lk.looks[body].alpha == "OPAQUE" and lk.looks[body].image
    assert lk.key("A\\BODY_CO.PAA", paint=True) == body  # the same look, one number
    assert lk.looks[lk.key("a\\net_ca.paa")].alpha == "MASK"
    g = lk.looks[lk.key("a\\glass_ca.paa")]
    assert g.alpha == "BLEND" and g.kind == "glass"
    tinted = lk.looks[lk.key("#(argb,8,8,3)color(0.2,0.3,0.4,0.5)")]
    assert tinted.alpha == "BLEND" and not tinted.image and tinted.colour == pytest.approx((0.2, 0.3, 0.4, 0.5))
    missing = lk.looks[lk.key("a\\gone_co.paa")]
    assert not missing.image and "a\\gone_co.paa" in lk.failed  # never a missing reference: its colour only
    # a section with no texture of its own: its material's first stage when that is a colour texture
    m = _Mat("a\\wall.rvmat", ["a\\body_co.paa", "a\\wall_nohq.paa"])
    assert lk.looks[lk.key("", m)].texture == "a\\body_co.paa"


def test_images_budget_and_mask_without_holes():
    big = build_paa((120, 130, 140, 255), sizes=(256, 128, 64), packed=False)
    fs = _FS({"a\\one_co.paa": big, "a\\two_co.paa": build_paa((10, 200, 10, 255), sizes=(256, 128, 64), packed=False),
              "a\\solid_ca.paa": build_paa((50, 50, 50, 255), sizes=(8,), packed=False)})
    lk = looks.Looks(fs)
    imgs = looks.Images(lk, 256)
    one, two = imgs.material(lk.key("a\\one_co.paa"), 100.0), imgs.material(lk.key("a\\two_co.paa"), 1.0)
    solid = imgs.material(lk.key("a\\solid_ca.paa"), 1.0)
    assert "alphaMode" not in imgs.materials[solid]  # an alpha-tested texture with no holes is drawn opaque
    assert imgs.materials[one]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    full = sum(len(d) for d, _m in imgs.finish())
    small = imgs.finish(budget=full - 1)
    assert sum(len(d) for d, _m in small) < full and all(m == "image/jpeg" for _d, m in small)
    # the texture covering least shrinks first
    from PIL import Image
    import io
    sizes = [Image.open(io.BytesIO(d)).size[0] for d, _m in small]
    assert sizes[1] < 256 and sizes[0] == 256


def test_multimaterial_faces_take_their_main_layer():
    fs = _FS({f"a\\l{k}_co.paa": build_paa((k * 60, 10, 10, 255)) for k in range(4)})
    lk = looks.Looks(fs)
    ident = (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1, 0, 0, 0)
    scaled = (4.0, 0, 0, 0, 4.0, 0, 0, 0, 1, 0, 0, 0)
    # the mask is a procedural colour: green everywhere -> the third layer; layer textures tile 4x on the first UV set
    m = _Mat("a\\house_multi.rvmat", [f"a\\l{k}_co.paa" for k in range(4)] + ["#(argb,8,8,3)color(0,1,0,1,mask)"],
             gens=[0, 0, 1, 0, 2], texgens=[(1, ident), (1, scaled), (5, ident)])
    assert lk.is_multi(m) and not lk.is_multi(_Mat("x", ["a\\l0_co.paa"]))
    uv0 = np.array([[[0.1, 0.1], [0.2, 0.1], [0.1, 0.2]]], np.float32)
    ids, uv = lk.multi(m, uv0, uv0.copy())
    assert lk.looks[int(ids[0])].texture == "a\\l2_co.paa"
    assert uv.ravel().tolist() == pytest.approx((uv0 * 4).ravel().tolist())


def test_normal_map_layouts_and_green_as_stored():
    # DXT5 normal maps keep x in alpha and y in green (red empty); z is rebuilt, +Y stays up as glTF has it
    ag = np.zeros((2, 2, 4), np.uint8)
    ag[..., 1], ag[..., 2], ag[..., 3] = 200, 255, 60
    n = looks.normal_rgb(ag).astype(np.float32) / 127.5 - 1
    assert n[0, 0, 0] == pytest.approx(60 / 127.5 - 1, abs=0.01) and n[0, 0, 1] == pytest.approx(200 / 127.5 - 1, abs=0.01)
    assert np.sqrt((n ** 2).sum(-1)) == pytest.approx(np.ones((2, 2)), abs=0.02)
    rg = np.zeros((2, 2, 4), np.uint8)
    rg[...] = (128, 100, 240, 255)  # x in red
    n = looks.normal_rgb(rg).astype(np.float32) / 127.5 - 1
    assert n[0, 0, 0] == pytest.approx(0.0, abs=0.01) and n[0, 0, 1] < -0.2 and n[0, 0, 2] > 0.9
    flat = looks.normal_rgb(np.full((1, 1, 4), (0, 128, 255, 128), np.uint8))
    assert flat[0, 0].tolist() == pytest.approx([128, 128, 255], abs=1)


def test_smdi_to_roughness_metal_and_ambient_shadow():
    rough, metal = looks.smdi_to_rm(np.array([0.0, 0.2, 0.9]), np.array([1.0, 1.0, 0.5]))
    assert rough.tolist() == pytest.approx([1.0, 0.05, 0.5]) and metal.tolist() == pytest.approx([0.0, 0.0, 1.0])
    smdi = np.zeros((2, 2, 4), np.uint8)
    smdi[..., 1], smdi[..., 2] = 255, 128
    ao = np.zeros((4, 4, 4), np.uint8)
    ao[..., 1] = 77  # the ambient shadow is in green
    mr = looks.mr_rgb(smdi, ao, None)
    assert mr.shape == (4, 4, 3) and (mr[..., 0] == 77).all()  # sized to the larger, red = occlusion
    assert mr[0, 0, 2] == 255 and mr[0, 0, 1] == pytest.approx(round((1 - 128 / 255) * 255), abs=1)
    assert (looks.mr_rgb(None, None, (0.0, 1.0))[..., 0] == 255).all()  # no ambient shadow: red full
    assert looks.smdi_const("#(argb,8,8,3)color(1,0.2,0.8,1,smdi)") == pytest.approx((0.2, 0.8))


def test_material_maps_on_the_base_uvs_only():
    ident = (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1, 0, 0, 0)
    tiled = (7.0, 0, 0, 0, 7.0, 0, 0, 0, 1, 0, 0, 0)
    fs = _FS({"a\\body_co.paa": build_paa((90, 100, 60, 255), sizes=(64, 32), packed=False),
              "a\\body_nohq.paa": build_paa((128, 100, 240, 255), sizes=(64, 32), packed=False),
              "a\\body_smdi.paa": build_paa((255, 40, 160, 255), sizes=(64, 32), packed=False),
              "a\\body_as.paa": build_paa((255, 120, 255, 255), sizes=(32,), packed=False),
              "a\\net_nohq.paa": build_paa((128, 128, 255, 255))})
    lk = looks.Looks(fs)
    body = _Mat("a\\body.rvmat", ["", "a\\body_nohq.paa", "#(argb,8,8,3)color(0.5,0.5,0.5,1,dt)", "a\\body_as.paa",
                                  "a\\body_smdi.paa"], gens=[0, 0, 0, 0, 0], texgens=[(1, ident)])
    net = _Mat("a\\net.rvmat", ["", "a\\net_nohq.paa", "#(argb,8,8,3)color(0,0.02,1,1,smdi)"], gens=[0, 1, 0],
               texgens=[(1, ident), (1, tiled)])
    a, b = lk.key("a\\body_co.paa", body), lk.key("a\\body_co.paa", net)
    assert (lk.looks[a].nohq, lk.looks[a].smdi, lk.looks[a].ao) == ("a\\body_nohq.paa", "a\\body_smdi.paa", "a\\body_as.paa")
    assert lk.looks[b].nohq == "" and lk.looks[b].smdi.startswith("#")  # a tiled normal map is not on the base UVs
    imgs = looks.Images(lk, 64, map_side=32)
    near, far, plain = imgs.material(a), imgs.material(a, maps=False), imgs.material(b)
    m = imgs.materials[near]
    assert "normalTexture" in m and "metallicRoughnessTexture" in m["pbrMetallicRoughness"] and "occlusionTexture" in m
    assert "normalTexture" not in imgs.materials[far]  # far levels: no maps, the same base image
    pm = imgs.materials[plain]["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" not in pm and pm["roughnessFactor"] == pytest.approx(1 - (0.02 / 0.2) ** 0.5, abs=1e-3)
    enc = imgs.finish(map_budget=10_000_000)
    assert len(enc) == 3 and all(mime == "image/jpeg" for _d, mime in enc)  # base, normal, metal/roughness
    assert m["normalTexture"]["index"] == 1 and m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == 2
    assert m["occlusionTexture"]["index"] == 2 and m["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    from PIL import Image
    import io
    assert max(Image.open(io.BytesIO(enc[1][0])).size) == 32  # at most map_side
    mr = np.asarray(Image.open(io.BytesIO(enc[2][0])).convert("RGB")).astype(int)
    assert abs(mr[..., 0].mean() - 120) < 6  # the ambient shadow's green in red


# ---- the unit file -------------------------------------------------------------------------------------------------
def test_unit_file_has_materials_images_and_colours(tmp_path, capsys):
    game, out = tmp_path / "Arma 3", tmp_path / "pack"
    _model_install(game)
    code, _text, err = _run(capsys, "models", "--install", str(game), "--out", str(out))
    assert code == 0, err
    pack = json.loads((out / "model-pack.json").read_text(encoding="utf-8"))
    g = _glb(out / pack["units"]["B_MBT_01_cannon_F"]["file"])
    assert g["images"] and g["images"][0]["mimeType"] == "image/jpeg" and g["textures"][0]["source"] == 0
    tex = {i for i, m in enumerate(g["materials"]) if "baseColorTexture" in m["pbrMetallicRoughness"]}
    assert tex
    per_lod = {}
    names = {i: n["name"] for i, n in enumerate(g["nodes"])}
    for i, n in enumerate(g["nodes"]):
        if not names[i].startswith("lod"):
            continue
        for c in n.get("children", []):
            for p in g["meshes"][g["nodes"][c]["mesh"]]["primitives"]:
                assert "COLOR_0" in p["attributes"]  # every primitive: its look's colour
                if p.get("material") in tex:
                    assert "TEXCOORD_0" in p["attributes"]
                    per_lod.setdefault(names[i], set()).add(
                        g["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"])
    assert per_lod["lod0"] == per_lod["lod1"] == per_lod["lod2"] == {0}  # one image shared by every level


# ---- levels ---------------------------------------------------------------------------------------------------------
def test_node_matrix_and_box_mesh():
    m = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [10, 2, 30]], np.float64)
    mat = np.array(levelobjects.node_matrix(m)).reshape(4, 4).T  # column-major
    p = mat @ np.array([1.0, 1.0, 1.0, 1.0])
    assert p[:3].tolist() == pytest.approx([11.0, 3.0, -31.0])  # Arma's north is the level's -z
    b = levelobjects.box_mesh((-1, 0, -2), (1, 3, 2))
    v, t = b.v.astype(np.float64), b.t
    vol = np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum()
    assert len(t) == 12 and vol > 0 and (b.look == -1).all()  # wound as a model's own faces


def test_level_places_models_in_their_textures(tmp_path, capsys):
    if not ensure():
        pytest.skip("3DHeat GameFiles not available")
    game, levels = tmp_path / "Arma 3", tmp_path / "levels"
    _model_install(game)
    # the terrain's house is the made-up tank model this time: a model with faces, a texture and UVs
    pbo.write_pbo(game / "Addons" / "structures_f.pbo", {"house.p3d": build_model()}, {"prefix": "a3\\structures_f"})
    code, out, err = _run(capsys, "world", "Test", "--install", str(game), "--levels", str(levels), "--area", "0,0,200,200")
    assert code == 0, err
    assert "placed objects as 1 models in their textures" in out and "instanced" in out
    g = _glb(levels / "Test.glb")
    assert not (levels / "Test.terrain.json").exists()  # an area is a sample: no tiled terrain
    # By default each model once as an instanced kind, every placement an instance.
    kinds = [n for n in g["nodes"] if "extensions" in n]
    assert [n["name"] for n in kinds] == ["props:house"] and g["extensionsUsed"] == ["EXT_mesh_gpu_instancing"]
    ex = kinds[0]["extras"]
    assert ex["kind"] == "house" and ex["family"] == "buildings" and ex["drawAs"] == "structure" and ex["count"] >= 1
    assert ex["levels"] == ["lod0"] and ex["lods"] == [] and "lodDistances" not in ex  # the made-up model has one level
    inst = kinds[0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
    assert {"TRANSLATION", "ROTATION", "SCALE"} <= set(inst)
    assert g["accessors"][inst["TRANSLATION"]]["count"] == ex["count"]
    prims = g["meshes"][kinds[0]["mesh"]]["primitives"]
    textured = [p for p in prims if "baseColorTexture" in g["materials"][p["material"]]["pbrMetallicRoughness"]]
    assert textured and all("TEXCOORD_0" in p["attributes"] and "COLOR_0" in p["attributes"] for p in textured)
    assert g["asset"]["extras"]["objects"] == "instanced"
    # One level per model, a node per placement, with --baked (before 0.14.0).
    code, out, err = _run(capsys, "world", "Test", "--install", str(game), "--levels", str(levels), "--area", "0,0,200,200",
                          "--baked")
    assert code == 0, err
    g = _glb(levels / "Test.glb")
    placed = [n for n in g["nodes"] if n["name"].startswith("structure:")]
    assert placed and all(n["name"] == "structure:house" and len(n["matrix"]) == 16 for n in placed)
    assert len({n["mesh"] for n in placed}) == 1  # one mesh, many placements
    prims = g["meshes"][placed[0]["mesh"]]["primitives"]
    textured = [p for p in prims if "baseColorTexture" in g["materials"][p["material"]]["pbrMetallicRoughness"]]
    assert textured and all("TEXCOORD_0" in p["attributes"] and "COLOR_0" in p["attributes"] for p in textured)
    ground = next(n for n in g["nodes"] if n["name"].startswith("ground:"))
    gm = g["materials"][g["meshes"][ground["mesh"]]["primitives"][0]["material"]]
    assert "baseColorTexture" in gm["pbrMetallicRoughness"]  # the ground keeps its colour map
    assert len(g["images"]) == 2 and g["asset"]["extras"]["objects"] == "meshes"
    # boxes as before 0.9.0
    code, out, err = _run(capsys, "world", "Test", "--install", str(game), "--levels", str(levels), "--boxes",
                          "--no-terrain")
    assert code == 0, err and "boxes of" in out
    assert not any(n["name"].startswith("structure:house") for n in _glb(levels / "Test.glb")["nodes"])


def test_plan_shrinks_budgets_then_drops_the_smallest():
    class _Models(levelobjects.ObjectModels):
        def lod_tris(self, mi):
            return [1000, 100, 10]

    om = _Models(None, ["a\\big.p3d", "a\\small.p3d"], None)
    placed = [levelobjects.Placed(0, np.eye(4, 3), 20.0)] + [levelobjects.Placed(1, np.eye(4, 3), 1.0)] * 9
    kept = om.plan(placed, total=10_000)
    assert len(kept) == 10 and om.scale == 1.0
    kept = om.plan(placed, total=200)  # budgets halve until the levels fit
    assert len(kept) == 10 and om.scale < 1.0
    kept = om.plan(placed, total=105)  # past the smallest share: the smallest go first
    assert kept[0].model == 0 and len(kept) == 1


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@pytest.mark.parametrize("mirror", [False, True])
def test_an_instance_lands_where_the_node_did(mirror):
    rng = np.random.default_rng(5)
    v = rng.normal(size=(6, 3)).astype(np.float32)
    t = np.array([[0, 1, 2], [3, 4, 5]])
    turn = np.array([[np.cos(0.7), 0, np.sin(0.7)], [0, 1, 0], [-np.sin(0.7), 0, np.cos(0.7)]]) * 1.5
    if mirror:
        turn[0] *= -1  # the aside row turned over: a mirrored placement
    m = np.vstack([turn, [100.0, 5.0, 200.0]])
    node = np.array(levelobjects.node_matrix(m)).reshape(4, 4).T
    want = (node[:3, :3] @ v.T.astype(np.float64)).T + node[:3, 3]
    a, tt = levelobjects.kind_placements(m[None], mirror)
    sv, sf = levelobjects.kind_shape(v, t, mirror)
    assert np.linalg.det(a[0]) > 0  # an instance never turns its shape over
    q, s, exact = levelobjects.nearest_trs(a)
    assert exact.all()
    got = (_quat_matrix(q[0]) @ (sv.astype(np.float64) * s[0]).T).T + tt[0]
    assert got == pytest.approx(want, abs=1e-4)

    # The faces face the way the node's did (the node turned them back where its matrix mirrored).
    def facing(p, f):
        return np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])

    node_faces = t if np.linalg.det(node[:3, :3]) > 0 else t[:, ::-1]
    assert np.sign(np.einsum("ij,ij->i", facing(got, sf), facing(want, node_faces))).tolist() == [1, 1]


def test_a_leaning_placement_keeps_its_rows():
    shear = np.array([[1.0, 0.0, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 1.0]])  # up leans with the ground
    a, _t = levelobjects.kind_placements(np.vstack([shear, [0, 0, 0]])[None], False)
    assert not levelobjects.nearest_trs(a)[2].all()


def test_kind_chain_and_distances():
    from .odol_fixture import _box, _lod, _material, odol_file

    def boxes(n):
        verts, faces = [], []
        for i in range(n):
            v, f = _box((i * 2.0, 0.0, 0.0), (i * 2.0 + 1.0, 1.0, 1.0))
            faces += [tuple(len(verts) + k for k in t) for t in f]
            verts += v
        return _lod(verts, faces, [-1] * len(verts), [(0, len(faces), 0, 0)], [], textures=["a\\shed_co.paa"],
                    materials=[_material("a\\shed.rvmat", "")])

    # The game's levels: 8 boxes, 7 (hardly fewer: skipped), 4, 1; then its shadow level.
    data = odol_file([(1.0, boxes(8)), (2.0, boxes(7)), (3.0, boxes(4)), (4.0, boxes(1)), (10000.0, boxes(1))])

    class _Fs:
        index: dict = {}

        def read(self, path):
            return data

    om = levelobjects.ObjectModels(_Fs(), ["a\\shed.p3d"], looks.Looks(_Fs()))
    chain = om.chain(0)
    from heat3d_ext_arma3.models import _geometry
    from heat3d_ext_arma3.odol import read_model

    model = read_model(data)
    each = [len(_geometry(model, i, {}, om.looks, {}, set(), lambda p: None, i).t) for i in range(4)]
    assert each[0] > each[1] > each[2] > each[3] > 0
    assert [len(m.t) for m in chain] == [each[0], each[2], each[3]]
    assert om.chain(0) is chain  # read once
    d = levelobjects.kind_distances(10.0, 3)
    assert len(d) == 2 and d[0] < d[1]
    # 10 m across, 240 px at the reference focal length: about 39 m.
    assert d[0] == pytest.approx(10.0 * levelobjects.LOD_FOCAL_PX / levelobjects.SWITCH_PX[0], abs=0.01)
    assert levelobjects.kind_distances(10.0, 1) == []
