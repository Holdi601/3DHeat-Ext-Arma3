"""The binarised animation reader and the posed soldiers, on made-up files (`rtm_fixture.py`, `odol_fixture.py`; no
game file)."""

import json
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from heat3d_ext_arma3 import config, odol, pbo, rtm, soldiers

from .odol_fixture import _box, _lod, _material, odol_file
from .rtm_fixture import build_rtm
from .test_cli import _install, _run
from .test_models import _glb

I = (0.0, 0.0, 0.0, 1.0)
O = (0.0, 0.0, 0.0)
BONES = ["pelvis", "spine", "rightarm", "weapon", "head", "eyeleft"]


def _stand(lzo=(1,)):
    # the pelvis (and all under it) a metre up, the weapon a metre along +z of the animation's frame
    phase = [(I, (0.0, 1.0, 0.0)), (I, O), (I, O), (I, (0.0, 0.0, 1.0)), (I, O), (I, O)]
    return build_rtm(BONES, [phase, phase], events=[("StepSound", 0.25)], lzo=lzo)


def test_read_rtm():
    a = rtm.read_rtm(_stand())
    assert a.version == 5 and a.bones == BONES and list(a.times) == [0.0, 1.0]
    assert [(e.name, e.phase) for e in a.events] == [("StepSound", 0.25)]
    assert a.rotations.shape == (2, 6, 4) and np.allclose(a.rotations[1, :, 3], 1.0)
    assert np.allclose(a.translations[1, 0], (0, 1, 0)) and np.allclose(a.translations[0, 3], (0, 0, 1))
    assert a.bone("Weapon") == 3 and a.bone("nothing") == -1 and a.phase_at(0.9) == 1
    m = a.matrices(0)["weapon"]
    assert np.allclose(m[:, :3], np.eye(3)) and np.allclose(m[:, 3], (0, 0, 1))


def test_read_rtm_rotation():
    s = math.sqrt(0.5)
    a = rtm.read_rtm(build_rtm(["b"], [[((0.0, s, 0.0, s), O)]]))
    # a quarter turn about y as a column-vector rotation: x goes to -z
    assert np.allclose(rtm.quat_matrix(a.rotations[0, 0]) @ (1, 0, 0), (0, 0, -1), atol=1e-3)


def test_read_rtm_rejects():
    good = _stand(lzo=())
    with pytest.raises(rtm.RtmError, match="text animation"):
        rtm.read_rtm(b"RTM_0101" + good[8:])
    with pytest.raises(rtm.RtmError):
        rtm.read_rtm(good[:-3])
    with pytest.raises(rtm.RtmError, match="ends at"):
        rtm.read_rtm(good + b"\0")
    bad = bytearray(good)
    bad[4] = 9  # version
    with pytest.raises(rtm.RtmError, match="version"):
        rtm.read_rtm(bytes(bad))
    with pytest.raises(rtm.RtmError, match="unit quaternion"):
        rtm.read_rtm(build_rtm(["b"], [[((0.5, 0.0, 0.0, 0.5), O)]]))


def test_pose_hierarchy_and_frame():
    model = SimpleNamespace(skeleton=[("pelvis", ""), ("spine", "pelvis"), ("rightarm", "spine"), ("weapon", "spine"),
                                      ("lost", "spine")])
    s = math.sqrt(0.5)
    rows = [(I, (0.0, 1.0, 0.0)), (I, O), ((0.0, s, 0.0, s), O), (I, (0.0, 0.0, 1.0))]
    a = rtm.read_rtm(build_rtm(BONES[:4], [rows]))
    mats = soldiers.pose_matrices(model, a)
    move = lambda b, p: mats[b, :3, :3] @ p + mats[b, :3, 3]  # noqa: E731
    # a child takes its parent's move; a bone the animation lacks follows its parent
    assert np.allclose(move(1, (0, 0, 0)), (0, 1, 0)) and np.allclose(move(4, (0.3, 0, 0)), (0.3, 1, 0))
    # the animation's +z is the binarised frame's -z (forward): half a turn about the vertical
    assert np.allclose(move(3, (0, 0, 0)), (0, 1, -1))
    # a pose's rotation is stored for row vectors: the arm's +x goes to +z here
    assert np.allclose(move(2, (1, 0, 0)), (0, 1, 1), atol=1e-3)


def test_skin_blends_by_weight():
    mats = np.tile(np.eye(4), (2, 1, 1))
    mats[1, :3, 3] = (0, 2, 0)
    pts = np.array([[0.0, 0, 0], [0, 0, 0], [5, 5, 5]])
    out = soldiers.skin(pts, np.array([[0, 1], [1, -1], [-1, -1]]), np.array([[0.5, 0.5], [1, 0], [0, 0]]), mats)
    assert np.allclose(out, [[0, 1, 0], [0, 2, 0], [5, 5, 5]])


def test_odol_skin_weights():
    v, f = _box((0, 0, 0), (1, 1, 1))
    weights = [[(0, 128), (1, 127)]] * 4 + [[(1, 255)]] * 4
    lod = _lod(v, f, [0] * 8, [(0, len(f), -1, -1)], [], sub=[0, 1], skin=weights)
    m = odol.read_model(odol_file([(1.0, lod)], [("a", ""), ("b", "a")]))
    L = m.lod(0)
    assert L.skin[0].tolist() == [0, 1, -1, -1] and L.skin[5].tolist() == [1, -1, -1, -1]
    assert np.allclose(L.skin_w.sum(axis=1), 1.0) and L.skin_w[0, 0] == pytest.approx(128 / 255)
    assert L.bones[0] == 0 and L.bones[5] == 1


# ---- a made-up soldier, end to end --------------------------------------------------------------------------
P = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # a proxy's rotation: none


def _part(lo, hi, tex, bone_weights=None, sub=(), proxies=(), extra=None):
    v, f = _box(lo, hi)
    skin = [bone_weights] * len(v) if bone_weights else None
    bones = [bone_weights[0][0] if bone_weights else -1] * len(v)
    if extra:
        ev, ef, eskin = extra
        f = f + [tuple(len(v) + i for i in t) for t in ef]
        v = v + ev
        bones += [w[0][0] for w in eskin]
        skin = (skin or [None] * (len(v) - len(ev))) + eskin
    return _lod(v, f, bones, [(0, len(f), 0, 0)], [], textures=[tex],
                materials=[_material(tex.replace("_co.paa", ".rvmat"), "")], sub=sub, proxies=proxies, skin=skin)


def _men(root):
    skel = [("pelvis", ""), ("spine", "pelvis"), ("rightarm", "spine"), ("weapon", "spine"), ("head", "spine")]
    av, af = _box((0.2, 0.3, -0.05), (0.8, 0.4, 0.05))
    arm = (av, af, [[(1, 128), (2, 127)] if x[0] < 0.5 else [(2, 255)] for x in av])
    proxies = [("\\a3\\characters_f\\proxies\\weapon", P + (1.0, 0.35, 0.0), -1, 3, -1),
               ("\\a3\\characters_f\\proxies\\headgear", P + O, -1, -1, -1),
               ("\\a3\\characters_f\\proxies\\equipment", P + O, -1, -1, -1),
               ("\\a3\\characters_f\\proxies\\head_male", P + O, -1, -1, -1)]
    visual = _part((-0.2, -0.9, -0.1), (0.2, 0.6, 0.1), "a3\\characters_f\\test\\data\\body_co.paa", [(0, 255)],
                   sub=[0, 1, 2, 3, 4], proxies=proxies, extra=arm)
    hits = _lod([(0, 0.4, 0), (0, 0.5, 0)], [], [1, 1], [], [("spine", [], [], [0, 1])], sub=[0, 1, 2, 3, 4])
    man = odol_file([(1.0, visual), (5e15, hits)], skel, slots={"hit points": 1})
    helmet = odol_file([(1.0, _part((-0.1, 0.7, -0.1), (0.1, 0.9, 0.1), "a3\\characters_f\\test\\data\\helmet_co.paa",
                                    [(0, 255)], sub=[0]))], [("head", "")])
    vest = odol_file([(1.0, _part((-0.25, 0.0, -0.15), (0.25, 0.5, 0.15), "a3\\characters_f\\test\\data\\vest_co.paa",
                                  [(0, 255)], sub=[0]))], [("spine", "")])
    head = odol_file([(1.0, _part((-0.08, 0.6, -0.08), (0.08, 0.75, 0.08),
                                  "a3\\characters_f\\heads\\data\\m_test_co.paa", [(0, 255)], sub=[0]))], [("head", "")])
    top = ("\\a3\\data_f\\proxies\\weapon_slots\\top", P + (0.0, 0.1, 0.0), -1, -1, -1)
    rifle = odol_file([(1.0, _part((-0.4, -0.05, -0.02), (0.4, 0.05, 0.02), "a3\\weapons_f\\test\\data\\rifle_co.paa",
                                   proxies=[top]))])
    optic = odol_file([(1.0, _part((-0.05, 0.0, -0.02), (0.05, 0.05, 0.02), "a3\\weapons_f\\test\\data\\optic_co.paa"))])
    cfg = config.write_rap({
        "class CfgPatches": {"class A3_Test_Men": {"requiredAddons": ["A3_Test_Vehicles"]}},
        "class CfgVehicles": {
            "class Land": {}, "class Man: Land": {},
            "class B_Soldier_SL_F: Man": {
                "scope": 2, "displayName": "Squad Leader", "side": 1, "faction": "BLU_F",
                "model": "\\A3\\characters_f\\test\\man.p3d", "moves": "CfgMovesMaleSdr", "faceType": "Man_A3",
                "identityTypes": ["Head_NATO"], "linkedItems": ["V_PlateCarrier1_rgr", "H_HelmetB", "ItemMap"],
                "weapons": ["arifle_MX_F", "Throw"], "hiddenSelections": ["camo", "insignia"],
                "hiddenSelectionsTextures": ["\\a3\\characters_f\\test\\data\\camo_co.paa"], "armor": 2.0,
                "class HitPoints": {"class HitChest": {"name": "spine", "armor": 1.0, "radius": 0.2, "passThrough": 0.8},
                                    "class HitBody": {"name": "body", "armor": 1000.0, "radius": 0.0}}},
        },
        "class CfgWeapons": {
            "class ItemCore": {}, "class Rifle_Base_F": {}, "class Vest_Camo_Base: ItemCore": {},
            "class arifle_MX_F: Rifle_Base_F": {"model": "\\A3\\weapons_f\\test\\rifle.p3d", "class LinkedItems": {
                "class LinkedItemsOptic": {"slot": "CowsSlot", "item": "optic_Test"}}},
            "class optic_Test: ItemCore": {"model": "\\A3\\weapons_f\\test\\optic.p3d"},
            "class H_HelmetB: ItemCore": {"class ItemInfo": {"uniformModel": "\\A3\\characters_f\\test\\helmet.p3d"}},
            "class V_PlateCarrier1_rgr: Vest_Camo_Base": {"class ItemInfo": {
                "uniformModel": "\\A3\\characters_f\\test\\vest.p3d"}},
        },
        "class CfgFaces": {"class Man_A3": {"class TestHead_01": {
            "head": "TestHead_A3", "texture": "\\a3\\characters_f\\heads\\data\\face_co.paa",
            "identityTypes": ["Head_NATO"]}}},
        "class CfgHeads": {"class TestHead_A3": {"model": "\\A3\\characters_f\\heads\\head"}},
        "class CfgMovesMaleSdr": {"class States": {"class AmovPercMstpSrasWrflDnon": {
            "file": "\\A3\\anims_f\\test\\stand.rtm"}}},
    })
    addons = root / "Addons"
    pbo.write_pbo(addons / "characters_f.pbo", {"test\\man.p3d": man, "test\\helmet.p3d": helmet,
                                                "test\\vest.p3d": vest, "heads\\head.p3d": head,
                                                "test\\config.bin": cfg}, {"prefix": "a3\\characters_f"})
    pbo.write_pbo(addons / "weapons_f.pbo", {"test\\rifle.p3d": rifle, "test\\optic.p3d": optic},
                  {"prefix": "a3\\weapons_f"})
    pbo.write_pbo(addons / "anims_f.pbo", {"test\\stand.rtm": _stand()}, {"prefix": "a3\\anims_f"})


def test_soldiers_end_to_end(tmp_path, capsys):
    game, out = tmp_path / "Arma 3", tmp_path / "levels" / "model-packs" / "arma3"
    _install(game)
    _men(game)
    common = ["--install", str(game), "--out", str(out)]
    code, text, _ = _run(capsys, "models", "--check", "--json", *common)
    doc = json.loads(text)
    assert doc["soldiers"] == 1 and doc["soldierModels"] == 0 and "B_Soldier_SL_F" in doc["missing"]
    code, text, err = _run(capsys, "models", "soldiers", "--json", *common)
    rep = json.loads(text)
    assert rep["written"] == 1 and not rep["failed"], (rep, err)
    assert rep["coverage"]["soldierModels"] == 1
    pack = json.loads((out / "model-pack.json").read_text(encoding="utf-8"))
    e = pack["units"]["B_Soldier_SL_F"]
    assert e["domain"] == "person" and e["kind"] == "soldier" and e["anchor"] == "ground" and e["role"] == "leader"
    assert e["type"] == "soldier squad leader" and e["side"] == "west" and e["name"] == "NATO Squad Leader"
    assert "arma3-soldier:west:leader" in e["aliases"] and "squad leader" not in e["aliases"]
    assert e["pose"] == "AmovPercMstpSrasWrflDnon" and e["parts"] == ["hull"]
    assert set(e["worn"]) == {"animation", "head", "helmet", "vest", "rifle", "rifle:top"}
    # posed: lifted a metre by the pelvis (feet at 0.1), the rifle a metre forward (+x), the helmet on top
    lo, hi = e["box"][:3], e["box"][3:]
    assert lo[1] == pytest.approx(0.1, abs=1e-3) and hi[1] == pytest.approx(1.9, abs=1e-3)
    assert hi[0] == pytest.approx(1.02, abs=1e-3)
    g = _glb(out / e["file"])
    names = [n["name"] for n in g["nodes"]]
    assert {"lod0", "hull", "dm", "dm:HitChest"} <= set(names) and "dm:HitBody" not in names
    chest = next(n for n in g["nodes"] if n["name"] == "dm:HitChest")["extras"]
    assert chest["worn"] == {"item": "V_PlateCarrier1_rgr", "armor": 16.0, "passThrough": 0.3}
    assert chest["radius"] == 0.2 and chest["group"] == "torso"
    hits = json.loads((out / "hit-parts.json").read_text(encoding="utf-8"))
    assert "HitChest" in hits["units"]["B_Soldier_SL_F"]
    # current now; a second run leaves it as it is
    code, text, _ = _run(capsys, "models", "--check", "--json", *common)
    doc = json.loads(text)
    assert doc["soldierModels"] == 1 and "B_Soldier_SL_F" not in doc["missing"] + doc["outdated"]
    # a vehicle of an earlier run, which `models soldiers` leaves alone, keeps its hit points in hit-parts.json
    pack = json.loads((out / "model-pack.json").read_text(encoding="utf-8"))
    pack["units"]["B_Test_Car_F"] = {"domain": "ground", "file": "B_Test_Car_F.glb",
                                     "hits": {"HitHull": {"selection": "hull_hit", "armor": 1.0}}}
    (out / "model-pack.json").write_text(json.dumps(pack), encoding="utf-8")
    code, text, _ = _run(capsys, "models", "soldiers", "--json", *common)
    assert json.loads(text)["unchanged"] == 1
    hits = json.loads((out / "hit-parts.json").read_text(encoding="utf-8"))
    assert set(hits["units"]) == {"B_Soldier_SL_F", "B_Test_Car_F"} and "HitHull" in hits["units"]["B_Test_Car_F"]


def test_head_gets_the_face(tmp_path):
    from heat3d_ext_arma3.game import Game
    from heat3d_ext_arma3.install import find_install

    game = tmp_path / "Arma 3"
    _install(game)
    _men(game)
    g = Game.open(find_install(game)[0])
    s = soldiers.soldiers(g)[0]
    items = soldiers.worn(g, s.cls)
    assert items["head"][2] == {"face": "a3\\characters_f\\heads\\data\\face_co.paa"}
    assert soldiers._hidden(s.cls) == {"camo": "a3\\characters_f\\test\\data\\camo_co.paa", "insignia": ""}
    assert soldiers.carried(g, s.cls)["rifle"][1] == {"top": "a3\\weapons_f\\test\\optic.p3d"}
    assert soldiers.recorded_key("guer", "mg") == "arma3-soldier:guer:mg"


def test_rtm_fixture_layout():
    # the fixture's head as the game's files have it: version 5, flag 1, step, phases, 0, bones, names
    d = _stand(lzo=())
    assert d[:4] == b"BMTR" and struct.unpack_from("<IB", d, 4) == (5, 1)
    assert struct.unpack_from("<4I", d, 0x15) == (2, 0, 6, 6) and d[0x25:0x2c] == b"pelvis\0"
