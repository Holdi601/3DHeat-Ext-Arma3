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


def _men(root, crouch=False):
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
            "file": "\\A3\\anims_f\\test\\stand.rtm"}, **({"class AmovPknlMstpSrasWrflDnon": {
                "file": "\\A3\\anims_f\\test\\stand.rtm"}} if crouch else {})}},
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
    # the fixture's man has no legs: not a person's skeleton, so no rig; no crouch or prone state: no stances
    assert "rig" not in e and "stances" not in e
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


def test_crouch_stance_is_written_beside_the_soldier(tmp_path, capsys):
    game, out = tmp_path / "Arma 3", tmp_path / "levels" / "model-packs" / "arma3"
    _install(game)
    _men(game, crouch=True)
    code, text, err = _run(capsys, "models", "soldiers", "--json", "--install", str(game), "--out", str(out))
    assert json.loads(text)["written"] == 1, err
    e = json.loads((out / "model-pack.json").read_text(encoding="utf-8"))["units"]["B_Soldier_SL_F"]
    assert e["stances"] == {"crouch": "b_soldier_sl_f_crouch.glb"}
    g = _glb(out / "b_soldier_sl_f_crouch.glb")
    meta = g["nodes"][0]["extras"]
    assert meta["stance"] == "crouch" and meta["pose"] == "AmovPknlMstpSrasWrflDnon" and meta["anchor"] == "ground"
    assert any("prone: not built" in n for n in e["notes"])


def test_rig_from_the_skinned_body():
    # An Arma-like skeleton (bones without positions): two legs, two arms, spine, neck, head, as rings of vertices
    # each skinned half to the segment above and half to the one below, in the binarised frame (+z back, +x left).
    names = ["pelvis", "spine", "spine1", "neck", "head", "leftshoulder", "leftarm", "leftarmroll", "leftforearm",
             "lefthand", "rightshoulder", "rightarm", "rightforearm", "righthand", "leftupleg", "leftleg", "leftfoot",
             "rightupleg", "rightleg", "rightfoot"]
    parent = {"spine": "pelvis", "spine1": "spine", "neck": "spine1", "head": "neck", "leftshoulder": "spine1",
              "leftarm": "leftshoulder", "leftarmroll": "leftarm", "leftforearm": "leftarmroll",
              "lefthand": "leftforearm", "rightshoulder": "spine1", "rightarm": "rightshoulder",
              "rightforearm": "rightarm", "righthand": "rightforearm", "leftupleg": "pelvis", "leftleg": "leftupleg",
              "leftfoot": "leftleg", "rightupleg": "pelvis", "rightleg": "rightupleg", "rightfoot": "rightleg"}
    body = SimpleNamespace(skeleton=[(n, parent.get(n, "")) for n in names])
    k = {n: i for i, n in enumerate(names)}
    rings = [  # (centre in the binarised frame, upper bone, lower bone)
        ((0, 1.0, 0), "pelvis", "spine"), ((0, 1.45, 0), "neck", "spine1"), ((0, 1.6, 0), "neck", "head"),
        ((0.2, 1.45, 0), "leftshoulder", "leftarm"), ((0.45, 1.2, 0), "leftarmroll", "leftforearm"),
        ((0.5, 0.95, 0), "leftforearm", "lefthand"), ((-0.2, 1.45, 0), "rightshoulder", "rightarm"),
        ((-0.45, 1.2, 0), "rightarm", "rightforearm"), ((-0.5, 0.95, 0), "rightforearm", "righthand"),
        ((0.1, 0.95, 0), "pelvis", "leftupleg"), ((0.1, 0.5, 0), "leftupleg", "leftleg"),
        ((0.1, 0.08, 0), "leftleg", "leftfoot"), ((-0.1, 0.95, 0), "pelvis", "rightupleg"),
        ((-0.1, 0.5, 0), "rightupleg", "rightleg"), ((-0.1, 0.08, 0), "rightleg", "rightfoot")]
    off = np.array([[0.02, 0, 0.02], [-0.02, 0, 0.02], [0.02, 0, -0.02], [-0.02, 0, -0.02]])
    pos = np.concatenate([np.asarray(c) + off for c, _a, _b in rings])
    bones = np.array([[k[a], k[b]] for _c, a, b in rings for _ in range(4)])
    weights = np.full(bones.shape, 0.5)
    # the rings come in pieces (the uniform, the head), one with a single bone column and unskinned points
    loose = (np.full((4, 3), 9.0), np.full((4, 1), -1), np.zeros((4, 1)))
    split = [(pos[:12], bones[:12], weights[:12]), loose, (pos[12:], bones[12:], weights[12:])]
    r = soldiers._rig(body, split, "AmovPercMstpSrasWrflDnon")["rig"]
    assert r is not None and r["pose"] == "AmovPercMstpSrasWrflDnon" and r["armed"] is True
    p = r["points"]
    # figure frame (-z, y, -x): the model's +x (its left) is the figure's -z
    assert p["hip_l"] == [0.0, 0.95, -0.1] and p["knee_r"] == [0.0, 0.5, 0.1] and p["wrist_l"] == [0.0, 0.95, -0.5]
    assert p["elbow_l"] == [0.0, 1.2, -0.45] and p["shoulder_r"] == [0.0, 1.45, 0.2] and p["head"] == [0.0, 1.6, 0.0]
    assert p["pelvis"] == [0.0, 0.95, 0.0] and p["spine"] == [0.0, 1.0, 0.0]
    assert r["bones"]["elbow_l"] == "leftforearm" and r["bones"]["knee_l"] == "leftleg"


#: A slot's words as recordings write them, and the role each means (the viewer's own test reads the same).
SAID = {"2IC": "leader", "GPMG@1-2": "mg", "Pointman": "rifleman", "CTM": "medic", "AT": "at", "Rifleman": "rifleman",
        "Marksman": "marksman", "Pilot": "pilot", "Sgt": "leader", "Medic (WO2)": "medic", "Asst. MG": "mgAssist",
        "GPMG Assistant": "mgAssist", "AT Assistant": "rifleman", "IC@1-2": "leader", "Coy Commander@Coy HQ": "leader",
        "Sniper (2)": "sniper", "LMG": "mg", "Logistics": "engineer", "UAV Operator": "uav", "": "rifleman",
        "Squad Leader": "leader", "Autorifleman": "mg", "Combat Medical Technician Student": "medic",
        "Rifleman (AT)": "at", "Missile Specialist (AA)": "aa", "Missile Specialist (AT)": "mat", "MAT Gunner": "mat",
        "Explosive Specialist": "explosive", "Grenadier": "gl", "Helicopter Pilot": "helipilot", "Crewman": "crew",
        "Spotter": "spotter", "Repair Specialist": "repair", "Engineer": "engineer", "Officer": "officer"}


def test_role_words_of_recordings():
    got = {t: soldiers.role_of("Man", "west", t) for t in SAID}
    assert got == SAID
    assert soldiers.role_of("Leader", "west", "Rifleman") == "leader"  # OCAP's role class first
    assert soldiers.role_of("ExplosiveSpecialist") == "explosive" and soldiers.role_of("Autorifleman") == "mg"
    assert soldiers.role_of("Man", "CIV", "Medic") == "civilian" and soldiers.role_of("Man", "civ", "Civilian Pilot") == "pilot"
    assert soldiers.role_of("Man", "CIVILIAN", "Press") == "journalist"
    assert soldiers.recorded("EAST", "Man", "GPMG@2-1") == "arma3-soldier:east:mg"
    assert soldiers.recorded("INDEPENDENT", "Man") == "arma3-soldier:guer:rifleman"
    assert soldiers.recorded("CIV", "Man") == "arma3-soldier:civ:civilian" and soldiers.recorded("UNKNOWN", "Man") == ""


def test_a_role_without_a_soldier_goes_to_the_nearest():
    got = soldiers.stand_ins({"west": {"rifleman", "leader", "mg", "sniper"}, "civ": {"civilian"}})
    assert got[("west", "mgAssist")] == "rifleman" and got[("west", "spotter")] == "sniper"
    assert got[("west", "marksman")] == "rifleman" and got[("west", "officer")] == "leader"
    assert got[("west", "helipilot")] == "rifleman"  # heli pilot, pilot, crew: none; then the rifleman
    assert got[("civ", "journalist")] == "civilian" and got[("civ", "pilot")] == "civilian"
    assert all(side == "west" or side == "civ" for side, _ in got)
    only = soldiers.stand_ins({"east": {"leader"}})
    assert set(only.values()) == {"leader"} and len(only) == len(soldiers.ROLES)


def test_recorded_names_go_to_the_base_factions_soldiers():
    def s(cid, side, role, base=True):
        return soldiers.Soldier(cid, side, role, None, cid, base=base)

    found = [s("B_Soldier_F", "west", "rifleman"), s("B_Soldier_AR_F", "west", "mg"),
             s("B_G_Soldier_F", "west", "rifleman", base=False), s("C_man_1", "civ", "civilian")]
    got = soldiers.recorded_names(found)
    assert "B_G_Soldier_F" not in got  # another faction's: named by its class only
    assert "arma3-soldier:west:mgAssist" in got["B_Soldier_F"] and "arma3-soldier:west:mg" in got["B_Soldier_AR_F"]
    assert "arma3-soldier:west:rifleman" in got["B_Soldier_F"] and "arma3-soldier:west:pilot" in got["B_Soldier_F"]
    assert got["C_man_1"] == ["arma3-soldier:civ:civilian", "arma3-soldier:civ:journalist", "arma3-soldier:civ:pilot"]


class _Cls:
    def __init__(self, name, **kv):
        self.name, self.kv = name, kv

    def get(self, k, default=None):
        return self.kv.get(k, default)

    def child(self, name):
        return self.kv.get("_children", {}).get(name.lower())


class _Game:
    def __init__(self, classes, factions):
        cv = _Cls("CfgVehicles", _children={c.name.lower(): c for c in classes})
        fc = _Cls("CfgFactionClasses", _children={k.lower(): _Cls(k, displayName=v) for k, v in factions.items()})
        self.config = _Cls("", _children={"cfgvehicles": cv, "cfgfactionclasses": fc})

    def text(self, s):
        return s


def test_other_factions_and_civilians():
    m = "\\a3\\characters_f\\man.p3d"
    g = _Game([_Cls("B_Soldier_F", model=m, displayName="Rifleman"),
               _Cls("B_G_Soldier_F", model=m, displayName="Rifleman", faction="BLU_G_F"),
               _Cls("I_C_Soldier_F", model="", displayName="no model"),
               _Cls("C_man_polo_1_F", model=m, displayName="Man"),
               _Cls("C_journalist_F", model=m, displayName="Journalist")], {"BLU_G_F": "FIA (own name)"})
    got = {s.id: s for s in soldiers.soldiers(g)}
    assert set(got) == {"B_Soldier_F", "B_G_Soldier_F", "C_man_polo_1_F", "C_journalist_F"}
    assert got["B_Soldier_F"].base and got["B_Soldier_F"].faction == "NATO"
    fia = got["B_G_Soldier_F"]
    assert not fia.base and fia.side == "west" and fia.role == "rifleman" and fia.faction == "FIA (own name)"
    civ = got["C_man_polo_1_F"]
    assert civ.side == "civ" and civ.role == "civilian" and civ.stance == soldiers.UNARMED
    assert civ.stances["prone"] == "AmovPpneMstpSnonWnonDnon" and got["B_Soldier_F"].stance == soldiers.STANCE
