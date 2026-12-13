"""The binarised model reader and the model pack, on a made-up model (`odol_fixture.py`; no game file)."""

import json
import struct

import numpy as np
import pytest

from heat3d_ext_arma3 import config, models, odol, pbo

from .odol_fixture import build_model, build_paa
from .test_cli import _install, _run

VEHICLE = {
    "scope": 2, "displayName": "M2A1 Slammer", "side": 1, "faction": "BLU_F", "model": "\\A3\\armor_f\\slammer.p3d",
    "armor": 200.0,
    "class HitPoints": {
        "class HitHull": {"armor": 1.8, "name": "hit_hull_point", "armorComponent": "hit_hull", "radius": 0.3,
                          "passThrough": 1.0},
        "class HitEngine": {"armor": 0.4, "name": "hit_engine_point", "radius": 0.3, "passThrough": 0.2},
    },
    "class Turrets": {"class MainTurret": {"weapons": ["cannon_120mm"], "primaryGunner": 1, "minElev": -7.0,
                                           "maxElev": 20.0,
                                           "class HitPoints": {"class HitTurret": {"armor": 0.3, "name": "x"}}}},
    "class AnimationSources": {"class showBags": {"source": "user", "initPhase": 0.0}},
}


def _cfg(vehicle=VEHICLE):
    root = config.read_rap(config.write_rap({"class CfgVehicles": {
        "class All": {}, "class Tank: All": {"simulation": "tankx"}, "class B_Test_F: Tank": vehicle}}))
    return root.path("CfgVehicles", "B_Test_F")


def _unit(cls):
    return models.Unit("B_Test_F", "a3\\armor_f\\slammer", "M2A1 Slammer", "mbt", "ground", "Merkava Mk IV", "west", cls)


def test_read_model():
    m = odol.read_model(build_model())
    assert m.version == 73 and len(m.resolutions) == 4
    assert [odol.lod_kind(r) for r in m.resolutions] == ["visual", "fire geometry", "hit points", "land contact"]
    assert m.find("fire geometry") == 1 and m.find("land contact") == 3
    assert m.skeleton[1] == ("otochlaven", "otocvez") and m.descendants(0) == {0, 1}
    assert [a.name for a in m.anims] == ["mainTurret", "mainGun", "hideBags"] and m.anims[2].type == odol.HIDE
    assert m.anim_bones[0][1][0] == 1 and m.anim_bones[0][2][1] is None
    lod = m.lod(0)
    assert len(lod.vertices) == 43 and len(lod.faces) == 61 and lod.textures == ["a3\\armor_f\\data\\body_co.paa"]
    assert lod.bones[8] == 0 and lod.bones[0] == -1  # the turret's first vertex follows otocvez
    assert lod.materials[0].stages[0] == "a3\\armor_f\\data\\body_nohq.paa"
    assert [(s.face_from, s.face_to) for s in lod.sections] == [(0, 60), (60, 61)]
    fire = m.lod(1)
    assert list(fire.selections["hit_hull"].faces) == list(range(12))
    assert fire.materials[1].name.endswith("armour_plate_40mm.rvmat")
    assert len(m.lod(2).selections["hit_engine_point"].vertices) == 2


def test_read_model_rejects():
    with pytest.raises(odol.OdolError):
        odol.read_model(b"MLOD" + b"\0" * 64)
    data = bytearray(build_model())
    data[4:8] = struct.pack("<I", 49)
    with pytest.raises(odol.OdolError):
        odol.read_model(bytes(data))
    with pytest.raises(odol.OdolError):  # cut short: a level's end lies past the file
        odol.read_model(build_model()[:-20])


def test_build_parts_joints_and_frame():
    m = odol.read_model(build_model())
    b = models.build(m, _unit(_cfg()), lambda tex: (0.8, 0.4, 0.2, 1.0), {})
    parts = b.lods[0]
    assert sorted(parts) == ["gear", "gun", "hull", "turret"]  # the bags are hidden by default, the proxy left out
    hull = parts["hull"][0]
    # the figure frame: x forward (the binarised model's -z), y up from the origin (one metre under the centre)
    assert hull[:, 0].max() == pytest.approx(3.0) and hull[:, 1].min() == pytest.approx(0.0)
    assert parts["gun"][0][:, 0].max() == pytest.approx(4.5)
    assert parts["gear"][0][:, 2].min() == pytest.approx(-1.8)  # x left in the model: z right in the figure
    assert b.joints["turret"]["joint"] == "yaw" and b.joints["turret"]["pivot"] == [0.0, 1.0, 0.0]
    assert b.joints["gun"] == {"joint": "pitch", "pivot": [1.0, 1.9, 0.0], "parent": "turret", "limits": (-7.0, 20.0)}
    assert (parts["hull"][2][:, :3] == [204, 102, 51]).all()
    # outward faces: the hull's volume is positive in the figure frame
    v, t, *_rest = parts["hull"]
    a, bb, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    assert np.einsum("ij,ij->i", a, np.cross(bb, c)).sum() > 0
    dm = {name: extras for name, _v, _t, extras in b.dm}
    assert dm["HitHull"]["component"] == "hit_hull" and dm["HitHull"]["hp"] == 360.0
    assert dm["HitEngine"]["zone"] == "spheres" and dm["HitEngine"]["group"] == "engine"
    assert dm["armour_plate_40mm.hull"]["mm"] == 40.0
    shown = dict(VEHICLE, **{"class AnimationSources": {"class showBags": {"source": "user", "initPhase": 1.0}}})
    b2 = models.build(m, _unit(_cfg(shown)), lambda tex: None, {})
    assert len(b2.lods[0]["hull"][0]) > len(parts["hull"][0])  # the bags shown


def test_what_is_hidden_at_rest_is_no_part_of_the_damage_model():
    # A variant's stowed door guns: drawn nowhere, so their plates are no damage-model part either (the part check
    # said "the game's data has a turret, none is drawn" for the unarmed and DAP Ghost Hawks).
    m = odol.read_model(build_model(fire_bags=True))
    dm = {name for name, *_rest in models.build(m, _unit(_cfg()), lambda tex: None, {}).dm}
    assert "armour_plate_10mm.hull" not in dm and "armour_plate_40mm.hull" in dm and "HitHull" in dm
    shown = dict(VEHICLE, **{"class AnimationSources": {"class showBags": {"source": "user", "initPhase": 1.0}}})
    dm = {name for name, *_rest in models.build(m, _unit(_cfg(shown)), lambda tex: None, {}).dm}
    assert "armour_plate_10mm.hull" in dm


def test_hidden_bones_rules():
    m = odol.read_model(build_model())
    assert models.hidden_bones(m, 0, {}) == {3}
    assert models.hidden_bones(m, 0, {"showbags": 1.0}) == set()


def _model_install(root):
    _install(root)
    pbo.write_pbo(root / "Addons" / "armor_f.pbo", {"slammer.p3d": build_model(), "data\\body_co.paa": build_paa()},
                  {"prefix": "a3\\armor_f"})
    vehicles = config.write_rap({
        "class CfgPatches": {"class A3_Test_Armor": {"requiredAddons": ["A3_Test_Vehicles"]}},
        "class CfgVehicles": {"class B_MBT_01_cannon_F: MBT_01_base_F": {
            "hiddenSelections": ["camo1"], "hiddenSelectionsTextures": ["\\a3\\armor_f\\data\\body_co.paa"],
            "class HitPoints": VEHICLE["class HitPoints"], "class Turrets": VEHICLE["class Turrets"]}},
    })
    pbo.write_pbo(root / "Addons" / "armor_f_cfg.pbo", {"mbt_01\\config.bin": vehicles}, {"prefix": "a3\\armor_f_cfg"})


def _glb(path):
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20:20 + n])


def test_models_end_to_end(tmp_path, capsys, monkeypatch):
    game, out = tmp_path / "Arma 3", tmp_path / "levels" / "model-packs" / "arma3"
    _model_install(game)
    common = ["--install", str(game), "--out", str(out)]
    code, text, _ = _run(capsys, "models", "--check", "--json", *common)
    doc = json.loads(text)
    assert code == 1 and doc["vehicles"] == 1 and doc["missing"] == ["B_MBT_01_cannon_F"]
    code, text, err = _run(capsys, "models", "--json", *common)
    assert code == 0, err
    rep = json.loads(text)
    assert rep["written"] == 1 and rep["coverage"]["models"] == 1 and not rep["failed"]
    pack = json.loads((out / "model-pack.json").read_text(encoding="utf-8"))
    assert pack["format"] == "3dheat-model-pack" and pack["game"] == "arma3"
    e = pack["units"]["B_MBT_01_cannon_F"]
    assert e["name"] == "Merkava Mk IV" and "merkava mk.4" in e["aliases"] and e["names"][0] == "M2A1 Slammer"
    assert e["domain"] == "ground" and e["anchor"] == "ground" and e["parts"] == ["gear", "gun", "hull", "turret"]
    assert e["joints"]["turret"]["joint"] == "yaw" and e["pitchLimits"] == [-7.0, 20.0]
    g = _glb(out / e["file"])
    names = [n["name"] for n in g["nodes"]]
    assert names[0] == "unit" and {"lod0", "lod1", "lod2", "dm", "dm:HitHull"} <= set(names)
    assert models.Colours(pbo.FileSystem.of_folders([game / "Addons"]))("a3\\armor_f\\data\\body_co.paa") == pytest.approx(
        (200 / 255, 100 / 255, 50 / 255, 1.0))  # the texture's average colour tag
    hits = json.loads((out / "hit-parts.json").read_text(encoding="utf-8"))
    assert hits["format"] == "3dheat-hit-parts" and "HitHull" in hits["names"]
    code, text, _ = _run(capsys, "models", "--check", "--json", *common)
    assert code == 0 and json.loads(text)["models"] == 1
    # the extractors manager's verb, one JSON line a vehicle; a current model is left as it is
    monkeypatch.setenv("HEAT3D_LEVELS", str(tmp_path / "levels"))
    code, text, _ = _run(capsys, "extract", "--models", "--progress-json", "--install", str(game))
    events = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert code == 0 and events[0] == {"event": "start", "total": 1}
    assert events[1]["state"] == "ok" and events[1]["detail"] == "unchanged" and events[-1]["ok"] == 1


# ---- levels of detail, proxies and the 16-bit part limit (synthetic data only) ----------------------------------
def test_pick_chain_levels():
    # finest whole, the next level, then the first level after it with at least 600 triangles
    assert models.pick_chain([26925, 13411, 6090, 3180, 1322, 778, 278]) == [0, 1, 2]
    # a level with as many triangles as the finest is no coarser level: skipped
    assert models.pick_chain([5000, 5000, 2000, 900, 100]) == [0, 2, 3]
    # no later level reaches 600 triangles: the game's next level again rather than a stick figure
    assert models.pick_chain([4000, 1500, 400, 120]) == [0, 1, 1]
    # a small model whose next level is already under 600: the game's own levels as they are
    assert models.pick_chain([900, 500, 300]) == [0, 1, 2]
    assert models.pick_chain([1200]) == [0, 0, 0] and models.pick_chain([800, 800]) == [0, 0, 0]
    with pytest.raises(odol.OdolError):
        models.pick_chain([])


def _grid(n):
    """A strip of n quads: 2n + 2 distinct vertices, 2n triangles."""
    v = np.array([(x, y, 0.0) for x in range(n + 1) for y in (0, 1)], np.float32)
    t = np.array([tri for i in range(n) for tri in ((2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3))])
    return v, t, np.full((len(v), 4), 7, np.uint8)


def test_split_part_keeps_every_triangle():
    v, t, c = _grid(40_000)  # 80,002 vertices
    pieces = models.split_part(v, t, c)
    assert len(pieces) == 2 and all(len(pv) <= models.VERT_CAP for pv, *_rest in pieces)
    assert sum(len(pt) for _pv, pt, *_rest in pieces) == len(t)  # whole: nothing simplified or dropped
    tris = {tuple(sorted(map(tuple, tri))) for pv, pt, *_rest in pieces for tri in pv[pt].tolist()}
    assert tris == {tuple(sorted(map(tuple, tri))) for tri in v[t].tolist()}
    small = models.split_part(*_grid(10))
    assert len(small) == 1 and len(small[0][1]) == 20


def test_fit_splits_static_parts_and_takes_moving_ones_from_a_coarser_level():
    big, small = _grid(40_000), _grid(100)
    parts, notes = models._fit({"hull": big, "turret": big, "gun": small}, [{"turret": small}], air=False)
    assert sorted(parts) == ["gun", "hull", "hull.2", "turret"]
    assert len(parts["hull"][1]) + len(parts["hull.2"][1]) == len(big[1])
    assert parts["turret"][1] is small[1] and len(notes) == 2
    # an aircraft's landing gear moves (it folds away): never split into a second gear part
    parts, _n = models._fit({"gear": big}, [], air=True)
    assert "gear.2" not in parts and "gear" not in parts
    parts, _n = models._fit({"gear": big}, [], air=False)
    assert sorted(parts) == ["gear", "gear.2"]


def test_proxy_rules():
    keep = ["\\a3\\air_f_beta\\heli_transport_02\\main_rotor_center_f", "\\a3\\air_f_jets\\plane_fighter_01\\proxies\\ejection_seat_01_f",
            "\\a3\\boat_f\\boat_armed_01\\data\\boat_armed_01_minigun_proxy", "\\a3\\boat_f_gamma\\boat_civil_01\\glass_f"]
    assert [models.proxy_skip(p) for p in keep] == [""] * 4
    assert models.proxy_skip("\\a3\\data_f\\proxies\\crew_tank01\\commander").startswith("crew")
    assert models.proxy_skip("\\a3\\weapons_f\\dynamicloadout\\pylonpod_3x_missile_agm_02_f") == "loadout store"
    assert models.proxy_skip("\\a3\\weapons_f_epc\\ammo\\bomb_04_f") == "loadout store"
    assert models.proxy_skip("\\a3\\air_f\\data\\plane_flag_medium_inv_f") == "flag"
    assert models.proxy_skip("\\a3\\air_f_exp\\uav_03\\uav_03_rotor_main_blur") == "rotor blur"
    assert models.proxy_skip("\\a3\\data_f\\volumelightcar") == "light cone"
    assert models.proxy_skip("\\a3\\air_f_heli\\heli_transport_03\\heli_transport_03_damaged_rotor_1_f") == "damaged copy"


def test_coaxial_rotors_turn_opposite_ways():
    up = np.array([0.0, -1.0, 0.0])
    first = (np.array([0.0, 2.0, 0.0]), up, 1.0)
    # the second rotor on the same shaft, turned the other way by the game: its axis points the other way
    assert models._coaxial_axis(np.array([0.0, 3.0, 0.0]), up, -1.0, [first]).tolist() == [0.0, 1.0, 0.0]
    assert models._coaxial_axis(np.array([0.0, 3.0, 0.0]), up, 1.0, [first]).tolist() == [0.0, -1.0, 0.0]
    # a tandem rotor 10 m behind keeps its own axis
    assert models._coaxial_axis(np.array([0.0, 2.0, 10.0]), up, -1.0, [first]).tolist() == [0.0, -1.0, 0.0]


def test_build_places_the_vehicles_own_proxies():
    ident = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    seat = "\\a3\\test\\gun_proxy_f"
    m = odol.read_model(build_model(proxies=[
        (seat, ident + (0.0, -1.0, 10.0), 0, -1, 0),  # 10 m behind the centre (binarised z), its origin on the parent's
        ("\\a3\\weapons_f\\ammo\\missile_f", ident + (0.0, 0.0, 0.0), 0, -1, 0),  # a loadout store
        (seat, ident + (0.0, 0.0, -10.0), 0, 3, 0),  # on the bags' bone: hidden by default
        ("\\a3\\data_f\\proxies\\crew\\driver", ident + (0.0, 0.0, 0.0), 0, -1, 1),
    ]))
    proxy = odol.read_model(build_model())
    seen = []

    def load(path):
        seen.append(path)
        return proxy if path == seat else None

    b = models.build(m, _unit(_cfg()), lambda tex: (0.8, 0.4, 0.2, 1.0), {}, load=load)
    plain = models.build(odol.read_model(build_model()), _unit(_cfg()), lambda tex: (0.8, 0.4, 0.2, 1.0), {})
    hull = b.lods[0]["hull"][0]
    assert len(hull) > len(plain.lods[0]["hull"][0])
    # figure x = -binarised z: the proxy's hull (z -3..3 in its own frame) lies 10 m behind, at x -13..-7
    assert hull[:, 0].min() == pytest.approx(-13.0) and plain.lods[0]["hull"][0][:, 0].min() == pytest.approx(-3.0)
    assert seen == [seat]  # stores, crew and a hidden proxy are never read
    note = next(n for n in b.notes if n.startswith("left out of lod0"))
    assert "1 loadout store" in note and "1 hidden by default" in note and "1 crew" in note


class _Skeleton:
    """Just what `_turret_from_gun` reads of a model: bones (name, parent), animations, descendants."""

    def __init__(self, bones, anims):
        self.skeleton = bones
        self.anims = anims

    def descendants(self, bone):
        out, todo = set(), [bone]
        while todo:
            b = todo.pop()
            out.add(b)
            todo += [i for i, (_n, p) in enumerate(self.skeleton) if p == self.skeleton[b][0]]
        return out


def test_a_turret_drawing_nothing_takes_the_guns_own_moving_pieces():
    """The Mk6 mortar: its turret bone draws 9 vertices, tube, bipod and sight hang from the gun's bone; the bipod's
    legs (animated by the elevation, countering it) turn with the turret, the tube stays the gun. Before, the gun's
    parent turret was not drawn at all and the mortar never turned."""
    m = _Skeleton([("otocvez", ""), ("otochlaven", "otocvez"), ("legs", "otochlaven"), ("foot", "legs"),
                   ("tube", "otochlaven")], anims=[0, 1, 2])
    row = [(0, None), (1, None), (2, None)]
    explicit = {0: "turret", 1: "gun"}
    joints = {"turret": {"joint": "yaw"}, "gun": {"joint": "pitch", "parent": "turret"}}
    parts = {0: "turret", 1: "gun", 2: "gun", 3: "gun", 4: "gun"}
    notes = []
    models._turret_from_gun(m, row, {0: 9, 1: 500, 2: 1000, 3: 80, 4: 300}, explicit, parts, joints, notes)
    assert parts == {0: "turret", 1: "gun", 2: "turret", 3: "turret", 4: "gun"} and len(notes) == 1
    # A turret that draws itself keeps what it had.
    parts = {0: "turret", 1: "gun", 2: "gun", 3: "gun", 4: "gun"}
    models._turret_from_gun(m, row, {0: 900, 1: 500, 2: 1000, 3: 80, 4: 300}, explicit, parts, joints, [])
    assert parts[2] == "gun" and parts[3] == "gun"
