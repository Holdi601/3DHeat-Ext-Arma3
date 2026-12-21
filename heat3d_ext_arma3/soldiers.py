"""
Arma 3's soldiers for the model pack: one of the base game's own soldiers per side and role, dressed as the game
dresses it and standing as the game's rifle-ready stance poses it.

A soldier is put together the way the game does it: the class's `model` (the uniform with the body), the head its
identity gives (`CfgFaces`, the face's texture on the head's model), the helmet and vest of its `linkedItems` and its
`backpack`, each on the body's proxy for it and skinned to the man's skeleton by its own bone weights; the rifle on
the `weapon` proxy with the attachments its class links (optic, pointer, muzzle, bipod) on the rifle's own slot
proxies, and a launcher on the `launcher` proxy (on the back while the rifle is up, as in the game). Glasses, hair,
goggles and the holstered pistol are left out.

The pose is the first phase of the class's stand-with-rifle-raised state (`CfgMovesMaleSdr` >> `States` >>
`AmovPercMstpSrasWrflDnon`), read from the game's binarised animation (`rtm.py`). Its poses are the bones' moves
relative to their parent bone in the skeleton (`world(bone) = world(parent) . local(bone)`) and in the unbinarised
frame: the model's binarised frame is that one turned half a turn about the vertical, and a pose's rotation is
stored for row vectors (its quaternion is the column-vector rotation's inverse). Each vertex goes by its (up to four)
bones' weights; a rigid piece (the rifle, the launcher) by the bone its proxy hangs on.

The damage model (`dm`) is the man's hit points as the game finds them: per `HitPoints` class the points of its
`name` in the Hit-points level, posed like the body, as spheres of its `radius`, with the protection the worn vest
and helmet give that hit point (`HitpointsProtectionInfo`).

Besides the base game's NATO, CSAT and AAF, the official content's other factions (`FACTIONS`: Apex, Contact, the
FIA, Syndikat, the LDF, the Gendarmerie...) give their soldiers of the same roles, and the civilians theirs
(`CIVILIANS`), each standing as the game poses a man without a rifle.

Units are the classes themselves (`B_Soldier_SL_F`, as missions name them). A recording names a soldier only by side
and role, in its own words ("GPMG", "2IC", "Asst. MG"): `role_of` reads those words, and the base faction's soldier of
that side and role lists `arma3-soldier:<side>:<role>` among its names (`west`, `east`, `guer`, `civ`); a role the
install has no soldier for goes to the nearest one it has (`NEAREST`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

from .models import (FAR_MIN, Built, _float, _fit, _geometry, _hit_group, _octahedra, _tri_count, _visual, _weld,
                     hidden_textures, pick_chain, shape_path)
from .odol import Model, OdolError
from .rtm import Animation, quat_matrix

#: The recording sides, the class prefix of the side's own soldiers, the game's side number and the side's name.
SIDES = {"west": ("B", 1, "NATO"), "east": ("O", 0, "CSAT"), "guer": ("I", 2, "AAF")}

#: role -> (the class's name after the side's prefix, the pack's type words, the base game's display role)
ROLES = {
    "rifleman": ("Soldier_F", "soldier rifleman", "Rifleman"),
    "leader": ("Soldier_SL_F", "soldier squad leader", "Squad Leader"),
    "mg": ("Soldier_AR_F", "soldier machine gunner", "Autorifleman"),
    "medic": ("medic_F", "soldier medic", "Combat Life Saver"),
    "at": ("Soldier_LAT_F", "soldier anti-tank", "Rifleman (AT)"),
    "aa": ("Soldier_AA_F", "soldier anti-air", "Missile Specialist (AA)"),
    "engineer": ("engineer_F", "soldier engineer", "Engineer"),
    "officer": ("officer_F", "soldier officer", "Officer"),
    "explosive": ("soldier_exp_F", "soldier explosive specialist", "Explosive Specialist"),
    "gl": ("Soldier_GL_F", "soldier grenadier", "Grenadier"),
    "marksman": ("soldier_M_F", "soldier marksman", "Marksman"),
    "sniper": ("sniper_F", "soldier sniper", "Sniper"),
    "spotter": ("spotter_F", "soldier spotter", "Spotter"),
    "mgAssist": ("soldier_AAR_F", "soldier assistant machine gunner", "Asst. Autorifleman"),
    "mat": ("soldier_AT_F", "soldier missile specialist anti-tank", "Missile Specialist (AT)"),
    "repair": ("soldier_repair_F", "soldier repair specialist", "Repair Specialist"),
    "uav": ("soldier_UAV_F", "soldier uav operator", "UAV Operator"),
    "pilot": ("Pilot_F", "pilot", "Pilot"),
    "helipilot": ("helipilot_F", "pilot helicopter", "Helicopter Pilot"),
    "crew": ("crew_F", "crewman", "Crewman"),
}

#: The official content's other factions: class prefix -> (side, the faction's name where the game gives none). Their
#: soldiers have the base roles' class names after the prefix; a role the faction lacks is left out.
FACTIONS = {
    "B_T": ("west", "NATO (Pacific)"), "B_W": ("west", "NATO (Woodland)"), "B_CTRG": ("west", "CTRG"),
    "B_G": ("west", "FIA"), "B_GEN": ("west", "Gendarmerie"),
    "O_T": ("east", "CSAT (Pacific)"), "O_R": ("east", "Spetsnaz"), "O_G": ("east", "FIA"),
    "I_G": ("guer", "FIA"), "I_C": ("guer", "Syndikat"), "I_E": ("guer", "LDF"),
}

#: The civilians: role -> (class, type words, the role's name), the first the install has per role.
CIVILIANS = {
    "civilian": (("C_man_1", "C_man_polo_1_F", "C_Man_casual_1_F"), "civilian", "Civilian"),
    "journalist": (("C_journalist_F",), "civilian journalist", "Journalist"),
    "pilot": (("C_man_pilot_F",), "civilian pilot", "Pilot"),
}

#: A role the install has no soldier of for a side: the next one to stand in.
NEAREST = {"mgAssist": "rifleman", "spotter": "sniper", "sniper": "marksman", "marksman": "rifleman", "mat": "at",
           "repair": "engineer", "explosive": "engineer", "engineer": "rifleman", "uav": "rifleman",
           "helipilot": "pilot", "pilot": "crew", "crew": "rifleman", "journalist": "civilian", "officer": "leader",
           "leader": "rifleman", "mg": "rifleman", "medic": "rifleman", "at": "rifleman", "aa": "at", "gl": "rifleman"}

#: OCAP's role class of a soldier (each frame's `Leader`, `MG`...) -> the pack's role; a plain `Man` is what the slot says.
ROLE_CLASSES = {"leader": "leader", "officer": "officer", "mg": "mg", "medic": "medic", "at": "at", "aa": "aa",
                "engineer": "engineer", "explosivespecialist": "explosive", "gl": "gl", "sniper": "sniper",
                "marksman": "marksman", "pilot": "pilot", "crew": "crew"}

#: A recording's words for a role (a slot's text: "GPMG", "Asst. MG", "Coy Commander@Coy HQ"), the first that matches,
#: on the text before an `@` (the group); anything else is a rifleman. The 3DHeat viewer reads them the same way
#: (`armaUnits.ts` `arma3SoldierUnit`): change both together.
_GUNNER = r"\b(g?pmg|lmg|mg|ar|bar|auto.?rifleman|machine.?gunner)\b"
ROLE_WORDS: list[tuple[str, re.Pattern]] = [(k, re.compile(p, re.I)) for k, p in (
    ("mgAssist", r"\b(asst|assistant|ammo|ammunition)\b.*" + _GUNNER + r"|\b(g?pmg|lmg|mg|ar|auto.?rifleman)\b.*\b(asst|assistant)\b"),
    ("rifleman", r"\b(asst|assistant|ammo|ammunition)\b"),
    ("medic", r"\b(medic|cls|cmt\d?|ctm|corpsman|medical)\b"),
    ("uav", r"\b(uav|drone)\b"),
    ("helipilot", r"\b(heli|helicopter|rotary)\w*\b.*\bpilot\b|\bpilot\b.*\b(heli|helicopter|rotary)"),
    ("pilot", r"\bpilot\b"),
    ("crew", r"\b(crew|crewman|driver)\b"),
    ("leader", r"\b(commander|leader|sl|tl|ftl|[12]?ic|sgt|sergeant|cpl|corporal)\b"),
    ("officer", r"\b(officer|oc|wo[12]|lt|capt|captain|major)\b"),
    ("mg", _GUNNER),
    ("aa", r"\b(aa|anti.?air)\b"),
    ("mat", r"\b(mat|hat|missile|javelin|titan)\b"),
    ("at", r"\b([lr]?at|anti.?tank)\b"),
    ("engineer", r"\b(engineer|sapper|logistics)\b"),
    ("repair", r"\brepair\b"),
    ("explosive", r"\b(demo|demolitions?|explosives?)\b"),
    ("gl", r"\b(gl|grenadier)\b"),
    ("spotter", r"\b(spotter|observer)\b"),
    ("sniper", r"\bsniper\b"),
    ("marksman", r"\b(marksman|dmr)\b"),
)]

#: A recording's side words -> the pack's.
SIDE_WORDS = {"west": "west", "blufor": "west", "east": "east", "opfor": "east", "guer": "guer", "independent": "guer",
              "resistance": "guer", "indfor": "guer", "civ": "civ", "civilian": "civ"}


def role_of(text: str, side: str = "", slot: str = "") -> str:
    """The pack's role for a recording's role (OCAP's role class of the frame, `Leader`, `Man`..., or a slot's text,
    `Asst. MG@1-1` -> `mgAssist`) and its slot's text; a civilian is `civilian`, `pilot` or `journalist`."""
    text, slot = str(text or ""), str(slot or "")
    if SIDE_WORDS.get(side.lower(), side.lower()) == "civ":
        t = f"{text.split('@', 1)[0]} {slot.split('@', 1)[0]}"
        return ("pilot" if re.search(r"\bpilot\b", t, re.I)
                else "journalist" if re.search(r"\b(journalist|press|reporter)\b", t, re.I) else "civilian")
    cls = ROLE_CLASSES.get(text.strip().lower())
    if cls:
        return cls
    for words in (text, slot):
        hit = next((k for k, p in ROLE_WORDS if p.search(words.split("@", 1)[0])), None)
        if hit:
            return hit
    return "rifleman"


def recorded(side: str, text: str, slot: str = "") -> str:
    """The name a recording's side and role give the soldier to draw (`EAST`, `Man`, `GPMG` -> `arma3-soldier:east:mg`);
    "" for a side the pack has no soldiers of."""
    sd = SIDE_WORDS.get(str(side or "").lower().strip())
    return recorded_key(sd, role_of(text, sd, slot)) if sd else ""


def stand_ins(have: dict[str, set[str]]) -> dict[tuple[str, str], str]:
    """For each side and every role a recording can name, the role whose soldier is drawn: its own where the side has
    one, else the nearest (`NEAREST`) it has, else its first. `have`: side -> the roles of its base faction's soldiers."""
    out = {}
    for side, roles in have.items():
        every = (CIVILIANS if side == "civ" else ROLES)
        for role in every:
            r, seen = role, set()
            while r not in roles and r not in seen and r in NEAREST:
                seen.add(r)
                r = NEAREST[r]
            if r not in roles:  # nothing near: the side's first soldier
                r = next((k for k in every if k in roles), "")
            if r:
                out[(side, role)] = r
    return out

#: The state whose animation poses the soldiers: standing, rifle raised.
STANCE = "AmovPercMstpSrasWrflDnon"
#: Further stances written beside each soldier (`<id>_<stance>.glb`, listed in its `stances`): kneeling and prone,
#: rifle raised.
STANCES = {"crouch": "AmovPknlMstpSrasWrflDnon", "prone": "AmovPpneMstpSrasWrflDnon"}
#: A man without a rifle (a civilian) stands, kneels and lies as the game poses him unarmed.
UNARMED = "AmovPercMstpSnonWnonDnon"
UNARMED_STANCES = {"crouch": "AmovPknlMstpSnonWnonDnon", "prone": "AmovPpneMstpSnonWnonDnon"}
#: Its moves class where the soldier's class names none.
MOVES = "CfgMovesMaleSdr"

#: The body's proxies for what a soldier wears and carries (by the proxy's file name).
WORN = {"head": ("head_male", "head"), "helmet": ("headgear",), "vest": ("equipment", "vest"), "backpack": ("backpack",)}
#: A weapon's attachment slots: the weapon model's slot proxy -> the `LinkedItems` slot classes that fill it.
SLOTS = {"top": ("cowsslot",), "side": ("pointerslot",), "muzzle": ("muzzleslot",), "underbarrel": ("underbarrelslot",)}

#: The binarised frame is the model's own turned half a turn about the vertical.
_HALF = np.diag([-1.0, 1.0, -1.0])


@dataclass
class Soldier:
    id: str
    side: str  # west / east / guer
    role: str
    cls: object
    name: str  # display name
    notes: list[str] = field(default_factory=list)
    faction: str = ""
    words: str = ""
    #: The base faction's soldier, the one a recording's side and role name.
    base: bool = True
    stance: str = STANCE
    stances: dict = field(default_factory=lambda: dict(STANCES))


def _faction_name(game, cls, default: str) -> str:
    """The faction's name as the game shows it (`CfgFactionClasses`), else `default`."""
    fc = game.config.child("CfgFactionClasses")
    f = fc.child(str(cls.get("faction", "") or "")) if fc else None
    return (game.text(f.get("displayName", "")) if f else "") or default


def soldiers(game) -> list[Soldier]:
    """The soldier of each side and role that the install has: the base factions' (`SIDES`), the official content's
    other factions' (`FACTIONS`) and the civilians (`CIVILIANS`)."""
    cv = game.config.child("CfgVehicles")
    out: list[Soldier] = []
    if cv is None:
        return out

    def man(name: str):
        cls = cv.child(name)
        return cls if cls is not None and str(cls.get("model", "") or "").strip() else None

    def shown(cls) -> str:
        return game.text(cls.get("displayName", "")) or cls.name

    for side, (prefix, _num, faction) in SIDES.items():
        for role, (stem, words, _shown) in ROLES.items():
            cls = man(f"{prefix}_{stem}")
            if cls is not None:
                out.append(Soldier(cls.name, side, role, cls, shown(cls), faction=faction, words=words))
    for prefix, (side, faction) in FACTIONS.items():
        for role, (stem, words, _shown) in ROLES.items():
            cls = man(f"{prefix}_{stem}")
            if cls is not None and all(s.id.lower() != cls.name.lower() for s in out):
                out.append(Soldier(cls.name, side, role, cls, shown(cls), faction=_faction_name(game, cls, faction),
                                   words=words, base=False))
    for role, (names, words, _shown) in CIVILIANS.items():
        cls = next((c for c in map(man, names) if c is not None), None)
        if cls is not None:
            out.append(Soldier(cls.name, "civ", role, cls, shown(cls), faction="Civilians", words=words,
                               stance=UNARMED, stances=dict(UNARMED_STANCES)))
    return out


def recorded_names(found: list[Soldier]) -> dict[str, list[str]]:
    """Soldier id -> the `arma3-soldier:<side>:<role>` names it stands for: its own, and the roles its side's base
    faction has no soldier of that it is the nearest to."""
    base = [s for s in found if s.base]
    have: dict[str, set[str]] = {}
    for s in base:
        have.setdefault(s.side, set()).add(s.role)
    by = {(s.side, s.role): s.id for s in base}
    out: dict[str, list[str]] = {}
    for (side, role), drawn in sorted(stand_ins(have).items()):
        out.setdefault(by[(side, drawn)], []).append(recorded_key(side, role))
    return out


def recorded_key(side: str, role: str) -> str:
    """The name a recording's side and role give a soldier (`arma3-soldier:west:leader`)."""
    return f"arma3-soldier:{side}:{role}"


# ---- the pose ----------------------------------------------------------------------------------------------------
def pose_matrices(model: Model, anim: Animation, phase: int = 0) -> np.ndarray:
    """Per skeleton bone of `model` the 4x4 matrix its vertices move by (in the binarised frame, the binariser's
    centre added back): its parent's, then its own pose; a bone the animation lacks follows its parent."""
    n = len(model.skeleton)
    index = {b: i for i, (b, _p) in enumerate(model.skeleton)}
    local = np.tile(np.eye(4), (n, 1, 1))
    for i, (b, _p) in enumerate(model.skeleton):
        k = anim.bone(b)
        if k < 0:
            continue
        local[i, :3, :3] = _HALF @ quat_matrix(anim.rotations[phase, k]).T @ _HALF
        local[i, :3, 3] = _HALF @ anim.translations[phase, k]
    world: list[np.ndarray | None] = [None] * n

    def walk(i: int, depth: int = 0) -> np.ndarray:
        if world[i] is None:
            p = index.get(model.skeleton[i][1], -1)
            if p < 0 or p == i or depth > n:
                world[i] = local[i]
            else:
                world[i] = walk(p, depth + 1) @ local[i]
        return world[i]

    return np.array([walk(i) for i in range(n)]) if n else np.zeros((0, 4, 4))


def skin(points: np.ndarray, bones: np.ndarray, weights: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """Points (n, 3) moved by their bones' (n, 4; -1 none) matrices by weight (n, 4); a point without bones stays."""
    out = np.zeros_like(points, dtype=np.float64)
    tot = np.zeros(len(points))
    for j in range(bones.shape[1]):
        b = bones[:, j]
        ok = b >= 0
        if not ok.any():
            continue
        m = mats[np.where(ok, b, 0)]
        moved = np.einsum("nij,nj->ni", m[:, :3, :3], points) + m[:, :3, 3]
        w = np.where(ok, weights[:, j], 0.0)
        out += moved * w[:, None]
        tot += w
    still = tot <= 1e-6
    out[still] = points[still]
    out[~still] /= tot[~still, None]
    return out


def stance_file(game, cls, stance: str = STANCE) -> str:
    """The file of the class's animation for a move state (default: standing, rifle raised); "" where none."""
    moves = str(cls.get("moves", "") or MOVES)
    mv = game.config.child(moves) or game.config.child(MOVES)
    st = mv.child("States") if mv else None
    state = st.child(stance) if st else None
    return str(state.get("file", "") or "").strip("\\").lower() if state else ""


def stance_animation(game, cls, stance: str = STANCE) -> tuple[Animation, str]:
    """The class's animation for a move state (default: standing, rifle raised) and its file."""
    from .rtm import read_rtm

    path = stance_file(game, cls, stance)
    if not path:
        raise OdolError(f"no {stance} animation in {cls.get('moves', '') or MOVES}")
    return read_rtm(game.fs.read(path)), path


# ---- what the soldier wears and carries -------------------------------------------------------------------------
def _model_path(p) -> str:
    return shape_path(str(p or "")) if str(p or "").strip() else ""


def _item(game, name: str):
    cw = game.config.child("CfgWeapons")
    return cw.child(name) if cw and name else None


def _hidden(cls) -> dict[str, str]:
    """A class's hidden selections with their textures; one given no texture shows nothing (a squad's insignia)."""
    out = hidden_textures(cls)
    for s in (cls.get("hiddenSelections") or []):
        if isinstance(s, str) and s.lower() not in out:
            out[s.lower()] = ""
    return out


def worn(game, cls) -> dict[str, tuple[str, dict, dict, object]]:
    """What a soldier wears: part -> (model path, hidden selections' textures, textures put in place, its class)."""
    out: dict[str, tuple[str, dict, dict, object]] = {}
    for it in (cls.get("linkedItems") or []):
        c = _item(game, it) if isinstance(it, str) else None
        info = c.child("ItemInfo") if c else None
        t = info.get("type") if info else None
        if t not in (605, 701):
            continue
        part = "helmet" if t == 605 else "vest"
        path = _model_path(info.get("uniformModel") or c.get("model"))
        if path and part not in out:
            out[part] = (path, _hidden(c), {}, c)
    bp = str(cls.get("backpack", "") or "")
    cv = game.config.child("CfgVehicles")
    bcls = cv.child(bp) if cv and bp else None
    if bcls is not None and _model_path(bcls.get("model")):
        out["backpack"] = (_model_path(bcls.get("model")), _hidden(bcls), {}, bcls)
    face = _face(game, cls)
    if face is not None:
        heads = game.config.child("CfgHeads")
        head = heads.child(str(face.get("head", ""))) if heads else None
        path = _model_path(head.get("model")) if head else ""
        tex = str(face.get("texture", "") or "").strip("\\").lower()
        if path:
            out["head"] = (path, {}, {"face": tex} if tex else {}, face)
    return out


def _face(game, cls):
    """The first face (by class name) of the soldier's face type that its identity allows."""
    faces = game.config.child("CfgFaces")
    group = faces.child(str(cls.get("faceType", "") or "Man_A3")) if faces else None
    kinds = [x.lower() for x in (cls.get("identityTypes") or []) if isinstance(x, str)]
    if group is None:
        return None
    for f in sorted(group.children(), key=lambda c: c.name.lower()):
        ids = [x.lower() for x in (f.get("identityTypes") or []) if isinstance(x, str)]
        if f.get("head") and f.get("texture") and any(k in ids for k in kinds):
            return f
    return None


def _weapon_kind(c) -> str:
    names = [n.lower() for n in c.ancestors()] + [c.name.lower()]
    if any(n in ("launcher", "launcher_base_f") for n in names):
        return "launcher"
    if any(n in ("pistol", "pistol_base_f") for n in names):
        return "pistol"
    if any(n in ("rifle", "rifle_base_f", "rifle_long_base_f") for n in names):
        return "rifle"
    return ""


def carried(game, cls) -> dict[str, tuple[str, dict[str, str], object]]:
    """The rifle and the launcher: part -> (model path, slot -> attachment model path, its class)."""
    out: dict[str, tuple[str, dict[str, str], object]] = {}
    for w in (cls.get("weapons") or []):
        c = _item(game, w) if isinstance(w, str) else None
        if c is None:
            continue
        kind = _weapon_kind(c)
        if kind not in ("rifle", "launcher") or kind in out:
            continue
        path = _model_path(c.get("model"))
        if not path:
            continue
        slots: dict[str, str] = {}
        li = c.child("LinkedItems")
        for s in (li.children() if li else []):
            slot = str(s.get("slot", "") or "").lower()
            ic = _item(game, str(s.get("item", "") or ""))
            mp = _model_path(ic.get("model")) if ic else ""
            for proxy, names in SLOTS.items():
                if slot in names and mp:
                    slots[proxy] = mp
        out[kind] = (path, slots, c)
    return out


def protection(worn_items: dict) -> dict[str, dict]:
    """hit point (lower case) -> the armour and pass-through the worn vest and helmet give it, with the item."""
    out: dict[str, dict] = {}
    for part in ("vest", "helmet"):
        if part not in worn_items:
            continue
        c = worn_items[part][3]
        info = c.child("ItemInfo") if c else None
        hp = info.child("HitpointsProtectionInfo") if info else None
        for h in (hp.children() if hp else []):
            name = str(h.get("hitpointName", "") or "").lower()
            if not name:
                continue
            e = {"item": c.name}
            if h.get("armor") is not None:
                e["armor"] = round(_float(h.get("armor")), 3)
            if h.get("passThrough") is not None:
                e["passThrough"] = round(_float(h.get("passThrough")), 3)
            out[name] = e
    return out


# ---- putting it together ----------------------------------------------------------------------------------------
@dataclass
class _Piece:
    model: Model
    hide: dict
    retex: dict
    rigid_bone: int  # the body's bone a rigid piece follows; -1: skinned by its own weights
    place: list  # (rotation 3x3 as stored, position, the centre of the frame it maps from), the piece's first
    name: str


def _proxy(level, *names: str):
    """A body level's proxy whose file name is one of `names`: (rotation, position, bone), or None."""
    for path, tr, _sel, bone, _sec in level.proxies:
        stem = path.replace("/", "\\").lower().rsplit("\\", 1)[-1]
        if stem in names:
            a = np.asarray(tr, np.float64)
            return a[:9].reshape(3, 3), a[9:], bone
    return None


def build_soldier(game, s: Soldier, colours, read, stance: str | None = None) -> tuple[Built, dict]:
    """One soldier: its parts per level (one `hull` part, posed), its damage model and what it is made of (with
    `rig`: its joints in the pose, rig.py). `read` gives a model by its path (None: not in the install); `stance` the
    move state whose animation poses it."""
    stance = stance or s.stance
    body = read(shape_path(str(s.cls.get("model", ""))))
    if body is None:
        raise OdolError(f"no model for {s.id}")
    anim, anim_file = stance_animation(game, s.cls, stance)
    mats = pose_matrices(body, anim)
    bindex = {b: i for i, (b, _p) in enumerate(body.skeleton)}
    vis = _visual(body)
    if not vis:
        raise OdolError("no visual level of detail")
    items = worn(game, s.cls)
    arms = carried(game, s.cls)
    made = {"animation": anim_file, "body": shape_path(str(s.cls.get("model", "")))}
    notes: list[str] = []

    def pieces(level) -> list[_Piece]:
        out = [_Piece(body, _hidden(s.cls), {}, -1, [], "body")]
        for part, (path, hide, retex, _c) in items.items():
            m = read(path)
            px = _proxy(level, *WORN[part])
            if m is None or px is None:
                notes.append(f"{part}: {'no proxy' if m is not None else 'not in the install'} ({path})")
                continue
            if part == "head" and retex.get("face"):
                own = {t.lower() for L in [m.lod(i) for i in _visual(m)[:1]] for t in L.textures if t}
                retex = {t: retex["face"] for t in own if re.search(r"\\heads\\data\\[^\\]*_co\.paa$", t)}
            out.append(_Piece(m, hide, retex, -1, [(px[0], px[1], m.centre)], part))
            made[part] = path
        for part, (path, slots, _c) in arms.items():
            m = read(path)
            px = _proxy(level, "weapon" if part == "rifle" else "launcher")
            if m is None or px is None or px[2] < 0:
                notes.append(f"{part}: not placed ({path})")
                continue
            out.append(_Piece(m, {}, {}, px[2], [(px[0], px[1], m.centre)], part))
            made[part] = path
            for slot, ap in slots.items():
                am = read(ap)
                wl = m.lod(_visual(m)[0]) if _visual(m) else None
                spx = _proxy(wl, slot) if wl is not None else None
                if am is None or spx is None:
                    continue
                out.append(_Piece(am, {}, {}, px[2], [(spx[0], spx[1], am.centre), (px[0], px[1], m.centre)],
                                  f"{part}:{slot}"))
                made[f"{part}:{slot}"] = ap
        return out

    def level(r: int):
        # (where the worn and carried pieces go: the finest level's proxies; coarser levels leave some out)
        L = body.lod(vis[0])
        vs, ts, cs, uvs, ls = [], [], [], [], []
        base = 0
        for pc in pieces(L):
            pv = _visual(pc.model)
            if not pv:
                continue
            li = pv[min(r, len(pv) - 1)]
            geo = _geometry(pc.model, li, {}, colours, pc.hide, set(), None, r, retex=pc.retex)
            if not len(geo.t):
                continue
            # into the body's binarised frame with its centre added back: the frame the pose works in
            if pc.model is body:
                pts = geo.v + body.centre
            else:
                pts = _nested(geo.v, pc, body)
            if pc.rigid_bone >= 0:
                bones = np.full((len(pts), 1), pc.rigid_bone, np.int64)
                weights = np.ones((len(pts), 1), np.float32)
            else:
                bones, weights = _weights(pc.model, li, geo.src, bindex)
            posed = skin(pts, bones, weights, mats)
            if r == 0 and pc.name in ("body", "head"):
                skinned.append((posed, bones, weights))  # the man himself (not his vest's or backpack's weights)
            vs.append(posed)
            ts.append(geo.t + base)
            cs.append(geo.c)
            uvs.append(geo.uv)
            ls.append(geo.look)
            base += len(posed)
        if r == 0 and skinned:
            try:
                joints.update(_rig(body, skinned, stance))
            except Exception as exc:  # noqa: BLE001 - no rig: the soldier is still written
                notes.append(f"rig: not found ({type(exc).__name__}: {exc})")
        if not vs:
            return {}
        v = np.concatenate(vs)
        fig = _figure(v).astype(np.float32)
        w = _weld(fig, np.concatenate(ts), np.concatenate(cs), np.concatenate(uvs), np.concatenate(ls))
        return {"hull": w} if len(w[1]) else {}

    built: list[dict] = []
    tris: list[int] = []
    joints: dict = {}
    skinned: list = []
    for r in range(len(vis)):
        built.append(level(r))
        tris.append(_tri_count(built[-1]))
        rest = [i for i in range(1, len(tris)) if tris[i] < tris[0]]
        if rest and any(i > rest[0] and tris[i] < tris[rest[0]] for i in rest):
            break
    chosen = pick_chain(tris, FAR_MIN)
    lods = []
    for slot, r in enumerate(chosen):
        parts, fit_notes = _fit(built[r], [b for b in built[r + 1:]], False)
        notes += [f"lod{slot}: {x}" for x in fit_notes]
        lods.append(parts)
    vol = 0.0
    for v, t, *_rest in lods[0].values():
        a, b, c = v[t[:, 0]].astype(np.float64), v[t[:, 1]].astype(np.float64), v[t[:, 2]].astype(np.float64)
        vol += float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
    if vol < 0:
        lods = [{p: (x[0], x[1][:, ::-1].copy(), *x[2:]) for p, x in parts.items()} for parts in lods]
    dm = soldier_dm(body, s.cls, mats, protection(items))
    allv = np.concatenate([x[0] for x in lods[0].values()]) if lods and lods[0] else np.zeros((1, 3), np.float32)
    box = (allv.min(0), allv.max(0))
    made["notes"] = sorted(set(notes))
    made["rig"] = joints.get("rig")
    return Built(lods, {}, dm, box, sorted(set(notes)), [vis[r] for r in chosen]), made


def _figure(v: np.ndarray) -> np.ndarray:
    """The binarised frame (+ centre) -> the figure frame (x forward, y up, z right)."""
    return np.stack([-v[:, 2], v[:, 1], -v[:, 0]], axis=1)


def _rig(body: Model, skinned: list, stance: str) -> dict:
    """{"rig": the soldier's rig, or None}: the joints where the body's segments share skinned vertices (the model
    stores no joint positions: its animations move vertices), posed; armed (the rifle in both hands). `skinned`:
    (posed points, bones, weights) of each piece skinned to the body's skeleton (the uniform, the head)."""
    from . import rig

    k = max(b.shape[1] for _p, b, _w in skinned)
    posed = np.concatenate([p for p, _b, _w in skinned])
    bones = np.concatenate([np.pad(b, ((0, 0), (0, k - b.shape[1])), constant_values=-1) for _p, b, _w in skinned])
    weights = np.concatenate([np.pad(w, ((0, 0), (0, k - w.shape[1]))) for _p, _b, w in skinned])
    names = [b for b, _p in body.skeleton]
    index = {b.lower(): i for i, b in enumerate(names)}
    parents = [index.get(str(p).lower(), -1) for _b, p in body.skeleton]
    pts, used = rig.points_from_skin(_figure(posed), bones, weights, names, parents)
    return {"rig": rig.rig_block(pts, used, pose=stance, armed=True)}


def _nested(v: np.ndarray, pc: _Piece, body: Model) -> np.ndarray:
    """A piece's points into the body's binarised frame (+ its centre), through each transform in turn (an
    attachment: its slot on the weapon, then the weapon's proxy on the body)."""
    p = v.astype(np.float64)
    for rot, at, centre in pc.place:
        p = (p + centre) @ rot + at
    return p + body.centre


def _weights(model: Model, li: int, src: np.ndarray, bindex: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """A skinned piece's vertices' bones as the body's skeleton numbers them (by name), with their weights."""
    L = model.lod(li)
    n = len(src)
    if L.skin is None or not len(model.skeleton):
        return np.full((n, 1), -1, np.int64), np.zeros((n, 1), np.float32)
    own = np.array([bindex.get(b, -1) for b, _p in model.skeleton] + [-1], np.int64)
    s = np.where(src[:, None] >= 0, L.skin[np.maximum(src, 0)], -1)
    w = np.where(src[:, None] >= 0, L.skin_w[np.maximum(src, 0)], 0.0).astype(np.float32)
    b = own[np.where(s >= 0, s, len(model.skeleton))]
    w = np.where(b >= 0, w, 0.0)
    return b, w


def soldier_dm(body: Model, cls, mats: np.ndarray, worn_prot: dict) -> list:
    """`dm`: per hit point with a radius, spheres about its points in the Hit-points level, posed."""
    hi = body.find("hit points")
    if hi is None:
        return []
    H = body.lod(hi)
    hp = cls.child("HitPoints")
    out = []
    armor = _float(cls.get("armor", 0.0))
    for h in (hp.children() if hp else []):
        r = _float(h.get("radius", 0.0))
        sel = H.selections.get(str(h.get("name", "") or "").lower())
        if r <= 0 or sel is None or not len(sel.vertices):
            continue
        pv = sel.vertices[sel.vertices < len(H.vertices)][:400]
        pts = H.vertices[pv].astype(np.float64) + body.centre
        if H.skin is not None:
            pts = skin(pts, H.skin[pv], H.skin_w[pv], mats)
        fig = np.stack([-pts[:, 2], pts[:, 1], -pts[:, 0]], axis=1).astype(np.float32)
        v, f = _octahedra(fig, max(0.03, r))
        a = _float(h.get("armor", 1.0), 1.0)
        extras = {"group": _person_group(h.name), "hp": round(a * armor if a > 0 else -a, 2), "armor": round(a, 3),
                  "radius": round(r, 3), "passThrough": round(_float(h.get("passThrough", 0.0)), 3),
                  "selection": str(h.get("name", "")), "part": "hull", "zone": "spheres"}
        prot = worn_prot.get(h.name.lower())
        if prot:
            extras["worn"] = prot
        out.append((h.name, v, f, extras))
    return out


def _person_group(name: str) -> str:
    n = name.lower()
    for pat, g in (("head|face|neck", "head"), ("chest|diaphragm|abdomen|pelvis|body", "torso"), ("arm|hand", "arms"),
                   ("leg", "legs")):
        if re.search(pat, n):
            return g
    return _hit_group(name)


# ---- the pack --------------------------------------------------------------------------------------------------
#: Bumped when what a soldier's file holds changes (part of each soldier's key).
SOLDIER_FORMAT = 2


def soldier_key(game, s: Soldier, read_bytes) -> str:
    """What makes a soldier's file current: its pieces' and its animation's bytes, its textures and the formats."""
    from .models import FORMAT_VERSION

    items = worn(game, s.cls)
    arms = carried(game, s.cls)
    files = [shape_path(str(s.cls.get("model", "")))]
    files += [items[k][0] for k in sorted(items)]
    for k in sorted(arms):
        files.append(arms[k][0])
        files += [arms[k][1][x] for x in sorted(arms[k][1])]
    for st in (s.stance, *s.stances.values()):
        path = stance_file(game, s.cls, st)
        if path:  # (no animation: the build fails and says so)
            files.append(path)
    sums = [(f, read_bytes(f)) for f in files]
    payload = [sums, sorted(_hidden(s.cls).items()), sorted((k, sorted(v[1].items()), sorted(v[2].items()))
                                                             for k, v in items.items()),
               s.side, s.role, s.faction, FORMAT_VERSION, SOLDIER_FORMAT]
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def soldier_hits(cls) -> dict:
    hp = cls.child("HitPoints")
    return {h.name: {"selection": str(h.get("name", "")), "armor": round(_float(h.get("armor", 1.0), 1.0), 3),
                     "radius": round(_float(h.get("radius", 0.0)), 3),
                     "passThrough": round(_float(h.get("passThrough", 0.0)), 3), "group": _person_group(h.name)}
            for h in (hp.children() if hp else [])}


def export_soldiers(game, out, source: str, index: dict, colours, wanted: set[str] | None, force: bool, report: dict,
                    hit_doc: dict, log=print) -> list[Soldier]:
    """Writes the soldiers' files into the pack in `out` and their entries into `index` (only those not current,
    unless `force`); returns the soldiers the install has."""
    from .models import write_glb
    from .odol import read_model

    found = soldiers(game)
    stands_for = recorded_names(found)
    # (the id `soldiers` asks for all of them)
    todo = [s for s in found if wanted is None or "soldiers" in wanted or s.id.lower() in wanted]
    cache: dict[str, Model | None] = {}
    sums: dict[str, str] = {}

    def read_bytes(path: str) -> str:
        if path not in sums:
            try:
                sums[path] = hashlib.sha1(game.fs.read(path)).hexdigest()[:16]
            except Exception:  # noqa: BLE001 - a missing piece is part of what the key says
                sums[path] = ""
        return sums[path]

    def read(path: str) -> Model | None:
        if path not in cache:
            try:
                cache[path] = read_model(game.fs.read(path)) if game.fs.index.get(path) is not None else None
            except Exception:  # noqa: BLE001 - a piece that does not read is left out, the soldier is still drawn
                cache[path] = None
        return cache[path]

    for s in todo:
        try:
            key = soldier_key(game, s, read_bytes)
            have = index["units"].get(s.id)
            if (have and not force and have.get("key") == key and have.get("source") == source
                    and (out / have["file"]).is_file()):
                report["unchanged"].append(s.id)
                hit_doc[s.id] = have.get("hits", {})
                continue
            b, made = build_soldier(game, s, colours, read)
            fname = f"{re.sub(r'[^a-z0-9_-]+', '_', s.id.lower())}.glb"
            lo, hi = b.box
            words = s.words
            faction = s.faction
            meta = {"unit": s.id, "kind": "soldier", "domain": "person", "type": words, "model": made["body"],
                    "anchor": "ground", "box": [round(float(x), 4) for x in (*lo, *hi)],
                    "length": round(float(hi[0] - lo[0]), 3), "width": round(float(hi[2] - lo[2]), 3),
                    "height": round(float(hi[1] - lo[1]), 3), "parts": sorted(b.lods[0]),
                    "tris": [sum(len(x[1]) for x in parts.values()) for parts in b.lods], "sourceLods": b.source_lods,
                    "dm": len(b.dm), "notes": b.notes, "role": s.role, "pose": s.stance,
                    "worn": {k: v for k, v in made.items() if k not in ("notes", "body", "rig")}}
            size = write_glb(out / fname, b, meta, {"source": source, "version": 1, "game": "arma3",
                                                    "gameBuild": game.install.build, "unit": s.id, "scale": 1},
                             looks=colours)
            report["bytes"] += size
            stances: dict[str, str] = {}
            for name, st in s.stances.items():
                try:
                    sb, _sm = build_soldier(game, s, colours, read, st)
                except Exception as exc:  # noqa: BLE001 - a stance that does not build: the soldier stands
                    b.notes.append(f"{name}: not built ({type(exc).__name__}: {exc})")
                    continue
                sname = f"{fname[:-4]}_{name}.glb"
                slo, shi = sb.box
                smeta = {**meta, "pose": st, "stance": name, "box": [round(float(x), 4) for x in (*slo, *shi)],
                         "length": round(float(shi[0] - slo[0]), 3), "width": round(float(shi[2] - slo[2]), 3),
                         "height": round(float(shi[1] - slo[1]), 3),
                         "tris": [sum(len(x[1]) for x in parts.values()) for parts in sb.lods], "dm": len(sb.dm)}
                report["bytes"] += write_glb(out / sname, sb, smeta,
                                             {"source": source, "version": 1, "game": "arma3",
                                              "gameBuild": game.install.build, "unit": s.id, "scale": 1}, looks=colours)
                stances[name] = sname
            entry = {k: v for k, v in meta.items() if k != "unit"}
            if made.get("rig"):
                entry["rig"] = made["rig"]
            if stances:
                entry["stances"] = stances
            entry.update({"file": fname, "key": key, "gameBuild": game.install.build, "source": source,
                          "name": f"{faction} {s.name}", "displayName": s.name, "side": s.side,
                          "names": [*stands_for.get(s.id, []), f"{faction} {s.name}"], "hits": soldier_hits(s.cls)})
            hit_doc[s.id] = entry["hits"]
            index["units"][s.id] = entry
            report["ok"].append(s.id)
            if log:
                log(f"  soldier {s.id} ({s.side} {s.role}) tris {entry['tris']} dm {entry['dm']}")
        except Exception as exc:  # noqa: BLE001 - one soldier failing never stops the others
            report["failed"][s.id] = f"{type(exc).__name__}: {exc}"
            if log:
                log(f"  {s.id}: FAILED {exc}")
    for s in found:  # the names a recording gives follow what the install has, also for soldiers left as they were
        e = index["units"].get(s.id)
        if e is not None:
            e["names"] = [*stands_for.get(s.id, []), *(n for n in e.get("names", []) if not n.startswith("arma3-soldier:"))]
    return found


def check_soldiers(game, out, source: str, have: dict) -> tuple[list[str], list[str], int]:
    """(missing, outdated, how many the install has) of the soldiers, writing nothing."""
    sums: dict[str, str] = {}

    def read_bytes(path: str) -> str:
        if path not in sums:
            try:
                sums[path] = hashlib.sha1(game.fs.read(path)).hexdigest()[:16]
            except Exception:  # noqa: BLE001
                sums[path] = ""
        return sums[path]

    missing, outdated = [], []
    found = soldiers(game)
    for s in found:
        e = have.get(s.id)
        if e is None or not (out / e.get("file", "")).is_file():
            missing.append(s.id)
        elif e.get("key") != soldier_key(game, s, read_bytes) or e.get("source") != source:
            outdated.append(s.id)
    return missing, outdated, len(found)


__all__ = ["CIVILIANS", "FACTIONS", "ROLES", "SIDES", "Soldier", "build_soldier", "check_soldiers", "export_soldiers",
           "pose_matrices", "recorded", "recorded_key", "recorded_names", "role_of", "skin", "soldiers", "stance_animation",
           "stand_ins"]
