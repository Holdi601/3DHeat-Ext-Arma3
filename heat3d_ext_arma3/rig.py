"""
A person's `rig` block for `model-pack.json`: the joint centres of the pose its `.glb` is written in, so the viewer
can bend the figure at its own hips, knees, shoulders and elbows.

    "rig": {"format": 1, "pose": "idle" | "tpose" | "apose" | <the game's sequence>, "armed": bool,
            "points": {<joint>: [x, y, z], ...}, "bones": {<joint>: <the game's bone>}}

Points are metres in the pack's figure frame (x forward, y up, z right; the figure's left is -z), in the frame of the
unit's finest level. The joints (`JOINTS`): pelvis, spine (the waist), neck, head (the skull's base) and per side hip,
knee, ankle, shoulder, elbow and wrist.

Two ways to find them, both from the game's own skeleton:

- `points_from_bones`: a skeleton whose bones start at the joints (Source 2: `thigh_L` starts at the hip, `knee_L` at
  the knee): each joint is its bone's origin.
- `points_from_skin`: a skeleton whose bones carry no position of their own (Arma 3's: its animations move the
  vertices, the model stores no joints): each joint is where the two body segments it joins share vertices (the
  weighted centre of the vertices skinned to both).

A skeleton that is not a person's (a horse, a dragon, a turret) or whose sides do not come out left on the left is
given no rig (`rig_block` returns None): the viewer then bends the figure by its box.

This file is the same in every 3DHeat extractor that writes people (Dota, CS2, Arma 3).
"""

from __future__ import annotations

import re

import numpy as np

FORMAT = 1
JOINTS = ("pelvis", "spine", "neck", "head", "hip_l", "knee_l", "ankle_l", "hip_r", "knee_r", "ankle_r",
          "shoulder_l", "elbow_l", "wrist_l", "shoulder_r", "elbow_r", "wrist_r")
#: Without these the figure is not drawn as a person.
REQUIRED = ("head", "hip_l", "knee_l", "ankle_l", "hip_r", "knee_r", "ankle_r",
            "shoulder_l", "elbow_l", "wrist_l", "shoulder_r", "elbow_r", "wrist_r")

#: A bone's name (lower case, side and numbers taken out, words joined) -> the body segment it starts; the first
#: name of a segment that the skeleton has wins.
SEGMENT_NAMES = {
    "pelvis": ("pelvis", "hips", "hip"),
    "spine": ("spine", "chest", "torso"),
    "neck": ("neck",),
    "head": ("head",),
    "thigh": ("thigh", "upleg", "legupper", "upperleg", "hip", "femur"),
    "shin": ("knee", "calf", "leglower", "lowerleg", "shin", "leg"),
    "foot": ("ankle", "foot"),
    "upperarm": ("bicep", "armupper", "upperarm", "uparm", "arm", "humerus"),
    "forearm": ("elbow", "forearm", "armlower", "lowerarm"),
    "hand": ("wrist", "hand"),
}
#: Segments of one side, and the joint at their start.
SIDED = {"thigh": "hip", "shin": "knee", "foot": "ankle", "upperarm": "shoulder", "forearm": "elbow", "hand": "wrist"}
CENTRE = {"pelvis": "pelvis", "spine": "spine", "neck": "neck", "head": "head"}
#: Words that only prefix a skeleton's bone names.
PREFIXES = {"bip", "bip01", "valvebiped", "mixamorig", "def", "jnt", "bone", "b", "c"}
#: Helper bones that lie on a segment without starting it (twist and roll bones, end markers, IK targets).
HELPERS = {"roll", "twist", "helper", "end", "nub", "ik", "fk", "pole", "target", "offset", "attach", "aux", "jiggle",
           "fix", "adjust", "corrective", "null"}
SIDE_WORDS = {"l": "l", "left": "l", "lt": "l", "lf": "l", "r": "r", "right": "r", "rt": "r"}
#: Words that only end a skeleton's bone names (`LeftArm1_JNT`).
SUFFIXES = {"jnt", "joint", "bone"}
#: A limb drawn as one numbered chain (`LeftArm0_JNT` .. `LeftArm3_JNT`, `LfLeg0_JNT` ..): the joints its bones start
#: at, by their order along the chain; an arm of four or more begins with its collar bone.
CHAINS = {"arm": (("shoulder", "elbow", "wrist"), 4), "leg": (("hip", "knee", "ankle"), 99)}


def words(name: str) -> list[str]:
    """A bone's name as lower-case words: split at separators, camel case, digits and a leading left/right."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    s = re.sub(r"([A-Za-z])(\d)|(\d)([A-Za-z])", lambda m: " ".join(x for x in m.groups() if x), s)
    out = []
    for w in re.split(r"[^a-z0-9]+", s.lower()):
        # a side glued on in lower case (Arma 3's binarised `leftupleg`)
        m = re.match(r"^(left|right)(.+)$", w)
        out += [m.group(1), m.group(2)] if m else [w] if w else []
    return out


def classify(name: str, *, helpers_join: bool = False) -> tuple[str, str, int, int] | None:
    """
    (segment, side "l"/"r"/"", number, rank) of a bone, or None where it starts no body segment. The number orders
    the bones of one segment (`spine_0` before `spine_2`; none = -1), the rank its name among the segment's names
    (`SEGMENT_NAMES`). With `helpers_join` a twist or roll bone counts as part of its segment (`LeftArmRoll` -> upper
    arm), for skinning; else it starts nothing.
    """
    side, num, rest = "", -1, []
    for w in words(name):
        if w in SIDE_WORDS:
            side = SIDE_WORDS[w]
        elif w.isdigit():
            num = int(w) if num < 0 else num
        elif w in PREFIXES and not rest:
            continue
        elif w not in SUFFIXES:
            rest.append(w)
    if any(w in HELPERS for w in rest):
        if not helpers_join:
            return None
        rest = [w for w in rest if w not in HELPERS]
    base = "".join(rest)
    for seg, names in SEGMENT_NAMES.items():
        if base in names and (seg in SIDED) == bool(side):
            return seg, side, num, names.index(base)
    return None


def joint_of(seg: str, side: str) -> str:
    return CENTRE[seg] if seg in CENTRE else f"{SIDED[seg]}_{side}"


def match_bones(names: list[str]) -> dict[str, str]:
    """joint -> the bone that starts at it: per segment and side the first of `SEGMENT_NAMES`' names the skeleton
    has, lowest number first; a limb drawn as one numbered chain (`CHAINS`) by its bones' order."""
    best: dict[str, tuple[int, int, str]] = {}
    chains: dict[tuple[str, str], dict[int, str]] = {}
    for n in names:
        c = classify(n)
        if c is None:
            continue
        seg, side, num, rank = c
        j = joint_of(seg, side)
        if j not in best or (rank, num) < best[j][:2]:
            best[j] = (rank, num, n)
        base = SEGMENT_NAMES[seg][rank]
        if base in CHAINS and num >= 0:
            chains.setdefault((base, side), {}).setdefault(num, n)
    out = {j: v[2] for j, v in best.items()}
    for (base, side), bones in chains.items():
        joints, collar = CHAINS[base]
        if len(bones) < len(joints):
            continue
        chain = [bones[k] for k in sorted(bones)][1 if len(bones) >= collar else 0:]
        for joint, bone in zip(joints, chain):
            out[f"{joint}_{side}"] = bone
    return out


def points_from_bones(world: dict[str, np.ndarray], to_frame) -> tuple[dict[str, list[float]], dict[str, str]]:
    """
    Joints from bone origins. `world`: bone name -> its world position (any 3-vector, or a 4x4 matrix whose
    translation is taken), in the source frame; `to_frame` maps an (n, 3) array of them into the figure frame.
    """
    bones = match_bones(list(world))
    pts: dict[str, list[float]] = {}
    for j, b in bones.items():
        w = np.asarray(world[b], float)
        p = w[:3, 3] if w.shape == (4, 4) else w[:3]
        pts[j] = [float(x) for x in np.asarray(to_frame(p[None, :]), float)[0]]
    _fill(pts)
    return pts, bones


def segments(names: list[str], parents: list[int]) -> list[tuple[str, str]]:
    """Each bone's body segment (segment, side), a bone that starts none in its parent's ("", "": none)."""
    own = [classify(n, helpers_join=True) for n in names]
    out: list[tuple[str, str] | None] = [None] * len(names)

    def seg(i: int, depth: int = 0) -> tuple[str, str]:
        if out[i] is None:
            if own[i] is not None:
                out[i] = own[i][:2]
            else:
                p = parents[i] if 0 <= parents[i] < len(names) and parents[i] != i and depth < len(names) else -1
                out[i] = seg(p, depth + 1) if p >= 0 else ("", "")
        return out[i]

    return [seg(i) for i in range(len(names))]


#: Each joint as (the segment it ends, the segment it starts); the first pair the model has both of is used.
JOINT_PAIRS = {
    "spine": [(("pelvis", ""), ("spine", ""))],
    "neck": [(("spine", ""), ("neck", ""))],
    "head": [(("neck", ""), ("head", "")), (("spine", ""), ("head", ""))],
    **{f"hip_{s}": [(("pelvis", ""), ("thigh", s)), (("spine", ""), ("thigh", s))] for s in "lr"},
    **{f"knee_{s}": [(("thigh", s), ("shin", s))] for s in "lr"},
    **{f"ankle_{s}": [(("shin", s), ("foot", s))] for s in "lr"},
    **{f"shoulder_{s}": [(("spine", ""), ("upperarm", s)), (("neck", ""), ("upperarm", s))] for s in "lr"},
    **{f"elbow_{s}": [(("upperarm", s), ("forearm", s))] for s in "lr"},
    **{f"wrist_{s}": [(("forearm", s), ("hand", s))] for s in "lr"},
}


def points_from_skin(pos: np.ndarray, bones: np.ndarray, weights: np.ndarray, names: list[str], parents: list[int]
                     ) -> tuple[dict[str, list[float]], dict[str, str]]:
    """
    Joints from skinning. `pos` (n, 3): the posed vertices in the figure frame; `bones` (n, k): each vertex's bones
    (index into `names`, -1 none) and `weights` (n, k) their weights; `parents`: each bone's parent index (-1 none).
    A joint is the weighted centre of the vertices skinned to both segments it joins (weight = the product of the
    vertex's weight on the earlier side and on the later segment's own bones, so a jaw or a finger does not pull the
    head or the wrist away). The earlier side is the bone the later segment hangs on where at least `MIN_SHARED`
    vertices are skinned to both (a long neck's skin then does not pull the head down), else the earlier segment
    with all the bones under it; where no vertex is shared (rigid pieces), the later segment's vertices within 3 cm
    of the earlier one's.
    """
    seg = segments(names, parents)
    own = [c[:2] if (c := classify(nm, helpers_join=True)) else ("", "") for nm in names]
    keys = sorted(set(seg) - {("", "")})
    col = {k: i for i, k in enumerate(keys)}

    def weights_by(of: list) -> np.ndarray:
        n = len(pos)
        w = np.zeros((n, len(keys) + 1))
        b = np.asarray(bones, np.int64)
        wt = np.asarray(weights, float)
        idx = np.array([col.get(s, len(keys)) for s in of] + [len(keys)], np.int64)
        for k in range(b.shape[1]):
            ok = b[:, k] >= 0
            np.add.at(w, (np.arange(n), idx[np.where(ok, b[:, k], len(of))]), np.where(ok, wt[:, k], 0))
        return w[:, :len(keys)]

    w_all, w_own = weights_by(seg), weights_by(own)

    def on_parent(z: tuple[str, str]) -> np.ndarray:
        """Each vertex's weight on the bones outside `z` that z's own bones hang on."""
        hang = {parents[i] for i, s in enumerate(own) if s == z and 0 <= parents[i] < len(names)
                and own[parents[i]] != z}
        out = np.zeros(len(pos))
        b = np.asarray(bones, np.int64)
        for k in range(b.shape[1]):
            out += np.where(np.isin(b[:, k], list(hang)), np.asarray(weights, float)[:, k], 0)
        return out

    pts: dict[str, list[float]] = {}
    used: dict[str, str] = {}
    for joint, pairs in JOINT_PAIRS.items():
        for a, z in pairs:
            if a not in col or z not in col:
                continue
            wz = w_own[:, col[z]]
            wp = on_parent(z)
            p = _shared(pos, wp, wz) if np.count_nonzero(wp * wz) >= MIN_SHARED else None
            p = _shared(pos, w_all[:, col[a]], wz) if p is None else p
            if p is not None:
                pts[joint] = [float(x) for x in p]
                first = next((nm for nm, s in zip(names, own) if s == z and classify(nm) is not None), None)
                if first:
                    used[joint] = first
                break
    _fill(pts)
    return pts, used


#: Fewest vertices skinned to both a segment and the bone it hangs on for that bone alone to place the joint.
MIN_SHARED = 8


def _shared(pos: np.ndarray, wa: np.ndarray, wz: np.ndarray) -> np.ndarray | None:
    both = wa * wz
    if both.sum() > 1e-6:
        return (pos * both[:, None]).sum(0) / both.sum()
    ia, iz = np.nonzero(wa > 0.5)[0], np.nonzero(wz > 0.5)[0]
    if not len(ia) or not len(iz):
        return None
    a = pos[ia]
    if len(a) > 4000:  # (an even spread of the earlier segment's vertices is enough to find what touches it)
        a = a[:: len(a) // 4000 + 1]
    near = np.array([i for k in range(0, len(iz), 512) for i, d in zip(
        iz[k:k + 512], np.sqrt(((pos[iz[k:k + 512], None, :] - a[None, :, :]) ** 2).sum(-1)).min(1)) if d < 0.03], np.int64)
    return pos[near].mean(0) if len(near) else None


def _fill(pts: dict[str, list[float]]) -> None:
    """The pelvis between the hips where the skeleton has no pelvis of its own."""
    if "pelvis" not in pts and "hip_l" in pts and "hip_r" in pts:
        pts["pelvis"] = [float(x) for x in (np.asarray(pts["hip_l"]) + np.asarray(pts["hip_r"])) / 2]


def humanoid(pts: dict) -> str:
    """Why the points are not a person's ("" where they are): every required joint, feet under hips under shoulders
    under the head (a knee may come up, as in a crouch), the left side on the left (-z: the figure faces +x)."""
    miss = [j for j in REQUIRED if j not in pts]
    if miss:
        return "no " + ", ".join(miss)
    y = {j: pts[j][1] for j in pts}
    for s in "lr":
        if not (y[f"ankle_{s}"] < y[f"hip_{s}"] < y[f"shoulder_{s}"] and y[f"ankle_{s}"] < y[f"knee_{s}"]):
            return f"side {s}: ankle, hip and shoulder not one above the other"
    if y["head"] < max(y["shoulder_l"], y["shoulder_r"]) - 0.05 * (y["head"] - min(y["ankle_l"], y["ankle_r"])):
        return "head under the shoulders"
    if not (pts["hip_l"][2] < pts["hip_r"][2] and pts["shoulder_l"][2] < pts["shoulder_r"][2]):
        return "left side not on the left"
    return ""


def bind_pose_name(pts: dict) -> str:
    """"tpose" where the arms stand out within 25 degrees of level, else "apose" (a model in its bind pose)."""
    angles = []
    for s in "lr":
        if f"shoulder_{s}" in pts and f"wrist_{s}" in pts:
            d = np.asarray(pts[f"wrist_{s}"], float) - np.asarray(pts[f"shoulder_{s}"], float)
            angles.append(abs(np.degrees(np.arctan2(-d[1], np.hypot(d[0], d[2])))))
    return "tpose" if angles and max(angles) < 25 else "apose"


def rig_block(pts: dict, bones: dict, *, pose: str, armed: bool = False, digits: int = 4) -> dict | None:
    """The `rig` entry, or None where the points are not a person's (`humanoid`)."""
    if humanoid(pts):
        return None
    return {"format": FORMAT, "pose": pose, "armed": bool(armed),
            "points": {j: [round(float(x), digits) for x in pts[j]] for j in JOINTS if j in pts},
            "bones": {j: bones[j] for j in JOINTS if j in bones}}
