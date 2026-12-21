# 3DHeat Arma 3: Arma 3 terrains as 3D levels

**What is it?** This tool turns the terrains of your own Arma 3 install - the
base game's and those of the DLCs you have - into 3D levels for the
[3DHeat](https://github.com/Holdi601/3DHeat) viewer: the ground and the sea,
the road network, every placed building and object as its own model in its own textures,
the towns, military areas and airfields as a layout, the game's vehicles,
weapons and factions as a catalogue, and every vehicle's own model and the
game's own soldiers (one per side and role, standing rifle-ready) as a local
model pack.

**Why would I use it?** So recordings of Arma 3 missions (OCAP and others)
have the ground, the roads and the buildings under them, in the game's own
metres, and units are named and sorted the way the game names them.

**Example:** `heat3d-arma3-maps` -> where the game is, which DLCs it has, and
which terrains are not extracted yet; `heat3d-arma3-maps all` extracts them.

Each game reader is its own small project with its own licence file, releases
and issue tracker, so it can be installed, updated, maintained - or withdrawn
on a rights holder's request - on its own, without affecting the viewer or the
other tools. The levels it writes stay on your machine.

## In 3DHeat

Install it from the Games page of 3DHeat: 3DHeat installs it and runs it for you. The manifest
[`plugin.json`](plugin.json) in this repository, also beside the program in every release, tells 3DHeat
what the tool does, which games it is for and how to call it.

## Quick start

You need: Windows or Linux, [Python](https://www.python.org/downloads/) 3.10 or
later, and Arma 3 installed through Steam (found by itself in every Steam
library, also the Linux, Flatpak and Snap Steam folders a Proton install lives
in). Arma 3 Tools are not needed.

```bash
python -m pip install -e .        # from a checkout: installs heat3d-arma3-maps
heat3d-arma3-maps                 # finds the game and says what is missing
heat3d-arma3-maps all             # every terrain not extracted yet, or changed since
heat3d-arma3-maps catalog         # vehicles, weapons, factions, ammunition, magazines, gear, equipment, soldiers
heat3d-arma3-maps models          # every vehicle's model and the soldiers, for 3DHeat to draw
```

Levels go to `$HEAT3D_LEVELS/arma3/` when `HEAT3D_LEVELS` is set (the viewer's
levels folder), else to `arma3/` where you run it; `--levels FOLDER` says
where. A game outside the Steam libraries needs `--install "<Arma 3 folder>"`.

## The standalone program

No Python needed: the releases have `heat3d-arma3-<version>-windows-x64.zip` and `-linux-x64.tar.gz` (check them
against `SHA256SUMS`). Started without arguments, `heat3d-arma3` opens a window that walks through four
steps (find the game, choose the terrains, extract with progress and time left, done: open in 3DHeat)
in the 3DHeat look, dark or light, and offers updates (it asks first). On Windows it opens only its
window, with no console window; in a terminal it prints as usual, and `heat3d-arma3-cli.cmd` in the same
folder makes the terminal wait for it. `heat3d-arma3 status --json`, `extract --new` and `--check --json`
are for scripts; the 3DHeat app's Extractors panel installs, updates and runs it.

## Commands

| Command | Does |
|---|---|
| *(none)* or `find` | where the game is, its DLCs, every terrain and whether it is extracted; what to run next |
| `status [--json]` | every terrain: `new`, `changed` (a game or DLC update changed its archives), `outdated` (written by an older level format), `missing` (files gone), `current`, `removed` |
| `worlds` | the terrains with their world names (what the game and every recording call them), display names and DLC |
| `world <world>` | one terrain as `<World>.terrain.json` + `.terrain.bin` (tiled, streamed), `<World>.glb`, `<World>.json` and `<World>.layouts.json` |
| `all [--force]` | every terrain `status` does not call current |
| `layouts <world>` | only the places, as `<World>.layouts.json` |
| `catalog [-o FILE]` | vehicles, weapons, factions, ammunition, magazines, vests, headgear, uniforms, equipment (binoculars, night vision, radios, medical kits ...), weapon attachments, backpacks, facewear and soldiers as `catalog.json` |
| `track` | records terrains extracted before the extractors manager kept a record, so it does not offer them again (writes no level) |
| `identify <file>` | what an Arma 3 file is: archive, config, terrain or model |
| `models [classes] [--force]` | the vehicles' and soldiers' models as a local model pack (only those new or changed since; `soldiers` names all soldiers) |
| `models --check [--json]` | how many vehicles and soldiers the pack has, per kind; which are missing or out of date |
| `extract --models [--progress-json]` | the same for the 3DHeat extractors manager, one JSON line a vehicle |

| `world` / `all` option | Does |
|---|---|
| `--max-grid N` | the glb's most height samples a side (default 2049 beside the tiled terrain, 4097 without it) |
| `--no-terrain` | leave out the tiled terrain (then the glb is the level, at up to 4097 samples a side) |
| `--trees` | also place vegetation (trees and bushes; within the level's triangle budget, after the buildings) |
| `--boxes` | the placed objects as boxes of their size, as before 0.9.0 |
| `--area W,S,E,N` | only this piece of the terrain (west, south, east, north in metres; no tiled terrain), for a quick look |
| `--level-tris N` | the placed objects' triangles in all, at most (default 12,000,000) |
| `--no-structures`, `--no-roads` | leave out the placed objects, the road network |
| `--mod FOLDER` | also read a mod folder (repeatable), for terrains a mod brings |

Exit status: 0 done; 1 reading failed; 2 nothing to read (no install, no such
world); the message says what to do.

## What comes out

| File | What it is |
|---|---|
| `<World>.terrain.json`, `<World>.terrain.bin` | the terrain tiled for streaming: every height sample in a pyramid of levels (7.5, 15, 30 m ... apart on Altis), 128 x 128 cells a tile, each tile one byte range; what the ground is per sample (beach, low ground, slopes, rock, high ground, sea floor, roads); every placed object as a 20-byte record per square of about a kilometre. The viewer draws this one when it is there: the ground near the camera in full detail, coarser further off, loaded as you look round. Format: `heat3d_ext_arma3/terrain.py` |
| `<World>.glb` | `ground:<World>` (the height grid, coloured by beach, low ground, slopes, rock, high ground), `water:<World>` (the sea), `road:<World>` (the road network), `structure:<model>` (each placed object as a node: its model's mesh, shared by every placement, and where the terrain places it; see below) |
| `<World>.json` | the world's name, display name, DLC, size, sample spacing and frame |
| `<World>.layouts.json` | towns, military areas, other named places and airfields ([layouts](https://holdi601.github.io/3DHeat/level-layouts.html)) |
| `manifest.json` | every level written: id, game build, the fingerprints of the archives it came from, extractor and level-format version, files |
| `catalog.json` | class name, display name, side, faction, kind, domain, model and the real vehicle each stands for; ammunition with its damage numbers (`hit`, `caliber`, `typicalSpeed`), magazines (ammunition, rounds, muzzle speed), vests, headgear and uniforms with their armour per hit point (`protection`), soldiers with their default vest, headgear and uniform; equipment, attachments, backpacks (load, what they assemble) and facewear by `class` |
| `model-packs/arma3/model-pack.json`, `*.glb` | every vehicle's model (see below) |
| `model-packs/arma3/hit-parts.json` | the hit points' names, and per vehicle each hit point's selection, armour factor, radius and pass-through |

**Frame:** metres, x east, y up, z south, origin the terrain's south-west
corner: Arma's own world metres with north turned to -z, so a recording's
positions (x east, y north) land on the level as they are.

**World names:** `<World>` is the `CfgWorlds` class of the terrain - `Altis`,
`Stratis`, `Malden`, `Tanoa`, `Enoch` (Livonia), `VR` and the DLC terrains by
their own names. That is the `worldName` an OCAP recording carries, so the
viewer finds the level of a recording by its name.

## Vehicle models

`models` writes `model-packs/arma3/` in the viewer's levels folder
(`$HEAT3D_LEVELS`, or `--out`): `model-pack.json` and one `.glb` per vehicle
and look, in the layout of the viewer's model packs. Tanks, APCs, cars,
trucks, helicopters, planes, drones, boats and static weapons - every public
vehicle class of the install - each:

- in its own shape at true size, metres, about the point the game places it
  (its land contact for ground vehicles), x forward, y up, z right;
- in three levels of detail, each one of the model's own visual levels whole
  (never simplified): `lod0` the finest, `lod1` the game's next, `lod2` the
  first level after that with at least 600 triangles;
- as the class shows it at rest: parts its hide animations hide at their
  starting values, muzzle flashes, rotor blur discs and crew stand-ins are left
  out; the proxies that are part of the vehicle (rotor hubs, ejection seats,
  door guns, glass, cargo pods) are drawn where the model places them, while
  loadout stores (pylons, missiles, bombs), flags, light cones and damaged
  copies are not (the file's `notes` count what was left out);
- every part under 65,000 vertices, as the viewer needs: a larger body is
  split into pieces (`hull`, `hull.2`, ...);
- with its moving parts: the turret and gun (yaw and pitch joints about the
  axes model.cfg gives them), further armed turrets numbered, rotors spinning
  about their axes (the two rotors of a coaxial pair the opposite ways), wheels, tracks and landing gear (an aircraft's folding
  away in flight), antennas;
- in the game's textures: each surface its texture (the base colour, `_co` /
  `_ca`) through the model's UVs, one glTF primitive per texture and material
  in a part; the class's own textures for its camouflage (material kind
  `paint`); glass see-through (`BLEND`, kind `glass`), alpha-tested textures
  (nets, grilles, decals with holes) cut out (`MASK`); every primitive also
  carries its texture's average colour (`COLOR_0`) for a far or untextured
  draw. Images are at most 1024 pixels a side, JPEG (PNG where alpha is used),
  each once per file and shared by the three levels, at most about 3 MB per
  file (the textures covering least of the model shrink first); a texture
  that is missing or does not read leaves its colour only. The squad logo's
  place is left empty, as in the game without a squad;
- with the material's surface maps on the finest level (`lod0`): the normal
  map (`_nohq`, glTF `normalTexture`, +Y up as the game stores it, z
  rebuilt) and a metal/roughness image (`metallicRoughnessTexture`: green
  roughness and blue metal from the `_smdi` specular and gloss, red the
  `_as` ambient shadow, also the `occlusionTexture`), each at most 512 pixels
  and about 2 MB per file in all; only maps on the base colour's UVs, the
  coarser levels none (the factors only);
- with its damage model: each hit point (`HitHull`, `HitEngine`,
  `HitLTrack`, `HitTurret`, `HitGun`...) as the Fire Geometry component it
  names (or as spheres of its radius about its points), with its hit points,
  armour factor and the part it moves with; and the Fire Geometry's plates by
  penetration material, with the thickness where the material says it.

Each entry names the real vehicle the class stands for (`name`, the
catalogue's `key`) and the names recordings give it, so the viewer draws an
Arma 3 recording's vehicles with their own models, and another game's unit
of the same vehicle can borrow one. Classes of one model and look share a
file. A game update that changes a model or class rebuilds only those
(`models --check` says which).

The models are read from your install by this project's own reader of the
binarised model format (version 73); Arma 3 Tools are not needed.

## Soldiers

Recordings (OCAP) give a soldier only a side and a role, never a class, so the
pack holds one of the base game's own soldiers per side (`west` NATO, `east`
CSAT, `guer` AAF) and role: rifleman, squad leader (`leader`), autorifleman
(`mg`), combat life saver (`medic`), rifleman AT (`at`), missile specialist AA
(`aa`), engineer, officer, explosive specialist (`explosive`), grenadier
(`gl`), marksman, sniper, spotter, assistant autorifleman (`mgAssist`),
missile specialist AT (`mat`), repair specialist (`repair`), UAV operator
(`uav`), pilot, helicopter pilot (`helipilot`) and crewman (`crew`); and the
civilians (`civ`: `civilian`, `journalist`, `pilot`). Each is the class itself
(`B_Soldier_SL_F`, as missions name it). The official content's other
factions - NATO Pacific and Woodland, CTRG, the FIA of every side, the
Gendarmerie, CSAT Pacific, Spetsnaz, Syndikat, the LDF - add their soldiers of
the same roles, whichever the install has, under their class names.

A recording's role is free text ("GPMG", "2IC", "Asst. MG", "IC@1-2",
"Plt Commander@HQ"); `soldiers.role_of` reads it as one of the roles above
(anything it does not know is a rifleman), and `soldiers.recorded(side, role, slot)`
gives `arma3-soldier:<side>:<role>`. The base faction's soldier of that side
and role lists that name; a role the install has no soldier of is listed on
the nearest one it has (a spotter on the sniper, an officer on the squad
leader, a helicopter pilot on the pilot). The 3DHeat viewer reads the role
words the same way and, for a pack without a role, takes the same nearest
one. Each soldier:

- is put together as the game dresses it: the class's uniform with the body,
  the head its identity gives (the face's texture on the head), the helmet and
  vest it wears and its backpack, each skinned to the man's skeleton by its own
  bone weights; the rifle in the hands with the attachments the class links
  (optic, pointer, muzzle, bipod) and a launcher slung on the back, as the game
  shows them with the rifle raised;
- stands in the game's own rifle-ready pose: the first phase of the
  stand-rifle-raised state (`AmovPercMstpSrasWrflDnon`), read from the game's
  binarised animation (`.rtm`) by this project's own reader, each vertex moved
  by its (up to four) bones' weights;
- comes in two more stances from the game's own animations, kneeling
  (`AmovPknlMstpSrasWrflDnon`) and prone (`AmovPpneMstpSrasWrflDnon`), rifle
  raised, as `<id>_crouch.glb` and `<id>_prone.glb` beside it, listed in the
  unit's `stances` (since 0.12.0); a civilian stands, kneels and lies as
  the game poses a man without a rifle (`AmovPercMstpSnonWnonDnon` and its
  kneeling and prone states);
- has a `rig` in `model-pack.json` (since 0.12.0): the joint centres (pelvis,
  spine, neck, head, hips, knees, ankles, shoulders, elbows, wrists) of the
  standing pose in the pack's figure frame, `armed: true`. The model stores no
  joint positions (its animations move vertices), so each joint is where the
  two body segments it joins share skinned vertices;
- is one part (`hull`) in three levels of detail, domain `person`, anchored on
  the ground, in the game's textures as the vehicles are;
- carries its hit zones (`dm`): per hit point with a radius (head, neck,
  chest, arms, legs...) spheres about its points in the Hit-points level, posed,
  with the armour and pass-through the worn vest and helmet give it (`worn`).

Glasses, hair, goggles and the holstered pistol are left out.

## Placed objects in their textures

A level's buildings, walls, rocks, props and (with `--trees`) vegetation are
drawn as their own models in their textures, each model once in the file and
placed wherever the terrain puts it (a glTF node per placement with its
matrix). A model is drawn at one of its own levels of detail, the finest
within a triangle budget (6,000 for models over 8 m across, 1,200 for smaller
ones, 400 for vegetation); a whole island holds more than a browser draws, so
the budgets halve together until the placed objects fit 12 million triangles
(`--level-tris`) - buildings and other objects first, vegetation in what they
leave - and at a sixteenth of a budget the smallest objects are left out
(and past 300,000 placements). A multimaterial (the layered walls, roofs and
rocks: four tiling textures blended by a mask) gives each face its main
layer's texture, tiling at the layer's scale. Images are at most 512 pixels
a side (256 when a level has more than 400), JPEG unless their alpha cuts out
leaves or fences (PNG, `MASK`), together at most 150 MB. Textured materials
also carry their normal map and metal/roughness image as the vehicles do (at
most 256 pixels, 50 MB in all). The ground keeps its colour map. A model that does not read is drawn as its box.

## What it reads

The PBO archives of your own install (base game, DLC folders, and mod folders
you name), read only: their configuration (`config.bin`), string tables, the
binarised terrain (`.wrp`), the road network (`roads.shp`), the binarised
models (`.p3d`) with their materials, the binarised animations (`.rtm`), and the textures (`.paa`, DXT1/DXT5 and
the plain formats, packed or not; only the mip level a file needs is unpacked). Encrypted archives (`.ebo`) and encrypted entries are left
alone and listed; signatures are not touched. Nothing is written into the
game's folder.

Nothing of the game is in this repository or downloaded by it: no game assets,
no game code, no game files. The levels and models it writes stay on your machine, to view,
not to share.

3DHeat Arma 3 is not affiliated with or endorsed by Bohemia Interactive. Arma 3
and related names and trademarks belong to their owners. Rights holders: open
an issue on this project's issue tracker - we respond quickly and remove
anything on request.

## Tests

```bash
python -m pip install -e .[test]
python -m pytest
```

On made-up data written by the tests themselves (archives, configs, a terrain,
models, a road network): no game files are needed or used.

## Licence

MIT ([`LICENSE`](LICENSE)).
