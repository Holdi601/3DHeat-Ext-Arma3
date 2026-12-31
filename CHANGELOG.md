# Changelog


## 0.14.0

- **Whole islands stay smooth.** Every building, tree and object has its full shape close up and a simpler one far
  away, as in the game. Extract your maps again to get this.
- **A failed extract is noticed.** An empty or broken map is no longer taken for a finished one.
- **Looking for new maps no longer slows the PC down.** Big game files are read again only when the game was
  updated.
- **Coming from 0.13.0 or older:** updating inside the old program does not work on Windows. Close it, click the
  file that ends in `windows-x64.zip` under **Assets** on this page, unpack it into a new folder and start it from
  there. Your settings stay. You do this only once: after that, updates install themselves. If you use the 3DHeat
  app, it updates its tools for you.

### Details

- Roads written from 200,000 east (a false easting) are moved onto the terrain also when their last points lie a
  little past its edge: one world's whole road network stood 200 km east of its level, and its level's box was 17 times
  as wide as the terrain. Only levels with such a road file change.
- An extract that writes an empty or broken .glb (or any other empty file) is no longer recorded as
  installed: the map fails with "<file>: empty or broken glTF, not installed", and the status shows such a
  file already in the levels folder as `changed`, so the program offers to extract it again.
- Levels: every placed model is written once in its chain of the game's own visual levels (the finest with at most
  40,000 triangles, then each clearly coarser one, five at most) as an instanced kind (`props:<model>`,
  `plants:<model>`: glTF `EXT_mesh_gpu_instancing`, `extras.lods`, `extras.lodDistances`), every placement an
  instance. The 3DHeat viewer draws each placement at the level its size on screen asks for, as the game does; its
  Level detail Full, Auto and Simplified now differ. Before, one level per model within a 12-million-triangle budget
  was copied to every placement (frame drops on a whole island). `--baked` keeps the old way. Levels written
  before 0.14.0 count as outdated (level format 5).
- A check for new maps reads a game's item lists and hashes its big archives again only when the game or the tool changed,
  and no longer holds the PC up while it runs.

## 0.13.0

- `models soldiers`: ten more roles per side (marksman, sniper, spotter, assistant autorifleman `mgAssist`, missile
  specialist AT `mat`, repair specialist, UAV operator, pilot, helicopter pilot, crewman); the official content's
  other factions (NATO Pacific and Woodland, CTRG, FIA of every side, Gendarmerie, CSAT Pacific, Spetsnaz, Syndikat,
  LDF: whichever of their classes the install has, named by the game's own faction name); and the civilians
  (`civ`: a civilian, a journalist, a pilot), standing, kneeling and lying as the game poses a man without a rifle.
- `role_of` / `recorded`: a recording's role words ("GPMG", "2IC", "Asst. MG", "IC@1-2", "Plt Commander@HQ")
  as the pack's roles, and `arma3-soldier:<side>:<role>` for every role on the base faction's soldier that has it,
  else on the nearest one the install has (a spotter on the sniper, an officer on the squad leader).
  Every soldier is written again.

## 0.12.0

- `models soldiers`: each soldier gets a `rig` in `model-pack.json`: the joint centres (pelvis, spine, neck, head,
  hips, knees, ankles, shoulders, elbows, wrists) of the rifle-raised standing pose it is written in, found where the
  body's segments share skinned vertices (the model stores no joint positions), with `armed: true` (the rifle in
  both hands).
- `models soldiers`: two more stances per soldier from the game's own animations, kneeling
  (`AmovPknlMstpSrasWrflDnon`) and prone (`AmovPpneMstpSrasWrflDnon`), rifle raised, as `<id>_crouch.glb` and
  `<id>_prone.glb` beside the standing one, listed in the unit's `stances`. Every soldier is written again.

## 0.11.1

- `models <id>` and `models soldiers` keep the hit points of the units they leave alone in `hit-parts.json`
  (they lost them: the file held only the units of that run).

## 0.11.0

- `models`: the game's own soldiers, one per side (`west`, `east`, `guer`) and role (rifleman, squad leader,
  autorifleman, combat life saver, rifleman AT, missile specialist AA, engineer, officer, explosive specialist,
  grenadier): 30 units, dressed as the game dresses the class (uniform, head and face, helmet, vest, backpack,
  rifle with its linked attachments, launcher on the back) and standing in the game's rifle-ready pose. Each lists
  `arma3-soldier:<side>:<role>` among its names (what a recording's side and role give), domain `person`, with its
  hit zones as `dm` (posed spheres per hit point, with the worn vest's and helmet's protection). `models soldiers`
  builds just them; vehicles are left as they are. Existing packs gain them at the next `models` run.
- New reader of the game's binarised animations (`rtm.py`, `BMTR` version 5): bones, events, phase times and per
  phase each bone's rotation and translation relative to its parent; the model reader keeps each vertex's (up to
  four) bones with their weights.

## 0.10.3

- `models`: what a class hides at rest (a variant's stowed door guns, the optional slat armour, an addon it lacks)
  is no part of its damage model either, as it is no part of the drawn model: the Fire Geometry's plates and hit
  components under those bones, and hit points whose points all lie on them, are left out of `dm`. The unarmed,
  DAP and pylon Ghost Hawks no longer list door-gun turret and gun parts the model does not draw. Existing models
  change only when rewritten (`models --force`, or the units by id).

## 0.10.2

- `models`: a turret whose own bones draw (next to) nothing while its whole build hangs from the gun's bone - the
  Mk6 mortar's tube, bipod and sight - gives the turret the gun's own moving pieces (the bipod's legs and the sight,
  which the game animates against the elevation); the gun keeps the tube. Before, the gun named a parent turret
  that was not drawn, so the mortar never turned. `models --force` (or the mortars by id) rewrites them.

## 0.10.1

- The app's `extract` takes map ids in any case (`altis` is `Altis`) and says when an id names no map or content
  instead of only "nothing to extract"; a map recorded under another case is the same map, not a missing one.
  Outputs unchanged (no new extract needed).

## 0.10.0

- Surface maps: materials carry the rvmat's normal map (`_nohq`: x from alpha or red, y from green, kept +Y up as
  the game's maps are, z rebuilt) as `normalTexture` and a metal/roughness image from `_smdi` (roughness from gloss
  and specular, metal only where specular is strong) with the `_as` ambient shadow in red, also as
  `occlusionTexture`; a procedural `smdi` colour gives the roughness and metallic factors. Only maps on the base
  colour's UVs; JPEG q 90.
- Model pack (format 5): maps on `lod0` only, at most 512 px and about 2 MB per file; `lod1`/`lod2` reference
  none.
- Levels (level format 4): placed models' textured materials carry the maps too, at most 256 px, 50 MB per level.
- The app's `status` calls terrains, the catalogue and the model pack written by a version before 0.10.0 outdated
  (its output version was still 0.1.0), so the normal extract writes them again in the new formats.

## 0.9.0

- Textures: vehicle models and levels are drawn in the game's own textures. The texture reader (`paa.py`) decodes
  DXT1/DXT5 and the plain formats, LZO and LZSS packed, unpacking only the mip level needed; the model reader keeps
  the UV sets and the materials' stages and texture transforms.
- Model pack (format 4): each part has one primitive per texture and material, with TEXCOORD_0, COLOR_0 (the
  texture's average colour) and a glTF material: the base-colour image (JPEG, PNG where alpha is used, at most
  1024 px, shared by the three levels, about 3 MB per file at most), `MASK` for nets and grilles, `BLEND` and kind
  `glass` for glass, kind `paint` for the class's camouflage textures, kind `light` for lamps. The squad logo's
  place is left empty.
- Levels (level format 3): the placed objects are their own models in their textures (a mesh per model, a node per
  placement) instead of boxes, within a triangle budget (12 million, `--level-tris`), buildings first, vegetation
  (`--trees`) after; multimaterial walls, roofs and rocks take each face's main layer, tiling. `--boxes` keeps the
  old boxes, `--area W,S,E,N` writes just a piece of a terrain.

## 0.8.0

- Vehicle models look like the game's: `lod0` is the model's finest visual level whole, `lod1` the game's next
  level (it was the third) and `lod2` the first level after that with at least 600 triangles (it was the
  coarsest, a few hundred triangles); none is ever simplified.
- The proxies that are part of a vehicle are drawn: the Mohawk's rotor hub, ejection seats, the armed boat's
  minigun, the Taru's pods, glass and the like, each from its own model where the vehicle places it, moving with
  the part it hangs on. Loadout stores, flags, light cones, damaged copies and crew stand-ins stay out; each
  model's `notes` count what was left out. Rotor blur (in the model or as a proxy) is left out as the game hides it
  at rest.
- A part over 65,000 vertices is split into pieces (`hull`, `hull.2`, ...) instead of the whole model falling back
  to a coarser level; a moving part that large is taken from the next level that fits.
- The two rotors of a coaxial pair (Kajman, Taru) turn opposite ways.
- The pack format is 3: `models --check` calls packs written before out of date.

## 0.7.0

- The window and command line from the shared 3DHeat app: content beside maps (state per catalogue, model pack and
  course, and the item ids new in the install), `extract --content`, and `check-new` - the unattended check the
  3DHeat app runs every few hours while the game is not running, extracting only what is new without replacing
  anything; a tray notice when there is something new.
- What's new: the catalogue also lists what a soldier carries: binoculars, rangefinders, laser designators, night
  vision, map, compass, watch, radio, GPS, UAV terminals, first aid kits, medikits, toolkits and mine detectors
  (`kind` `equipment`), weapon attachments - suppressors, optics, side rails, bipods (`attachment`), backpacks with
  their load and what they assemble (`backpack`) and facewear (`glasses`). Grenades, mines and explosives stay
  magazines with their ammunition.
- The extractors manager notices new content: the catalogue and the vehicle model pack are content of their own
  (new after an update, current otherwise), and it compares the catalogue's item ids with the install's, so new
  vehicles, weapons and equipment after an update are found.
- Terrains extracted from the command line (`world`, `all`) are recorded for the extractors manager too; `track`
  records terrains extracted before that, so the window no longer calls current terrains "made by an older
  version". It writes only that record, never a level.
- The game build is the Steam build id also when the Arma 3 folder is given (it was the program's date then).
- Maps and content extracted before the extract record (`.heat3d-extract.json`) existed are judged by
  the tool's own record (the kit's `adopt` hook): current ones are recorded with the version that made
  them, changed ones are offered again; without an answer, outputs newer than their game files count as
  current (`"untracked": true` in `status --json`). A game file rewritten within the same second as its
  record is compared by its content.
- `plugin.json`: the manifest 3DHeat's Games page reads to know what this tool does, which games it is
  for and how to call it. The release archive carries it and the tool's icon (`icon-64.png`) beside the
  program.

## 0.6.0

- What's new: big terrains load in seconds. Each terrain is also written tiled (`<World>.terrain.json` +
  `<World>.terrain.bin`): the heights as a pyramid of levels in tiles, what the ground is per sample (roads
  included), and every placed object as a small record per square kilometre. 3DHeat draws Altis from it near the
  camera in full detail and coarser further off, loading the tiles as you look round, instead of reading a 1 GB
  level whole. The glb beside it is at most 2049 samples a side now (`--max-grid` as before, `--no-terrain` for the
  old single level); the level format is 2, so `status` calls levels written before outdated.
- Vehicle models: display names without stray spaces, and every vehicle found by the name the game shows; a
  proxy's marker triangle inside a textured section (the Orca's tail rotor) is left out.

## 0.5.0

- What's new: your Arma 3 vehicles in their own shape in 3DHeat. `heat3d-arma3-maps models` (or "Vehicle models" in
  the window) writes every vehicle of your install - tanks, APCs, cars, helicopters, planes, boats, static weapons -
  as a local model pack: true size, turret and gun on their joints, rotors, wheels and tracks, plain colours, and
  the hit zones of each hit point. `models --check --json` says what the pack covers; `extract --models
  --progress-json` builds it for the extractors manager.
- A reader of binarised models (ODOL version 73): levels of detail, faces, sections, selections, skinning,
  skeleton and the model.cfg animations.
- The catalogue calls the ED-1 robots unmanned ground vehicles (they were tanks).

## 0.4.0

- The catalogue (`catalog`) also lists the ammunition with the game's damage numbers (`hit`, the penetration
  factor `caliber`, `typicalSpeed`, indirect damage), the magazines (display and short name, ammunition, rounds,
  muzzle speed), vests, headgear and uniforms with their armour per hit point (`armor`, `passThrough`) and the
  soldiers with their default vest, headgear and uniform and the body's own armour, all read from your install.

## 0.3.0

- Its own icon: the 3DHeat cube with a text badge for its game (letters in 3DHeat's colours), as the
  program, window, taskbar and docs icon.
- A new window: the 3DHeat look in dark and light (follows the system, switchable), the logo and
  icon, sharp at any display scaling. Four steps: find the game (each requirement with its fix),
  choose (maps ticked when there is something to do, filters, search; jobs with their fields
  inline), work (progress, time left, cancel), done (open in 3DHeat, open the output folder, and
  for a failure what went wrong and what to do, copy details, report a problem).
- No console window on Windows: the program is a window program. From a terminal it still prints
  as before; `heat3d-arma3-cli.cmd` beside it waits for it in a terminal and passes its exit code.
- The update offer in the same look: Update now / Later / Skip this version, and "Update
  automatically" from the dialog.
- CI draws every page and dialog of the window (on Linux under a virtual display) and checks the
  Windows build is a window program.

## 0.2.0

- Checked on a real Arma 3 install (Altis, Stratis, Malden, Tanoa, Livonia, VR): terrains, roads, placed objects,
  places and the catalogue read from the game's own files.
- The standalone app (a window, `--check --json`, `status --json`, `extract`) and Windows and Linux builds, as every
  3DHeat extractor has them; draft releases only.

## 0.1.0

- PBO, rapified config, string table, OPRW terrain, ODOL/MLOD bounding box and road shapefile readers; `find`,
  `status --json`, `worlds`, `world`, `all`, `extract`, `layouts`, `catalog`, `identify`.
