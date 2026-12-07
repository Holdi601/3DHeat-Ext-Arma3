"""The extractors manager calls outputs of an older output format outdated, so the normal extract rewrites them."""

from __future__ import annotations

import json
from pathlib import Path

from heat3d_ext_arma3 import LEVEL_FORMAT, OUTPUT_FORMATS, OUTPUT_VERSION, __version__
from heat3d_ext_arma3.app.manifest import Manifest
from heat3d_ext_arma3.app.spec import MapSource
from heat3d_ext_arma3.models import FORMAT_VERSION
from heat3d_ext_arma3.standalone_spec import SPEC


def _parse(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def test_output_version_follows_the_formats():
    # A new level or pack format must raise OUTPUT_VERSION (to the version that brings it) and OUTPUT_FORMATS.
    assert OUTPUT_FORMATS == (LEVEL_FORMAT, FORMAT_VERSION)
    assert _parse(OUTPUT_VERSION) <= _parse(__version__)
    assert SPEC.games[0].output_version == OUTPUT_VERSION


def test_older_tool_outputs_are_outdated(tmp_path):
    g = SPEC.games[0]
    src = tmp_path / "game" / "addons" / "map.pbo"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"synthetic")
    out = tmp_path / "levels" / "arma3"
    glb = out / "alpha.glb"
    glb.parent.mkdir(parents=True)
    glb.write_bytes(b"glb")
    m = MapSource("alpha", "Alpha", [src])
    states = {}
    for version in ("0.9.0", OUTPUT_VERSION, __version__):
        man = Manifest(out, SPEC.id)
        man.record(tmp_path / "game", m, [glb], version, "1", tmp_path / "levels")
        man.save()
        man = Manifest(out, SPEC.id)
        # the record is taken as old, so the source is not re-hashed for being touched within the same tick
        e = man.entries["alpha"]
        e["extracted_at"] = "2001-01-01T00:00:00Z"
        states[version] = man.state_of(tmp_path / "game", m, g, out).state
    assert states["0.9.0"] == "outdated"
    assert states[OUTPUT_VERSION] == "current" and states[__version__] == "current"
    assert json.loads((out / ".heat3d-extract.json").read_text(encoding="utf-8"))
