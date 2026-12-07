"""3DHeat Arma 3: Arma 3 terrains, their places and the game's catalogue from your own install into 3DHeat levels."""

__version__ = "0.10.0"

#: Bumped whenever a level written by an older version should be written again (`status` calls it outdated).
LEVEL_FORMAT = 4

#: The oldest tool version whose outputs (levels, catalogue, model pack) are still current: the extractors manager
#: (standalone_spec `output_version`) calls anything recorded by an older version outdated and extracts it again.
#: Raise it to the new version together with LEVEL_FORMAT or models.FORMAT_VERSION (tests/test_standalone.py
#: checks OUTPUT_FORMATS against both, so a format bump without this fails the tests).
OUTPUT_VERSION = "0.10.0"
#: The formats OUTPUT_VERSION was set for: level format, model pack format.
OUTPUT_FORMATS = (4, 5)
