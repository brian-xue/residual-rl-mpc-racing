"""Smoke test a fresh JIT export in an isolated process, with the checkout off sys.path."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
import shutil


def main(folder):
    sys.path.insert(0, str(folder))
    from pilot.runtime import Runtime, runtime
    from pilot import riccati, sim, control, track

    assert runtime.root == folder and runtime.engine == "jit"
    assert riccati.ready() and sim.NOMINAL_PARAMS == runtime.vehicle
    for name in ("pilot.control", "pilot.track", "pilot.sim"):
        assert Path(importlib.import_module(name).__file__).is_relative_to(folder)
    assert len(runtime.tracks) == 22 and len(runtime.directions) == 2
    for name, spec in runtime.tracks.items():
        course = runtime.load_track(name)
        assert course.occupancy_map.ndim == 2
        for direction in runtime.directions:
            for line in spec["lines"]:
                config = runtime.config_of(name, direction, line)
                config["track"] = "changed"
                assert runtime.config_of(name, direction, line)["track"] == name
    assert not {"gymkhana", "gymnasium", "torch", "stable_baselines3"} & sys.modules.keys()
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp) / "export"
        shutil.copytree(folder, scratch)
        manifest = scratch / "runtime.json"
        original = json.loads(manifest.read_bytes())
        for field, bad in (("abi", "other"), ("version", -1), ("engine", "other"), ("tracks", {}), ("versions", {})):
            manifest.write_text(json.dumps({**original, field: bad}))
            reject(Runtime, scratch, field)
        for name in original["versions"]:
            versions = dict(original["versions"])
            del versions[name]
            manifest.write_text(json.dumps({**original, "versions": versions}))
            reject(Runtime, scratch, f"missing {name} version")
        files = dict(original["files"])
        del files["maps/Austin/Austin_centerline.csv"]
        manifest.write_text(json.dumps({**original, "files": files}))
        reject(Runtime, scratch, "missing centerline digest")
        tracks = dict(original["tracks"])
        tracks["Austin"] = {**tracks["Austin"], "lines": {}, "configs": {"forward": {}, "reverse": {}}}
        manifest.write_text(json.dumps({**original, "tracks": tracks}))
        reject(Runtime, scratch, "empty lines and configs")
        manifest.write_text(json.dumps(original))
        (scratch / "maps/Austin/track.npz").write_bytes(b"bad")
        reject(Runtime, scratch, "corrupt map")
    print("Verified 22 tracks, both directions, JIT warmup and rejection of incompatible exports")


def reject(loader, folder, case):
    try:
        loader(folder)
    except ValueError:
        return
    raise AssertionError(f"Accepted {case}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
