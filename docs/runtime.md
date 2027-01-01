# Pilot runtime v1

From a full Git checkout, use `uv sync --locked --no-group train --no-group rust` for the research-side export checks. The first run needs the 22 map archives or a populated Gym-Khana map cache. To exercise the same checks as CI use a new, empty destination outside the repository.

```sh
uv run --no-group train --no-group rust python -m pilot.export_runtime ../pilot-v1 --engine jit
uv run --no-group train --no-group rust python -IB tests/check_runtime.py ../pilot-v1
```

The exporter checks the frozen ancestor and rejects dirty source trees. The runtime checks the package versions, ABI, inputs and engine before use. This export covers the original ST backends in the frozen revision. Later optional research backends require separate validation before inclusion.

This branch extends research revision `220e956b42337531c3985464a332da0d8ff13b26`. It has no dependency on the game. Full sessions continue to use Gym-Khana and JIT. The game pins the unmodified revision for development and a separate exact exporter commit for its local build.

Run `python -m pilot.export_runtime OUTPUT --engine jit` in a clean research checkout with the locked simulation dependencies and maps. For `--engine cython --native-dir DIR` first compile `pilot/constraints.py` and `pilot/riccati_core.py` as complete CPython extensions named after those modules, using their augmenting declarations and strict floating point. The consuming build pins the compiler, CPU, OS target and Python, records the flags, and validates the binary dependencies. Never install JIT and native into the same directory.

The export is a standalone Python package root plus `runtime.json`. It lists the schema, engine, Python ABI, source commits, numerical package versions, source map hashes and payload digests. It contains the vehicle, standard config, line configs, L0 start distances and the raw inputs to geometry. Occupancy is a packed zero-cell mask. Arrays load without pickle. Geometry, course, plans, grip, trim, MPC and inference remain live. Use `pilot.runtime.runtime`, `pilot.track.Track`, `pilot.sim` and `pilot.control`. An incompatible export fails on load. The consumer must also reject a missing manifest and verify the distribution against a trusted digest.

`pilot.riccati_core` is the one source for both engines. `pilot.inference` and `pilot.track` are shared by research sessions. Original public imports remain available. The three ST limit functions and ST derivative in `constraints.py` and `single_track.py` are the MIT-licensed Gym-Khana 1.2.0 functions without environment dependencies. Keep GYMKHANA-LICENSE. The exporter rejects drift against the installed wheel. An upgrade requires validating the wheel, rerunning the original driving and boundary suites and explicitly repinning the exporter. Never load this export as a training environment or assume that numeric agreement grants any rights to redistribute the map data.
