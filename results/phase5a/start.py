"""One lap in a fresh process: time and memory after every step of the start. Called by measure.py, one process per measurement.

    python results/phase5a/start.py <clock of the caller when it started this> <root of the code> <variant> <policy file or ->

As results/performance/cold.py, which stays as it was frozen, but for the variants of Phase V-A. The code of the variant is found under <root>. Nothing is
imported before the first clock reading, so that the start of the interpreter can be told from the imports.
"""

import time

T = [("interpreter", time.perf_counter_ns())]
import sys  # noqa: E402


def footprint():
    """(resident, footprint) [bytes] of this process. The footprint is what macOS charges it for, also what is compressed (Activity Monitor: "Memory")."""
    import ctypes

    lib, info, n = ctypes.CDLL(None), (ctypes.c_uint64 * 64)(), ctypes.c_uint32(93)  # TASK_VM_INFO
    lib.task_info(lib.mach_task_self(), 22, info, ctypes.byref(n))
    return info[2], info[18]


M = [footprint()]


def done(name):
    T.append((name, time.perf_counter_ns()))
    M.append(footprint())


def main():
    called, root, variant, file = int(sys.argv[1]), sys.argv[2], sys.argv[3], None if sys.argv[4] == "-" else sys.argv[4]
    sys.path.insert(0, root)
    import numpy  # noqa: F401

    done("import numpy")
    import scipy.linalg  # noqa: F401
    import scipy.sparse  # noqa: F401

    done("import scipy")
    from pilot import control, fastmpc, residual_env, runner  # noqa: F401

    done("import pilot")
    cfg = runner.load_config(track="Austin")
    done("config")
    import variants  # next to this file. It reads the plan of the benchmark: a step of its own, which is left out when the times are added up

    done("benchmark")
    track = runner.Track(cfg)
    done("track")
    if file and file.endswith(".zip"):
        import torch  # noqa: F401

        done("import torch")
        import stable_baselines3  # noqa: F401

        done("import SB3")
    controller = variants.make(variant, cfg, file)
    done("controller")
    if hasattr(controller, "prepare") and file and variants.parts_of(variant)[2] == "prepared":  # as a program that loads ahead does it; reset() finds it done
        controller.prepare(control.ReferenceData(track.ref, None, None, track.wall_side_clearance))
        done("wall distances")
    first = []

    def instant(sim):  # called at every control instant, before the controller
        if len(first) < 3:
            first.append(time.perf_counter_ns())
            if len(first) == 1:
                done("simulation")
            else:
                done("first interval" if len(first) == 2 else "second interval")

    r = runner.run(track, controller, a_lat=8.0, mu_scale=1.0, start_s=0.0, disturb=instant)
    done("rest of the lap")
    variants.check(variant, controller)
    import json

    t = [called, *(b for _, b in T)]
    print(json.dumps(dict(steps=[dict(step=n, ms=(b - a) / 1e6, rss_mb=m[0] / 2**20, footprint_mb=m[1] / 2**20) for (n, _), a, b, m in zip(T, t, t[1:], M)],
                          act_ms=[float(x) for x in r.log.act_ms[:3]], act_ms_median=float(r.log.act_ms.median()), outcome=r.metrics["outcome"], lap_time=r.metrics["lap_time"],
                          torch="torch" in sys.modules, sb3="stable_baselines3" in sys.modules, kernel=cfg["kernel"], code=runner.__file__ == f"{root}/pilot/runner.py")))


main()
