"""One lap in a fresh process: time and memory after every step of the start. Called by timing.py, one process per measurement.

    python results/phase5b/start.py <clock of the caller when it started this> <root of the code> <mpc_backend> <policy file, .npz>

As results/phase5a/start.py, which stays as it was frozen, but for the solvers of Phase V-B: only NumPy evaluates the policy, and the wall distances are there
before the lap. Nothing is imported before the first clock reading.
"""

import time

T = [("interpreter", time.perf_counter_ns())]
import sys  # noqa: E402


def footprint():
    """(resident, footprint) [bytes] of this process, as in results/phase5a/start.py."""
    import ctypes

    lib, info, n = ctypes.CDLL(None), (ctypes.c_uint64 * 64)(), ctypes.c_uint32(93)  # TASK_VM_INFO
    lib.task_info(lib.mach_task_self(), 22, info, ctypes.byref(n))
    return info[2], info[18]


M = [footprint()]


def done(name):
    T.append((name, time.perf_counter_ns()))
    M.append(footprint())


def main():
    called, root, backend, file = int(sys.argv[1]), *sys.argv[2:5]
    sys.path.insert(0, root)
    import numpy  # noqa: F401

    done("import numpy")
    import scipy.linalg  # noqa: F401
    import scipy.sparse  # noqa: F401

    done("import scipy")
    from pilot import control, runner

    done("import pilot")
    cfg = runner.load_config(track="Austin")
    done("config")
    track = runner.Track(cfg)
    done("track")
    controller = control.make_controller("slip-rl", cfg, file, mpc_backend=backend, policy_backend="numpy")
    done("controller")
    controller.prepare(control.ReferenceData(track.ref, None, None, track.wall_side_clearance))
    done("wall distances")
    first = []

    def instant(sim):  # called at every control instant, before the controller
        if len(first) < 3:
            first.append(time.perf_counter_ns())
            done("simulation" if len(first) == 1 else "first interval" if len(first) == 2 else "second interval")

    r = runner.run(track, controller, a_lat=8.0, mu_scale=1.0, start_s=0.0, disturb=instant)
    done("rest of the lap")
    import json

    assert runner.__file__ == f"{root}/pilot/runner.py", "another copy of the code was imported"
    assert controller.backends["mpc"] == backend and not {"torch", "stable_baselines3"} & set(sys.modules)
    t = [called, *(b for _, b in T)]
    print(json.dumps(dict(steps=[dict(step=n, ms=(b - a) / 1e6, rss_mb=m[0] / 2**20, footprint_mb=m[1] / 2**20) for (n, _), a, b, m in zip(T, t, t[1:], M)],
                          act_ms=[float(x) for x in r.log.act_ms[:3]], act_ms_median=float(r.log.act_ms.median()), outcome=r.metrics["outcome"], lap_time=r.metrics["lap_time"])))


main()
