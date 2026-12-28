"""One lap in a fresh process: time and memory after every step of the start. Called by bench.py, one process per measurement.

    python results/performance/cold.py <clock of the caller when it started this> <controller> <fast: 0 or 1> <policy file or -> <actor: sb3, or a file written by actors.export>

Nothing is imported before the first clock reading, so that the start of the interpreter can be told from the imports. ``perf_counter_ns`` is the
clock of the whole machine here (mach_absolute_time), so the caller's reading and these are on one scale.
"""

import time

T = [("interpreter", time.perf_counter_ns())]
import sys  # noqa: E402


def footprint():
    """(resident, footprint) [bytes] of this process. The footprint is what macOS charges it for, also what is compressed (Activity Monitor: "Memory")."""
    import ctypes

    lib, info, n = ctypes.CDLL(None), (ctypes.c_uint64 * 64)(), ctypes.c_uint32(93)  # TASK_VM_INFO
    lib.task_info(lib.mach_task_self(), 22, info, ctypes.byref(n))
    return info[2], info[18]  # as eight-byte words: virtual_size, (region_count, page_size), resident_size, ... phys_footprint


M = [footprint()]


def done(name):
    T.append((name, time.perf_counter_ns()))
    M.append(footprint())


def main():
    called, name, fast, policy, actor = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4], sys.argv[5]
    sys.path.insert(0, __file__.rsplit("/results/", 1)[0])
    import numpy  # noqa: F401

    done("import numpy")
    import scipy.linalg  # noqa: F401
    import scipy.sparse  # noqa: F401

    done("import scipy")
    from pilot import control, fastmpc, residual_env, runner

    done("import pilot")
    if fast:
        fastmpc.enable()
    cfg = runner.load_config(track="Austin")
    done("config")
    track = runner.Track(cfg)
    done("track")
    if name == "slip-rl":
        if actor == "sb3":
            import torch  # noqa: F401

            done("import torch")
            import stable_baselines3  # noqa: F401

            done("import SB3")
        else:
            sys.path.insert(0, __file__.rsplit("/", 1)[0])
            import actors

            residual_env._MODELS[policy] = actors.NumpyActor.load(actor)  # found there, the controller loads neither torch nor SB3
            done("load actor")
        controller = control.make_controller(name, cfg, policy)
    else:
        controller = control.make_controller(name, cfg)
    done("controller")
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
    import json

    t = [called, *(b for _, b in T)]
    print(json.dumps(dict(steps=[dict(step=n, ms=(b - a) / 1e6, rss_mb=m[0] / 2**20, footprint_mb=m[1] / 2**20) for (n, _), a, b, m in zip(T, t, t[1:], M)],
                          act_ms=[float(x) for x in r.log.act_ms[:3]], act_ms_median=float(r.log.act_ms.median()), outcome=r.metrics["outcome"], lap_time=r.metrics["lap_time"],
                          torch="torch" in sys.modules, kernel=cfg["kernel"])))


main()
