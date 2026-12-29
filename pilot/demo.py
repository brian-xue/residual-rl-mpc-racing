"""Drive one lap and print what happened.

    uv run python -m pilot.demo --track Austin --controller slip-mpc --mu-scale 0.6
    uv run python -m pilot.demo --track Austin --controller slip-rl --seed 2 --mu-scale 0.6 --telemetry --replay
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from .checkpoints import CheckpointError, find, identify
from .closedloop import Track
from .control import BACKENDS, CONTROLLERS, OPT_IN, SLIP_RL, backends_of, make_controller
from .runner import CONFIG, Result, load_config, run, standard_starts

LABELS = {"slip-mpc": "SlipMPC", "slip-rl": "SlipMPC + steering residual"}


def add_lap_options(ap):
    g = ap.add_argument_group("lap")
    g.add_argument("--track", default="Austin", help="Gym-Khana map name; missing maps are downloaded (default: %(default)s)")
    g.add_argument("--mu-scale", type=float, default=1.0, help="true friction / nominal friction; the controllers are not told (default: %(default)s)")
    g.add_argument("--a-lat", type=float, default=8.0, help="requested cornering level of the speed plan [m/s^2]; the config caps it at 4.94, "
                                                            "so only lower values change the plan (default: %(default)s)")
    g.add_argument("--start", type=int, choices=(1, 2, 3), default=1, help="standard start position (default: %(default)s)")
    g.add_argument("--start-s", type=float, help="start at this distance along the line [m] instead")
    g.add_argument("--config", default=str(CONFIG), help="controller, plan and vehicle settings (default: configs/phase1.yaml)")
    g.add_argument("--mpc-backend", choices=(*BACKENDS["mpc"], *OPT_IN["mpc"]), help="which code computes the MPC: fast, or the frozen reference. The lap is the same to the last bit "
                   "(default: what the config says, else fast). The others are experiments, the same up to the solver's tolerance (docs/phase5b.md)")
    g = ap.add_argument_group("policy (slip-rl only)")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--seed", type=int, help="Phase I policy 0, 1 or 2 (default: 2)")
    x.add_argument("--checkpoint", help="path of a policy file")
    g.add_argument("--checkpoint-dir", help="folder with the Phase I policy files")
    g.add_argument("--policy-backend", choices=BACKENDS["policy"], help="who evaluates the policy: Stable-Baselines3, or NumPy with the exported files in policies/, which needs no PyTorch. The same up to rounding "
                                                                        "(default: what the config says, else what --checkpoint is for, else sb3)")
    g = ap.add_argument_group("output")
    g.add_argument("--telemetry", action="store_true", help="save each lap as .csv.gz + .json")
    g.add_argument("--replay", action="store_true", help="save an animated GIF")
    g.add_argument("--out", default="runs", help="output folder (default: %(default)s)")


def parse(ap, argv=None):
    a = ap.parse_args(argv)
    for k in ("mu_scale", "a_lat"):
        if not getattr(a, k) > 0:
            ap.error(f"--{k.replace('_', '-')} must be positive")
    names = a.controllers if hasattr(a, "controllers") else [a.controller]
    if SLIP_RL not in names and (a.seed is not None or a.checkpoint or a.checkpoint_dir or a.policy_backend):
        ap.error(f"--seed, --checkpoint, --checkpoint-dir and --policy-backend apply to {SLIP_RL} only")
    return a


def drive(a, names) -> tuple[Track, list[Result], dict, dict]:
    """Same track object, plan, friction and start state for every controller. Fails before driving if a policy is missing.
    Returns the track, the results, and by controller: which policy it had, and which backends."""
    cfg = load_config(a.config, a.track)
    path = None
    if SLIP_RL in names:
        path = pathlib.Path(a.checkpoint) if a.checkpoint else find(a.seed, a.checkpoint_dir, backends_of(cfg, policy=a.policy_backend)["policy"] or "sb3")
    ctrls = [make_controller(n, cfg, mpc_backend=a.mpc_backend, **(dict(checkpoint=path, policy_backend=a.policy_backend) if n == SLIP_RL else {})) for n in names]
    track = Track(cfg)
    if a.start_s is not None and not 0 <= a.start_s < track.ref.length:
        raise ValueError(f"--start-s must be between 0 and the lap length, {track.ref.length:.1f} m")
    s0 = a.start_s if a.start_s is not None else standard_starts(track)[a.start - 1]
    results = [run(track, c, a.a_lat, a.mu_scale, s0) for c in ctrls]
    return track, results, {SLIP_RL: identify(path)} if path else {}, {c.name: c.backends for c in ctrls}


def _policy(ck):
    if ck is None:
        return "none"
    return f"Phase I seed {ck['phase1_seed']}" if ck["phase1_seed"] is not None else f"{ck['file']} (not a Phase I policy)"


def table(results, checkpoints, backends) -> str:
    q, sc, sp = results[0].cfg["qualifying"], results[0].scenario, results[0].cfg["speed_plan"]
    cap = sp.get("a_lat_cap")
    lat = sc["a_lat"] if cap is None else min(sc["a_lat"], cap)
    rows = [("", lambda r, m: LABELS.get(r.controller, r.controller)), ("policy", lambda r, m: _policy(checkpoints.get(r.controller))),
            ("outcome", lambda r, m: m["outcome"] if m["fail_s"] is None else f"{m['outcome']} at {m['fail_s']:.1f} m, {r.end['t']:.2f} s"),
            ("safe lap", lambda r, m: "yes" if m["safe"] else "no"),
            ("qualifying lap", lambda r, m: "yes" if m["qualifying"] else f"no ({m['status']})"),
            ("lap time", lambda r, m: "-" if m["lap_time"] is None else f"{m['lap_time']:.2f} s"),
            ("lap time / requested plan", lambda r, m: "-" if m["lap_time_ratio"] is None else f"{m['lap_time_ratio']:.3f}"),
            ("max / RMS distance from line", lambda r, m: f"{100 * m['max_ey']:.1f} / {100 * m['rms_ey']:.1f} cm"),
            ("top speed", lambda r, m: f"{m['vmax']:.2f} m/s"), ("max sideslip", lambda r, m: f"{m['beta_max']:.3f} rad"),
            ("RMS steering change per step", lambda r, m: "-" if m["dsteer_rms"] is None else f"{m['dsteer_rms']:.4f} rad"),
            ("solver failures", lambda r, m: str(m["solver_failures"])),
            ("backends", lambda r, m: ", ".join(f"{part}: {name}" for part, name in backends[r.controller].items())),
            ("controller step, median / p99", lambda r, m: f"{m['step_ms_median']:.2f} / {m['step_ms_p99']:.2f} ms")]
    cells = [[name] + [f(r, r.metrics) for r in results] for name, f in rows]
    w = [max(len(c[i]) for c in cells) for i in range(len(cells[0]))]
    head = [f"{sc['track']}, friction {sc['mu_scale']:g} of nominal, start at {sc['start_s']:g} m",
            f"plan: cornering {lat:.2f} m/s^2 (requested {sc['a_lat']:g}), top speed {sp['v_cap']:g} m/s, "
            f"accelerating / braking {sp['a_acc']:g} / {sp['a_dec']:g} m/s^2, {results[0].metrics['plan_lap_time']:.2f} s per lap", ""]
    out = head + ["  ".join(c.ljust(n) for c, n in zip(row, w)).rstrip() for row in cells]
    if any(r.metrics["status"] == "speed_tolerance" for r in results):
        out += ["", f"Not qualifying because of speed only: the limit is {q['max_lap_time_ratio']:g} x the requested {sc['a_lat']:g} m/s^2 plan, "
                    f"and the config caps cornering at {lat:.2f}."]
    return "\n".join(out)


def name(r, checkpoints):
    ck, sc = checkpoints.get(r.controller), r.scenario
    tag = "" if ck is None else f"_seed{ck['phase1_seed']}" if ck["phase1_seed"] is not None else f"_{pathlib.Path(ck['file']).stem}"
    return f"{sc['track']}_mu{sc['mu_scale']:g}_alat{sc['a_lat']:g}_s{sc['start_s']:g}_{r.controller}{tag}"


def outputs(a, track, results, checkpoints, backends):
    if not (a.telemetry or a.replay):
        return
    from . import telemetry

    out = pathlib.Path(a.out)
    tels = [telemetry.from_result(r, track, checkpoints.get(r.controller)) for r in results]
    for r, tel in zip(results, tels):
        tel.meta["backends"] = backends[r.controller]
    print()
    if a.telemetry:
        for r, tel in zip(results, tels):
            print("telemetry:", telemetry.save(tel, out / name(r, checkpoints)))
    if a.replay:
        from .replay import render

        base = name(results[0], checkpoints)
        path = out / (f"{base}.gif" if len(results) == 1 else f"{base.replace('_' + results[0].controller, '')}_compare.gif")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("replay:", render(tels, path, track=track))


def execute(a, names):
    try:
        track, results, cks, used = drive(a, names)
    except (CheckpointError, ValueError, OSError) as err:
        sys.exit(f"error: {err}")
    print(table(results, cks, used))
    outputs(a, track, results, cks, used)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pilot.demo", description="Drive one lap and print what happened.")
    ap.add_argument("--controller", choices=CONTROLLERS, default="slip-mpc", help="slip-rl adds the learned steering residual (default: %(default)s)")
    add_lap_options(ap)
    a = parse(ap, argv)
    execute(a, [a.controller])


if __name__ == "__main__":
    main()
