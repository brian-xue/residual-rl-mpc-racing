"""Does the packaged Phase I controller still drive exactly like the experiment it came from?

    uv run python -m pilot.baseline check            # quick: Austin, a few laps
    uv run python -m pilot.baseline check --full     # four tracks, every condition, three seeds (a few minutes)
    uv run python -m pilot.baseline check --mpc-backend reference     # the frozen MPC code instead of the one that drives by default
    uv run python -m pilot.baseline freeze           # write baselines/phase1/ again (only for a new baseline version)

``check`` drives every lap twice: with ``pilot.runner``, and with the original, unchanged runner in
results/analysis/generalization/common.py. Start state, speed plan, policy inputs, commands, residuals, every logged
state, outcome, lap time and errors must be equal bit for bit. It also compares with the laps saved in that study
(laps_seen.csv) and with this baseline's own reference (reference_laps.csv). Those two were computed on one machine
(macOS arm64), so elsewhere small differences are expected; they are reported, with ``--tolerance`` for a pass.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import pathlib
import platform
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import inference, residual_env
from .checkpoints import CheckpointError, find, manifest, sha256
from .control import BACKENDS, backends_of, make_controller
from .runner import CONFIG, ROOT, STATE, load_config, run, standard_starts
from .telemetry import _git, versions

DIR = ROOT / "baselines/phase1"
REFERENCE = ROOT / "results/analysis/generalization"
TRACKS = ("Austin", "Catalunya", "Silverstone", "Spielberg")
CONDITIONS = ((8.0, 1.0), (8.0, 0.8), (8.0, 0.65), (8.0, 0.6), (8.0, 0.55), (4.0, 0.6), (3.0, 1.0))  # (a_lat, mu_scale)
PERTURBED = dict(ey0=0.2, epsi0=-0.1, dv0=0.5)
ARMS = ("slip-mpc", "slip-rl:0", "slip-rl:1", "slip-rl:2")
KEY = ["controller", "track", "a_lat", "mu_scale", "start_s", "ey0", "epsi0", "dv0"]
# reference_laps.csv / metrics name -> column of the original runner's result
METRICS = dict(outcome="outcome", lap_time="lap_time", off_track_steps="off", solver_failures="fails", max_ey="max_ey", rms_ey="rms_ey",
               fail_s="fail_s", vmax="vmax", beta_max="beta_max", dsteer_rms="dsteer_rms")
SOURCES = ("configs/phase1.yaml", "pilot/closedloop.py", "pilot/control.py", "pilot/geometry.py", "pilot/mpc.py", "pilot/reference.py",
           "pilot/residual_env.py", "pilot/runner.py", "pilot/sim.py", "pilot/tires.py", "pilot/trim.py", "pilot_core/src/kernel.rs",
           "uv.lock", "results/analysis/generalization/common.py")
_C: dict = {}


def original():
    """The experiment's runner, loaded from its file (it is not part of the package)."""
    if "mod" not in _C:
        spec = importlib.util.spec_from_file_location("_phase1_reference", REFERENCE / "common.py")
        _C["mod"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_C["mod"])
    return _C["mod"]


def tracks(name):
    if name not in _C:
        from .closedloop import Track

        _C[name] = Track(load_config(track=name))
    return _C[name]


def jobs(full: bool, arms=ARMS):
    if not full:
        return [("Austin", c, k, False) for c in arms if c in ("slip-mpc", "slip-rl:2") for k in ((8.0, 1.0, 0), (8.0, 0.6, 0), (4.0, 0.6, 1))] + \
               [("Austin", c, (8.0, 0.6, 0), True) for c in arms if c in ("slip-mpc", "slip-rl:2")]
    return [(t, c, (a, m, i), False) for t in TRACKS for c in arms for a, m in CONDITIONS for i in range(3)] + \
           [(t, c, (8.0, 0.6, 0), True) for t in TRACKS for c in arms]


class Recorder:
    """Records every policy input built by ``inference.build_obs`` (both runners use that function)."""

    def __enter__(self):
        self.seen, self.f = [], inference.build_obs
        inference.build_obs = lambda *a, **k: self.seen.append(self.f(*a, **k)) or self.seen[-1]
        return self.seen

    def __exit__(self, *_):
        inference.build_obs = self.f


def max_diff(a, b) -> float:
    """Largest absolute difference; 0 only if equal bit for bit (NaN = NaN), inf if shapes differ."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    if np.array_equal(a, b, equal_nan=True):
        return 0.0
    d = np.abs(a - b)
    return float("inf") if (np.isnan(a) != np.isnan(b)).any() else float(np.nanmax(d))


def use_policy(com, path, force=False):
    """Let the original runner load ``path``. It only knows the training folders, which hold no policy in a fresh clone."""
    def from_rc(p, rc):
        return residual_env.ResidualPolicy.from_rc(str(path) if force or not pathlib.Path(p).is_file() else p, rc)

    com.ResidualPolicy = types.SimpleNamespace(from_rc=from_rc)


def pair(job, checkpoint=None, mpc_backend=None):
    """Drive one lap with both runners. Returns (key + metrics of the packaged lap, {quantity: max difference}).
    ``mpc_backend`` is that of the packaged controller. The original runner always has the frozen MPC, ``pilot.mpc.SlipMPC``."""
    tname, arm, (a_lat, mu, i), perturbed = job
    tk, com = tracks(tname), original()
    name, _, seed = arm.partition(":")
    path = (checkpoint or find(int(seed))) if seed else None
    ctrl = make_controller(name, tk.cfg, path, mpc_backend=mpc_backend)
    key = ("ctrl", arm, tname, str(path), mpc_backend)
    if seed and key in _C and _C[key].policy.model is not ctrl.policy.model:
        del _C[key]  # there is another policy in the file now
    ctrl = _C.setdefault(key, ctrl)  # reused: resets are tested too
    pert = PERTURBED if perturbed else {}
    start = standard_starts(tk)[i]
    with Recorder() as obs_new:
        r = run(tk, ctrl, a_lat, mu, start, **pert)
    j = com.job(f"R/s{seed}" if seed else "SE", tname, a_lat, mu, com.starts(tname)[i], **pert)
    if path:
        use_policy(com, path, force=checkpoint is not None)
    with Recorder() as obs_old:
        old, tr = com.drive(j, trace=True)
    if seed and (not obs_new or not obs_old):
        raise RuntimeError("Missing policy input observations for a residual lap")
    log = r.log
    tk_old, cap = com.track(tname)[1], tk.cfg["speed_plan"]["a_lat_cap"]
    d = {
        "start position": max_diff(start, j["start_s"]),
        "speed plan": max_diff(tk.plan(min(a_lat, cap), None, True), tk_old.plan(min(a_lat, cap), None, True)),
        "initial state": max_diff(log.loc[0, list(STATE)], tr.loc[0, list(STATE)]),
        "policy inputs": max_diff(obs_new, obs_old),
        "steering command": max_diff(log.delta_cmd, tr.delta_cmd),
        "acceleration command": max_diff(log.accel_cmd, tr.a_mpc + tr.a_res),
        "steering residual": max_diff(log.delta_res, tr.delta_res),
        "acceleration residual": max(float(log.a_res.abs().max()), float(tr.a_res.abs().max())),
        "MPC commands": max(max_diff(log.delta_mpc, tr.delta_mpc), max_diff(log.a_mpc, tr.a_mpc)),
        "trajectory": max(max_diff(log[c], tr[c]) for c in ("t", "progress", "s", "e_y", "e_psi", *STATE)),
        "end of lap": max(max_diff(r.end["t"], old["t_end"]), max_diff(r.end["e_y"], old["end_ey"])),
        "outcome": 0.0 if r.metrics["outcome"] == old["outcome"] else float("inf"),
        "lap time and errors": max(max_diff(np.nan if r.metrics[n] is None else r.metrics[n], old[o]) for n, o in METRICS.items() if n != "outcome"),
    }
    row = dict(controller=arm, track=tname, a_lat=a_lat, mu_scale=mu, start_s=start, ey0=0.0, epsi0=0.0, dv0=0.0, **{n: r.metrics[n] for n in METRICS}, safe=r.metrics["safe"])
    return {**row, **pert}, d


def _pairs(js, mpc_backend=None):
    return [pair(j, mpc_backend=mpc_backend) for j in js]


def drive(js, workers, mpc_backend=None):
    if workers == 1:
        return _pairs(js, mpc_backend)
    chunks = [c for t in dict.fromkeys(j[0] for j in js) for tj in [[j for j in js if j[0] == t]] for c in (tj[i::4] for i in range(4)) if c]
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(_pairs, c, mpc_backend) for c in chunks]):
            out += f.result()
            print(f"  {len(out)} of {len(js)} lap pairs", flush=True)
    return out


def compare_saved(new: pd.DataFrame, saved: pd.DataFrame):
    """Match laps on KEY. Returns (laps compared, outcomes that differ, largest metric difference)."""
    m = new.merge(saved, on=KEY, suffixes=("", "_ref"))
    cols = [c for c in METRICS if c != "outcome"]
    diff = max((max_diff(m[c].astype(float), m[c + "_ref"].astype(float)) for c in cols), default=0.0) if len(m) else 0.0
    return len(m), int((m.outcome != m.outcome_ref).sum()), diff


def historical() -> pd.DataFrame:
    d = pd.read_csv(REFERENCE / "laps_seen.csv").rename(columns={v: k for k, v in METRICS.items()})
    d["controller"] = d.arm.map({"SE": "slip-mpc", **{f"R/s{s}": f"slip-rl:{s}" for s in range(3)}})
    return d[(d.init == "trim") & (d.dur == 0) & d.controller.notna()]


def available_arms():
    arms = []
    for a in ARMS:
        try:
            if ":" in a:
                find(int(a.split(":")[1]))
            arms.append(a)
        except CheckpointError as e:
            print(f"SKIPPED {a}: {e}")
    return tuple(arms)


def check(full=False, workers=8, tolerance=0.0, saved=True, mpc_backend=None):
    t0, arms = time.time(), available_arms()
    js = jobs(full, arms)
    res = drive(js, workers if full else min(workers, 2), mpc_backend)
    new, diffs = pd.DataFrame([r for r, _ in res]), pd.DataFrame([d for _, d in res])
    print(f"\n{len(new)} laps driven by both runners, the packaged one with the MPC backend {backends_of(load_config(), mpc=mpc_backend)['mpc']} ({(new.outcome == 'completed').sum()} completed, "
          f"{(new.outcome != 'completed').sum()} not), {time.time() - t0:.0f} s\nlargest difference, packaged - original:")
    for c in diffs:
        print(f"  {c:22s} {diffs[c].max():g}")
    ok = bool((diffs.to_numpy() == 0).all())
    for label, ref in (("laps saved by the study", historical), ("this baseline's reference laps", lambda: pd.read_csv(DIR / "reference_laps.csv"))):
        if not saved:
            break
        n, bad, d = compare_saved(new, ref())
        fine = bad == 0 and d <= tolerance and n > 0
        print(f"against {label}: {n} laps, {bad} different outcomes, largest metric difference {d:g}{'' if fine else '  <-- FAIL'}")
        ok &= fine
    skipped = len(ARMS) - len(arms)
    print(("PASS" if ok else "FAIL") + (f" ({skipped} of {len(ARMS)} controllers skipped: policy files missing)" if skipped else ""))
    return ok, new


def freeze(workers=8):
    """Refuses unless every policy is present and the packaged laps equal the original runner's."""
    git = _git()
    if git["modified"]:
        sys.exit("error: commit the code first; the manifest records the commit it was made from")
    if available_arms() != ARMS:
        sys.exit("error: all three policies are needed")
    res = drive(jobs(True), workers, "reference")
    if any(v != 0 for _, d in res for v in d.values()):
        sys.exit("error: the packaged controller does not match the original runner")
    new = pd.DataFrame([r for r, _ in res]).sort_values(KEY).reset_index(drop=True)
    n, bad, d = compare_saved(new, historical())
    if bad or d:
        sys.exit("error: laps differ from those saved by the study")
    new.to_csv(DIR / "reference_laps.csv", index=False)
    std = new[(new.ey0 == 0) & (new.mu_scale >= 0.6)]
    maps = pathlib.Path.home() / ".gymkhana/maps"
    m = dict(
        name="phase1", version=1, created=datetime.date.today().isoformat(), source_commit=git["commit"],
        source_sha256={p: sha256(ROOT / p) for p in SOURCES},
        controller_config=str(CONFIG.relative_to(ROOT)), config=load_config(),
        checkpoints=[{k: e[k] for k in ("seed", "asset", "sha256")} for e in manifest()["checkpoints"]], default_seed=manifest()["default_seed"],
        maps=dict(source="github.com/TeoIlie/F1TENTH_Racetracks v1.4.0 (via gymkhana)",
                  sha256={t: {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((maps / t).iterdir()) if f.is_file()} for t in TRACKS}),
        platform=dict(system=platform.system(), release=platform.release(), machine=platform.machine(), python=platform.python_version()),
        versions=versions(),
        conditions=dict(tracks=TRACKS, a_lat_mu_scale=CONDITIONS, starts="pilot.runner.standard_starts (3 per track)", init="trim", perturbed=dict(a_lat=8.0, mu_scale=0.6, start=1, **PERTURBED)),
        definitions=dict(safe="completed, never fully off track, no solver failure, max |e_y| <= 0.5 m"),
        verified=dict(laps=len(new), against="results/analysis/generalization/common.py", largest_difference=0.0, also_equal_to_saved_study_laps=n),
        reference_laps="reference_laps.csv",
        summary_standard_starts_mu_from_0_6={c: dict(laps=len(g), completed=int((g.outcome == "completed").sum()), safe=int(g.safe.sum()),
                                                     mean_rms_ey_completed_m=round(float(g[g.outcome == "completed"].rms_ey.mean()), 5)) for c, g in std.groupby("controller")},
    )
    (DIR / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {DIR.relative_to(ROOT)}/manifest.json and reference_laps.csv: {len(new)} laps, {n} also equal to the study's saved laps")


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.baseline", description="Check the packaged Phase I controller against the original experiment.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="drive laps with both runners and compare them")
    c.add_argument("--full", action="store_true", help="four tracks, all conditions, three seeds")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--tolerance", type=float, default=0.0, help="largest accepted metric difference to the SAVED laps (other machines); "
                                                                "the two runners must always agree exactly")
    c.add_argument("--mpc-backend", choices=BACKENDS["mpc"], help="of the packaged controller (default: fast)")
    f = sub.add_parser("freeze", help="write a new baseline manifest")
    f.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "freeze":
        return freeze(a.workers)
    sys.exit(not check(a.full, a.workers, a.tolerance, mpc_backend=a.mpc_backend)[0])


if __name__ == "__main__":
    main()
