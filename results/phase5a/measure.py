"""How fast is it now? The measurements of docs/phase5a.md. Plan and criteria: configs/phase5a.yaml.

The variants "before" run the code of the commit before the phase, from a checkout of its own, and one part runs in an installation without PyTorch:

    git worktree add ../racing-before f3f9e54
    UV_PROJECT_ENVIRONMENT=../racing-light uv sync --no-group train
    PYTHONPATH=. uv run python results/phase5a/measure.py run --before ../racing-before --light ../racing-light --out runs/phase5a       # about 30 minutes
    PYTHONPATH=. uv run python results/phase5a/measure.py run --parts cold ...                                                          # some parts
    PYTHONPATH=. uv run python results/phase5a/measure.py run --try --out runs/try ...                                                  # two minutes, to find mistakes. No results

Laps, pushes, clock, quiet rule and statistics are those of the performance baseline (results/performance/bench.py), which is imported and not changed. Every
measurement is a fresh process, and only one runs at a time. Leave the machine alone meanwhile.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "performance")]
import bench as base  # noqa: E402
import variants as V  # noqa: E402

P, clock, ticks = V.C["parts"], base.clock, base.ticks
PARTS = ("laps", "stages", "python", "paced", "cold", "light", "first_ever", "prepare", "infer", "sizes")


class Instants:
    """Given to ``pilot.runner.run(disturb=...)``: notes when every control instant comes, then asks what pushes the car. The time from one to the next is
    the control interval: the controller, the plant and everything in between. No other mark is needed for it."""

    def __init__(self, inner):
        self.inner, self.at = inner, []

    def __call__(self, sim):
        self.at.append(clock())
        return self.inner(sim) if self.inner else None


# ------------------------------------------------------------------------------------------------------ measuring processes
def job_laps(job):
    """Laps of one variant in random order. The order is that of the round, the same for every variant."""
    from pilot import runner

    marks = None
    if job["marks"]:
        import marks
    names, v = job["scenarios"], job["variant"]
    scs, tracks = {n: base.scenarios()[n] for n in names}, base.tracks_of(names, job["kernel"])
    starts = {t: runner.standard_starts(tk) for t, tk in tracks.items()}
    controller = V.make(v, next(iter(tracks.values())).cfg, job["file"])
    tape = marks.Marks("stages") if marks else None

    def drive(n, sc, duration=None):
        tk = tracks[sc["track"]]
        push = base.Pushes(sc, tk.ref.length) if "every_m" in sc else None
        hook = base.Paced(push) if job["paced"] else Instants(push)
        gc.collect()
        fixed, b0, c0 = base.pace(), base.busy(), time.process_time()
        with tape or contextlib.nullcontext():
            t0 = clock()
            r = (tape.run if tape else runner.run)(tk, controller, a_lat=base.C["a_lat"], mu_scale=sc["mu_scale"], start_s=starts[sc["track"]][sc["start"]], disturb=hook, duration=duration)
            t1 = clock()
        c1, b1 = time.process_time(), base.busy()
        return r, hook, t0, t1, fixed, max((b1 - b0) - (c1 - c0), 0) / ((t1 - t0) / 1e9)

    for t in tracks:  # the first second on a track loads what is kept afterwards: simulator, geometry, wall distances
        drive("", dict(track=t, **base.C["normal"]), duration=1.0)
        if tape:
            tape.take(clock())
    rng = np.random.default_rng([V.C["seed"], zlib.crc32(job["part"].encode()), job["round"]])
    todo = [*([] if job["paced"] else [(names[0], True)]), *((n, False) for n in rng.permutation(names))]
    who, laps, steps, stages = dict(part=job["part"], variant=v, kernel=job["kernel"], round=job["round"]), [], [], []
    for i, (n, warm_up) in enumerate(todo):
        r, hook, t0, t1, fixed, others = drive(n, scs[n], job.get("duration"))
        marked = tape.take(t1) if tape else None
        V.check(v, controller)
        if warm_up:
            continue
        k = len(r.log)
        laps.append({**who, "order": i, "scenario": n, "wall_ms": (t1 - t0) / 1e6, "intervals": k, "background_cores": round(others, 3), "fixed_work_ms": round(fixed, 4), "digest": base.digest(r.log),
                     **{m: r.metrics[m] for m in ("outcome", "safe", "lap_time", "max_ey", "solver_failures")}, **(dict(late_ms_max=np.max(hook.late) * 1e3) if job["paced"] else {})})
        d = pd.DataFrame({**who, "scenario": n, "step": np.arange(k), "act": ticks(r.log.act_ms * 1e6), "solve": ticks(r.log.solve_ms * 1e6)})
        if not job["paced"]:
            d["interval"] = np.r_[ticks(np.diff(hook.at)), -1][:k]  # the last one has no end
        if marked is None:
            steps.append(d)
            continue
        ids = {s: j for s, j in marks.ID.items() if s in marks.STAGES and s not in ("setup", "finish")}
        d = d.drop(columns=["act", "solve", "interval"]).assign(**{s: ticks(marked.ns[1:-1, j]) for s, j in ids.items()})
        for j, name in enumerate(marks.SOLVER):
            d[f"osqp_{name}"] = ticks(marked.solver[:, j] * 1e9) if name.endswith("_time") else marked.solver[:, j].astype(int)
        stages.append(d)
    return dict(laps=pd.DataFrame(laps), steps=pd.concat(steps) if steps else None, stages=pd.concat(stages) if stages else None)


def job_prepare(job):
    """The wall distances: on a new track, and once the track has them. A reset of the controller with and without them."""
    from pilot.closedloop import Track
    from pilot.control import ReferenceData
    from pilot.runner import load_config

    rows = []
    for i in range(job["repeats"] + 1):
        for t in base.C["tracks"]:
            cfg = load_config(track=t)
            a = clock()
            track = Track(cfg)
            b = clock()
            c = V.make("all", cfg, job["file"])
            d = clock()
            ref = ReferenceData(track.ref, None, None, track.wall_side_clearance)
            at = [clock()]
            for f in (c.prepare, c.prepare, c.reset, c.reset):
                f(ref)
                at.append(clock())
            if i:  # the first round warms up
                rows.append(dict(track=t, run=i, points=track.ref.n, track_ms=(b - a) / 1e6, controller_ms=(d - b) / 1e6, **{k: x / 1e6 for k, x in zip(("prepare_new_ms", "prepare_again_ms", "reset_ms", "reset_again_ms"), np.diff(at))}))
    return dict(prepare=pd.DataFrame(rows))


def job_infer(job):
    """One action, by Stable-Baselines3 and by NumPy, on the observations of the policy's own twelve laps. And how long loading takes."""
    from pilot import runner
    from pilot.checkpoints import find
    from pilot.residual_env import load_model

    rng, tracks, times, agree, info = np.random.default_rng(V.C["seed"]), base.tracks_of(base.scenarios(), "rust"), [], [], {}
    cfg = next(iter(tracks.values())).cfg
    for seed in (0, 1, 2):
        files = {w: find(seed, backend=w) for w in ("sb3", "numpy")}
        ways, seen = {w: load_model(str(f)) for w, f in files.items()}, []
        c = V.make("fast", cfg, str(files["sb3"]))

        class Listener:
            def predict(self, obs, **k):
                seen.append(obs.copy())  # noqa: B023
                return ways["sb3"].predict(obs, **k)  # noqa: B023

        c.policy.model = Listener()
        for sc in base.scenarios().values():
            base.one(runner.run, tracks[sc["track"]], c, sc)
        a, b = (np.array([w.predict(x, deterministic=True)[0] for x in seen], float) for w in ways.values())
        d = np.abs(a - b)
        agree.append(dict(policy=seed, observations=len(seen), action_off=d[:, 0].max(), action_off_accel=d[:, 1].max(), equal_percent=100 * float((d.max(axis=1) == 0).mean())))
        for p in range(job["repeats"] + 1):
            for w in rng.permutation(list(ways)):
                f, t = ways[w].predict, np.empty(len(seen), np.int64)
                for i, x in enumerate(seen):
                    t0 = clock()
                    f(x, deterministic=True)
                    t[i] = clock() - t0
                if p:
                    q = np.percentile(t, [50, 95, 99])
                    times.append(dict(policy=seed, way=w, run=p, n=len(t), mean_us=t.mean() / 1e3, median_us=q[0] / 1e3, p95_us=q[1] / 1e3, p99_us=q[2] / 1e3, max_us=t.max() / 1e3))
        load = {}
        for w, f in files.items():
            x = []
            for _ in range(12):
                t0 = clock()
                load_model(str(f))
                x.append((clock() - t0) / 1e6)
            load[w] = float(np.median(x[2:]))
        info[f"policy {seed}"] = dict(load_ms=load, file_bytes={w: pathlib.Path(f).stat().st_size for w, f in files.items()})
    return dict(infer=pd.DataFrame(times), infer_agreement=pd.DataFrame(agree), load=info)


# ------------------------------------------------------------------------------------------------------------ sizes, not timed
def size_of(folder) -> int:
    """[bytes] on disk, as ``du`` counts them, but without what Python and numba compile later: an environment that has been used has more of that."""
    files = [os.path.join(d, f) for d, _, names in os.walk(folder) if "__pycache__" not in d.split(os.sep) for f in names]
    return sum({(s.st_dev, s.st_ino): s.st_blocks * 512 for s in map(os.lstat, files)}.values())


def largest(env, n=10) -> dict:
    site = next(pathlib.Path(env).glob("lib/python3*/site-packages"))
    d = {x.name: size_of(x) for x in site.iterdir() if x.is_dir() and not x.name.endswith(".dist-info")}
    return dict(sorted(d.items(), key=lambda kv: -kv[1])[:n])


def downloads(groups, system="Linux", machine="x86_64") -> dict:
    """[bytes] of all wheels that uv.lock names for a platform, without installing them: computed, not measured. Python 3.11, without the Rust core."""
    import tomllib

    from packaging.markers import Marker

    env = dict(sys_platform=system.lower(), platform_system=system, platform_machine=machine, python_version="3.11", python_full_version="3.11.14", implementation_name="cpython", platform_python_implementation="CPython", os_name="posix", extra="")
    tags = dict(Linux=("manylinux", machine), Darwin=("macosx", "arm64"))[system]
    lock = tomllib.loads((V.ROOT / "uv.lock").read_text())["package"]
    holds = lambda d: "marker" not in d or Marker(d["marker"]).evaluate(env)  # noqa: E731
    pick = lambda d: next(p for p in lock if p["name"] == d["name"] and d.get("version") in (None, p.get("version")))  # noqa: E731
    root = next(p for p in lock if p["name"] == "residual-rl-mpc-racing")
    todo, seen = [d for d in [*root["dependencies"], *(d for g in groups for d in root["dev-dependencies"][g])] if holds(d)], {}
    while todo:
        p = pick(todo.pop())
        if p["name"] in seen:
            continue
        fits = [w["size"] for w in p.get("wheels", []) if (n := w["url"].rsplit("/", 1)[-1])[:-4].endswith("-any") or (("cp311-cp311" in n or "abi3" in n or "py3-none" in n or "py2.py3-none" in n) and tags[0] in n and (tags[1] in n or "universal2" in n))]
        seen[p["name"]] = min(fits) if fits else None
        todo += [d for d in p.get("dependencies", []) if holds(d)]
    return dict(packages=len(seen), bytes=sum(x or 0 for x in seen.values()), without_a_wheel=sorted(k for k, x in seen.items() if x is None))


def sizes(light, only_numpy) -> dict:
    files = lambda folder, pattern: {f.name: f.stat().st_size for f in sorted(pathlib.Path(folder).glob(pattern))}  # noqa: E731
    from pilot.checkpoints import EXPORTED, find

    envs = {"full": V.ROOT / ".venv", "light": light, "only NumPy": only_numpy}
    return dict(sizes=dict(
        policies=dict(sb3={f"arm-r-seed{s}.zip": pathlib.Path(find(s)).stat().st_size for s in (0, 1, 2)}, numpy=files(EXPORTED, "*.npz"), manifest=(EXPORTED / "manifest.json").stat().st_size),
        environments={k: dict(bytes=size_of(e), packages=len(list(next(pathlib.Path(e).glob("lib/python3*/site-packages")).glob("*.dist-info"))), largest=largest(e)) for k, e in envs.items() if e},
        downloads={f"{s}, {k}": downloads(g, s) for s in ("Darwin", "Linux") for k, g in (("full", ["train"]), ("light", []))}))


# --------------------------------------------------------------------------------------------------------------------- all of it
def cold(variant, i, part, python, root, file, clean=False) -> pd.DataFrame:
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as d:
        if clean:
            env.update(PYTHONPYCACHEPREFIX=f"{d}/bytecode", NUMBA_CACHE_DIR=f"{d}/numba")
        base.wait_for_quiet()
        r = subprocess.run([str(python), str(HERE / "start.py"), str(clock()), str(root), variant, file or "-"], capture_output=True, text=True, env=env, cwd=root)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    x = json.loads(r.stdout.strip().splitlines()[-1])
    assert x["code"], "another copy of the code was imported"
    who = dict(part=part, variant=variant, run=i, act1_ms=x["act_ms"][0], act2_ms=x["act_ms"][1], act3_ms=x["act_ms"][2], act_median_ms=x["act_ms_median"], torch=x["torch"], sb3=x["sb3"], outcome=x["outcome"], lap_time=x["lap_time"])
    return pd.DataFrame([{**who, "order": k, **s} for k, s in enumerate(x["steps"])])


def process(kind, job) -> dict:
    """One measuring process, once the machine is quiet. Returns its tables."""
    quiet = base.wait_for_quiet()
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "PYTHONPATH": job["root"]}  # whose ``pilot`` it imports
        r = subprocess.run([sys.executable, str(HERE / "measure.py"), "job", kind, json.dumps({**job, "to": d})], env=env, cwd=job["root"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{kind} {job}\n{r.stderr[-3000:]}")
        out = {f.stem: pd.read_pickle(f) for f in pathlib.Path(d).glob("*.pkl")}
    if "laps" in out:
        out["laps"]["busy_before"] = quiet
    return out


def plan(part, roots, few=False) -> list[dict]:
    """The processes of a part, in their order: rounds, and in each round the variants in random order."""
    rng, out = np.random.default_rng([V.C["seed"], zlib.crc32(part.encode())]), []
    names = {"laps": list(base.scenarios()), "stages": list(base.scenarios()), "python": base.C["few"], "paced": ["Spielberg pushes"]}[part]
    more = dict(duration=3.0) if few else {}
    for r in range(P[part]["processes"]):
        for v in rng.permutation(P[part]["variants"]):
            v = str(v)
            out.append(dict(part=part, variant=v, round=r, scenarios=names[-2:] if few else names, kernel=P[part]["kernel"], marks=part == "stages", paced=part == "paced", file=V.file_of(v), root=str(roots[V.parts_of(v)[0]]), **more))
    return out


def source_hashes(roots) -> dict:
    sha = lambda files: hashlib.sha256(b"".join(p.read_bytes() for p in sorted(files))).hexdigest()  # noqa: E731
    own = [V.ROOT / "configs/phase5a.yaml", *(HERE / f"{n}.py" for n in ("variants", "same", "measure", "start"))]
    return {**{f"pilot, {k}": sha((r / "pilot").glob("*.py")) for k, r in roots.items()}, **{str(p.relative_to(V.ROOT)): sha([p]) for p in own}, **{k: v for k, v in base.source_hashes().items() if "/" in k}}


def cmd_run(a):
    out, light, only_numpy = pathlib.Path(a.out), a.light and pathlib.Path(a.light).resolve(), a.only_numpy and pathlib.Path(a.only_numpy).resolve()
    out.mkdir(parents=True, exist_ok=True)
    roots = {"old": pathlib.Path(a.before).resolve() if a.before else None, "new": V.ROOT}
    if roots["old"] is None or base.source_hashes()["pilot"] == hashlib.sha256(b"".join(p.read_bytes() for p in sorted((roots["old"] / "pilot").glob("*.py")))).hexdigest():
        sys.exit("error: --before must be a checkout of the commit before this phase")
    if a.few:
        base.C["quiet"]["wait_max_s"] = 0
        for p in P.values():
            p.update({k: 1 for k in ("processes", "repeats") if k in p})
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    t0, rng = time.monotonic(), np.random.default_rng(V.C["seed"] + 1)
    say = lambda *x: print(f"[{time.monotonic() - t0:6.0f} s]", *x, flush=True)  # noqa: E731
    file = out / "machine.json"
    runs = json.loads(file.read_text()) if file.exists() else []
    info = base.machine()
    info["source_sha256"] = source_hashes(roots)
    file.write_text(json.dumps([*runs, dict(parts=a.parts, **info)], indent=1) + "\n")
    try:
        for part in [p for p in PARTS if p in a.parts]:
            tables, infos = collections.defaultdict(list), {}
            if part in ("laps", "stages", "python", "paced"):
                for job in plan(part, roots, a.few):
                    say(part, job["round"], job["variant"])
                    for name, x in process("laps", job).items():
                        tables[name].append(x)
            elif part in ("cold", "light", "first_ever"):
                for i in range(-1, P[part]["processes"]):  # the first round only fills the caches of each installation, if they are to be filled
                    if i < 0 and (part == "first_ever" or a.few):
                        continue
                    say(part, i)
                    for v in rng.permutation(P[part]["variants"]):
                        v = str(v)
                        in_light = part == "light" or (part == "first_ever" and V.parts_of(v)[0] == "new")
                        python = pathlib.Path(light) / "bin/python" if in_light else sys.executable
                        x = cold(v, i, part, python, roots[V.parts_of(v)[0]], V.file_of(v), clean=part == "first_ever")
                        if i >= 0:
                            tables["cold"].append(x)
            elif part == "sizes":
                infos = sizes(light, only_numpy)
            else:
                say(part)
                for name, x in process(part, dict(root=str(V.ROOT), file=V.file_of("all"), repeats=P[part]["repeats"])).items():
                    (tables[name].append(x) if isinstance(x, pd.DataFrame) else infos.update({name: x}))
            for name, x in tables.items():
                d, big = pd.concat(x, ignore_index=True), name in ("steps", "stages")
                path = out / f"{name}.csv{'.gz' * big}"
                if "part" in d and path.exists():
                    old = pd.read_csv(path)
                    d = pd.concat([old[old.part != part], d], ignore_index=True)
                d.to_csv(path, index=False, float_format="%.6g", **(dict(compression=dict(method="gzip", mtime=0)) if big else {}))
            for name, x in infos.items():
                (out / f"{name}.json").write_text(json.dumps(x, indent=1, default=float) + "\n")
    finally:
        awake.terminate()
    say("done")


def cmd_job(a):
    job = json.loads(a.job)
    import pilot

    assert pathlib.Path(pilot.__path__[0]).resolve().parent == pathlib.Path(job["root"]).resolve(), "another copy of the code was imported"
    for name, x in globals()[f"job_{a.kind}"](job).items():
        if x is not None:
            pd.to_pickle(x, f"{job['to']}/{name}.pkl")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--before", help="checkout of the commit before this phase")
    p.add_argument("--light", help="an environment made with `uv sync --no-group train`")
    p.add_argument("--only-numpy", help="an environment with NumPy and nothing else, for its size")
    p.add_argument("--out", default=str(V.ROOT / "runs/phase5a"))
    p.add_argument("--try", dest="few", action="store_true", help="one short process of each kind, without waiting for a quiet machine")
    p = sub.add_parser("job")
    p.add_argument("kind")
    p.add_argument("job")
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_job)(a)


if __name__ == "__main__":
    main()
