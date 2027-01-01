"""Files that finished studies froze by their SHA-256 and that a later phase changed on purpose. The tests of those studies check that everything else is
still what they ran. To repeat a study with its own code, take the commit it belongs to (docs/reproducing.md)."""

import hashlib
from pathlib import Path

PHASE_5A = {  # the same driving with less computing, docs/phase5a.md. tests/test_phase5a.py checks that it is the same
    "pilot/control.py",  # backends
    "pilot/fastmpc.py",  # no longer replaces pilot.mpc.SlipMPC
    "pilot/residual_env.py",  # only how the finished policy is loaded, not the training environment
    "pilot/checkpoints.py",  # exported policies
    "uv.lock",  # PyTorch and Stable-Baselines3 in a group of their own, all versions as before
}


# No edits to the original manifests. Pin each additional file the runtime refactor moved
# or changed so a future edit cannot silently pass the historical source checks.
RUNTIME_V1 = {
    "pilot/closedloop.py": "dbbf7b360769b2216d00bc362a38c6c9df932cede2390467546111baecb772b3",
    "pilot/tires.py": "d319e2065fda8f4602b4a306bbdd268851e7d36b1a8e170fb8206343cb3c577f",
    "pilot/inference.py": "e7bcad9e88343ed939dee2cb4d47dbff5b7ca3057c6896dbde581fcca70eda72",
    "pilot/runtime.py": "baaeef910ed3813ad02fdfcee420ac61d5a3833653194c124491741b813b3bee",
    "pilot/track.py": "91307326863c0a6e993337307f34f58f9ff59866025fb8540945852bfb8ca695",
}


def runtime_sources():
    root = Path(__file__).resolve().parents[1]
    return {f for f, expected in RUNTIME_V1.items() if hashlib.sha256((root / f).read_bytes()).hexdigest() == expected}


def measured_hash(name, actual):
    """Compare the profiler with the measured source after undoing only the inference import move.

    Require the exact current digest too. The historical manifests remain untouched
    and even one other change to marks.py must still fail all four studies.
    """
    if name != "results/performance/marks.py":
        return actual
    if actual != "528af7c06f10ac39572102ea261328e16f496154145030a251cfed0d2729d06f":
        raise AssertionError(f"Profiler source changed: {actual}")
    data = (Path(__file__).resolve().parents[1] / name).read_bytes()
    old = (data.replace(b"fastmpc, inference, mpc,", b"fastmpc, mpc, residual_env,")
               .replace(b"(inference.", b"(residual_env.")
               .replace(b"(inference,", b"(residual_env,"))
    return hashlib.sha256(old).hexdigest()
