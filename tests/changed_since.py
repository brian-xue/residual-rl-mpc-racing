"""Files that finished studies froze by their SHA-256 and that a later phase changed on purpose. The tests of those studies check that everything else is
still what they ran. To repeat a study with its own code, take the commit it belongs to (docs/reproducing.md)."""

PHASE_5A = {  # the same driving with less computing, docs/phase5a.md. tests/test_phase5a.py checks that it is the same
    "pilot/control.py",  # backends
    "pilot/fastmpc.py",  # no longer replaces pilot.mpc.SlipMPC
    "pilot/residual_env.py",  # only how the finished policy is loaded, not the training environment
    "pilot/checkpoints.py",  # exported policies
    "uv.lock",  # PyTorch and Stable-Baselines3 in a group of their own, all versions as before
}
