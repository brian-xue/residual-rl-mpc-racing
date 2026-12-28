"""Other ways to evaluate the network of a released policy. FOR THE BENCHMARK ONLY: no controller of ``pilot`` uses them (docs/performance_baseline.md).

All of them take the place of the Stable-Baselines3 model in ``pilot.residual_env``: ``predict(observation, deterministic=True)`` returns (action, None).
The network of Arm R is 38 inputs, two layers of 128 with tanh, 2 outputs. Its mean is the action, clipped to [-1, 1].
"""

from types import SimpleNamespace

import numpy as np

LAYERS = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")


class NumpyActor:
    """The forward pass in NumPy, in the precision of the network (float32). Needs neither torch nor SB3."""

    def __init__(self, weights):
        self.observation_space, self.action_space = (SimpleNamespace(shape=(n,)) for n in (weights[0][0].shape[1], weights[-1][0].shape[0]))  # what pilot.checkpoints compares
        self.w = [(np.ascontiguousarray(w, np.float32), np.asarray(b, np.float32)) for w, b in weights]

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls([(f[f"w{i}"], f[f"b{i}"]) for i in range(len(LAYERS))])

    def forward(self, x):
        (w0, b0), (w1, b1), (w2, b2) = self.w
        return w2 @ np.tanh(w1 @ np.tanh(w0 @ x + b0) + b1) + b2

    def predict(self, x, deterministic=True):
        return np.minimum(np.maximum(self.forward(x), -1.0), 1.0), None


class TorchActor:
    """The layers of the SB3 policy called directly in ``torch.inference_mode``, without the distribution and the checks around them."""

    def __init__(self, model):
        import torch

        p = model.policy
        p.set_training_mode(False)
        self.observation_space, self.action_space = model.observation_space, model.action_space
        self.torch, self.net = torch, torch.nn.Sequential(*p.mlp_extractor.policy_net, p.action_net)

    def forward(self, x):
        with self.torch.inference_mode():
            return self.net(self.torch.from_numpy(x)).numpy()

    def predict(self, x, deterministic=True):
        return np.minimum(np.maximum(self.forward(x), -1.0), 1.0), None


class TorchPolicy:
    """What the historical report called "_predict": the SB3 policy without ``predict`` around it."""

    def __init__(self, model):
        import torch

        self.observation_space, self.action_space = model.observation_space, model.action_space
        self.torch, self.policy = torch, model.policy
        model.policy.set_training_mode(False)

    def predict(self, x, deterministic=True):
        with self.torch.no_grad():
            a = self.policy._predict(self.torch.from_numpy(x[None]), deterministic=True)
        return np.minimum(np.maximum(a.numpy()[0], -1.0), 1.0), None


def weights(model):
    """[(weight, bias)] of the three layers of an SB3 model."""
    d = model.policy.state_dict()
    return [(d[f"{k}.weight"].numpy().copy(), d[f"{k}.bias"].numpy().copy()) for k in LAYERS]


def export(model, path):
    """The weights as a file for ``NumpyActor.load``."""
    np.savez(path, **{f"{n}{i}": x for i, pair in enumerate(weights(model)) for n, x in zip("wb", pair)})
