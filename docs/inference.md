# Driving without PyTorch

The learned residual is a small network: two hidden layers of 128. PyTorch and Stable-Baselines3 are needed to train it, not to evaluate it. The three released policies are therefore also in the repository as NumPy files, in [policies/](../policies/). An installation that only drives can leave both packages out.

Stable-Baselines3 stays the reference, and nothing uses the NumPy files unless you ask for them. The two agree up to rounding: the outcome of a lap was the same in all comparisons but one of 6,496 hard cases ([report of Phase V-A](phase5a.md)).

Measured on an Apple M4: the installation takes 818 instead of 1,460 MB, a program gives its first command after 1.8 instead of 2.6 s and uses a third less memory, and one evaluation of the network takes 5 instead of 50 µs.

## Install and drive

```bash
uv sync --no-group train --no-group rust
```

```bash
uv run --no-group train --no-group rust python -m pilot.demo --track Austin --controller slip-rl --policy-backend numpy --mu-scale 0.6
```

- **With the Rust core**, leave out `--no-group rust`. It needs a Rust toolchain ([Install](reproducing.md#install)).
- **`uv run` needs the same options as `uv sync`**, or it installs what is missing.
- **Back to the full installation:** `uv sync`. It installs what it always did.
- **What still needs PyTorch:** training, the exporter, and everything that loads a policy by its seed without asking for NumPy. That is the [debugging console](console.md), the [baseline check](reproducing.md#check-the-baseline) and the programs of the studies. With SlipMPC alone the console works in the light installation too.

Are the files intact, and do they give the answers of Stable-Baselines3? This compares them with answers that were recorded while driving:

```bash
uv run --no-group train --no-group rust python -m pilot.policy
```

## In your own program

```python
from pilot.checkpoints import find
from pilot.control import make_controller

controller = make_controller("slip-rl", cfg, find(2, backend="numpy"))
controller.prepare(ref)               # optional, while loading a track: about 0.1 s of work that reset() would do otherwise
controller.reset(ref, steer, accel)
command = controller.act(observation)
```

`find` compares the file with the SHA-256 in [manifest.json](../policies/manifest.json). `make_controller` sees from the content of a file who can evaluate it. `cfg`, `ref` and `observation` are those of the [controller interface](architecture.md#the-controller-interface). A config can choose too:

```yaml
backends: {mpc: fast, policy: numpy}
```

Only the network, for a program that has its own simulator and builds the observations itself. [pilot/policy.py](../pilot/policy.py) imports NumPy and nothing else:

```python
from pilot.policy import load

action, _ = load("policies/arm-r-seed2.npz").predict(observation)
```

The network has two outputs, both between -1 and 1. The recommended controller uses the first one, times 0.2 rad. The second one, for the acceleration, is there but not used.

## When a file does not fit

There is no fallback. The program stops with an error if

- the file is missing, damaged, changed or in a newer format,
- the policy chosen by its seed is not the released one,
- the number of inputs or outputs does not fit the config,
- the config scales the residual or builds the observation in another way than the policy was trained with,
- `sb3` is asked for with a NumPy file, or `numpy` with an archive of Stable-Baselines3,
- an archive is given and Stable-Baselines3 is not installed.

**Another file under the same name** is noticed the next time a controller is made. What counts is the content of the file, not its date or size, and the new file goes through all these checks. A controller that already exists keeps the policy it was made with. An unchanged file is read into one model that all controllers share. No control step looks at the file.

## Export a policy of your own

This needs the full installation. The config is the one whose `residual` block the policy was trained with; without `--config` it is [configs/phase1.yaml](../configs/phase1.yaml).

```bash
uv run python -m pilot.export_policy --checkpoint my_policy.zip --out my_policy.npz
```

```bash
uv run python -m pilot.demo --controller slip-rl --checkpoint my_policy.npz
```

The exporter refuses networks that `pilot.policy` would evaluate differently, for example with another activation. It compares 2,000 actions with Stable-Baselines3 and keeps the file only if they differ by at most 0.00001. The same archive gives the same bytes every time. Without `--checkpoint` it writes the three released policies again.

## The file

A NumPy `.npz` file without pickled objects, so reading it runs no code from it. An archive of Stable-Baselines3 can do that.

| Array | Content |
| --- | --- |
| `weights_0`, `bias_0` | first layer, 128 x 38 and 128, single precision |
| `weights_1`, `bias_1` | second layer, 128 x 128 and 128 |
| `weights_2`, `bias_2` | outputs, 2 x 128 and 2 |
| `meta` | a description in JSON, as bytes |

| In `meta` | |
| --- | --- |
| `format`, `version` | `pilot-policy`, 1. Another version is not read |
| `network` | sizes, activation, precision, limits of the outputs |
| `observation`, `action` | names of the 38 inputs in their order, and of the outputs |
| `interface` | the settings that give the numbers their meaning: ranges of the residual, what is observed, how far ahead. Compared with the config |
| `source` | file name, SHA-256 and training steps of the archive it was made from |
| `sha256` | of the description and of all numbers |
