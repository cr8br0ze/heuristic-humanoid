# G1 motion tracking

A 50 Hz feedback controller for a simulated 29-joint G1. The policy is a C program with fixed parameters and per-episode memory. It uses a short reference preview, joint sensors, angular velocity, projected gravity and the previous command. No neural network, checkpoint or backpropagation is involved. The parameters were tuned offline using simulation and derivative-free searches.

One balance rule combines 26 measured or estimated features into a warning score. The coefficients were selected offline with CMA-ES using earlier simulations. The score adjusts recovery gains during tracking. It is not a probability of falling.

## Motion data credit

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.

We used the motions for offline controller tuning and evaluation. The archive is distributed separately by its provider. The six-second example below uses locally generated poses. The standard evaluation list has its own [source and modification notes](benchmark/standard.txt), [notice](benchmark/NOTICE) and [license](benchmark/LICENSE-MimicNow.txt). These apply to the borrowed selection list only.

## Watch a six-second comparison

Use a fresh 64-bit Python 3.12 environment. Run these commands from the extracted folder.

```sh
python -m pip install -r requirements.txt
python demo.py --view
```

Blue on the left is the reference. Silver on the right is the closed-loop simulation. Both views share the same camera and clock so world-space drift stays visible. The viewer replays the measured trajectory after simulation. The default motion is generated locally. The status in the top right describes the entire motion.

| Control | Function |
| --- | --- |
| Space, left and right arrows | Pause, step backward or forward |
| Drag in the scene, scroll | Orbit both cameras, zoom |
| Click or drag the timeline | Seek and pause |
| S, R, Home, Esc | Change speed, restart, reset camera, quit |

`python demo.py` runs without a window. Use `python demo.py --video demo.mp4` to write a new video. Both visual modes need an OpenGL desktop. Keep the mesh archive in `assets/` zipped. Its license is in `assets/G1-LICENSE.txt`.

For a local motion, run `python demo.py --motion own.npz --view`. Supply a finite `qpos[T,36]` array sampled at 50 Hz with pelvis xyz in meters, quaternion wxyz, and 29 joint angles in radians in the order of `controller.JOINTS`. An optional scalar `fps` must equal 50.

## Use the policy alone

Copy only `g1.c` and `controller.py`. Install NumPy. Windows x64 also needs `ziglang==0.14.1`. Linux needs a C11 compiler. The first call compiles a local library in the user cache. Set `G1_CACHE` to move it. Run `python controller.py` for a reset check.

```python
from controller import Controller

policy = Controller()                   # one per world
policy.reset()                          # reset at the start of each motion
target = policy(obs763)                 # 29 absolute joint targets in radians
previous = policy.normalize(target)     # use the command actually sent
```

The first 93 entries are 29 joint angles relative to the neutral pose, 29 joint velocities, three pelvis-frame angular rates, a three-component down vector and 29 normalized previous actions. Initialize the previous actions to zero. Each of the next ten goals contains 29 absolute joint angles, 29 velocities, three displacement values relative to the first goal in its frame, and the first two columns of a pelvis-relative rotation matrix in row-major order. See `command_window` in `controller.py` and `simulate` in `demo.py`.

Preview offsets in 50 Hz frames are 1, 6, 11, 16, 21, 26, 31, 36, 41 and 46. Repeat the last reference frame at the end. The controller has no access to absolute pelvis position, simulated base linear velocity, true contacts, clip IDs, scores or future simulation states.

## Evaluate the 129,514 standard motions

Use a **separate** Python 3.12 environment for GPU simulation. The two environments install different MuJoCo versions under the same Python module name. Use the licensed G1 motion archive described in `benchmark/motions.py`. The archive and its recordings are not included.

```sh
python -m pip install -r benchmark/requirements.txt
python evaluate.py --data "path/to/g1.tar.gz"
```

The command evaluates the 129,514 standard motions and reports success rate and mean normalized reward. The first run checks the archive and builds a 50 Hz cache alongside it. Allow at least 8 GB of free space in addition to the 23.5 GB archive. Use `--cache "path/to/new-cache"` to place it elsewhere. Later runs can point `--data` at the prepared cache directly. A CUDA-capable NVIDIA GPU is required for the full run. The reference machine used Windows x64, an RTX 5090, 1,024 worlds, five CPU workers and four 5 ms physics steps per command.

| Additional options | Purpose |
| --- | --- |
| `--limit 64` | Try a reproducible sample of 64 standard motions |
| `--worlds 256` | Reduce GPU memory use |
| `--out results-new` | Select an empty output folder for a fresh run |
| `--prepare-only` | Verify or create the cache without running physics |
| `--replay 96789 --view` | Recompute and display a single motion with its reward |
| `--replay 121043 --video jump.mp4` | Export a single motion up to the terminal frame |

The program writes `summary.json`, a run protocol and per-motion CSV files in the output directory. Rerun the same command to resume at a verified chunk boundary. A sample is marked separately. Membership is defined by sorted archive paths and the inclusive ranges in `benchmark/standard.txt`. Replay uses the original IDs in those ranges. Every clip starts with a fresh policy state at the nominal first-frame reset, including the same 90% soft-range clamp on initial joint positions.

## How to interpret the numbers

| Motion set | Completed | Success | Mean reward |
| --- | ---: | ---: | ---: |
| Standard | 124,013 / 129,514 | 95.7526% | 0.861626 |

Measured with the included controller in the full GPU evaluation harness. The standalone command was checked on 144 standard motions. All 144 matched the full evaluation by ID, termination flag, scored duration and reward.

This measures coverage of the standard set, including mirrored motions. The standard set was available during development. The scores do not establish generalization to unseen motions or performance on hardware. Small numeric changes in the compiler or physics backend can change contact timing and individual outcomes. The CPU example is a separate environment.

A motion fails when absolute pelvis height error exceeds 0.25 m or the absolute difference of the two pelvis up-axis vertical components exceeds 0.8. The terminal step earns its measured reward. Future steps receive zero. The tracking terms compare the pose, rotation, linear velocity and angular velocity of 14 links plus global pelvis position and orientation. The score subtracts action-change and soft joint-limit penalties. For each motion the accumulated reward is divided by 0.1 times the planned transitions. The final mean weights each motion equally. A completed motion can still have substantial tracking error.

See `score_step` in `benchmark/score.c` for the numeric formula. Solver iteration warnings remain in the results. A capacity error stops the run. No data is downloaded by the controller or the evaluator.

