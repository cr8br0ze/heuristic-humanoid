# G1-HumanoidDojo

A single 761 KiB Python policy for HumanoidDojo Main. It drives 43 motors on a simulated G1 at 50 Hz, including 14 finger joints. Training and inference use no neural networks, gradient training or backpropagation.

No privileged observations. The policy receives an English instruction, 43 measured joint angles, the gravity direction in the pelvis frame and requested RGB frames from the torso camera. It keeps its own history within an episode. It receives no task or trial IDs, world poses, object coordinates, depth, contact forces, external views, rewards or judge feedback.

## Quick start

Run these commands from this directory in a fresh Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python check.py
python evaluate.py --plan
```

The check exercises the policy twice on the same synthetic inputs. The plan lists 40 tasks × 20 repetitions. Both work without scene assets or a GPU.

## Evaluate on HumanoidDojo Main

Use the benchmark's native Linux installation with Isaac Sim 5.1, a supported RTX GPU and the full40 scene delivery. Set `DOJO_BENCHMARK` to the benchmark checkout. For a new installation, see [Setup](#setup).

```sh
export DOJO_BENCHMARK=/path/to/benchmark
python -m pip install zstandard==0.24.0 imageio-ffmpeg==0.6.0
python evaluate.py --prepare --task H03
python evaluate.py --task H03 --trial 0 --record --out runs/demo
```

For the full set of 800 episodes, run

```sh
python evaluate.py --out runs/main
```

Each repetition starts with a fresh placement from the benchmark randomizer. Use `--starts fixed` in a separate output directory to select the published fixed starts instead. In fresh mode, `--trial` selects a repetition number. In fixed mode it selects a saved index from 0 to 19. The 2,000 training demonstrations supply examples for the policy. They are separate from these evaluation episodes.

The runner uses the benchmark's scene loader, 500 Hz MuJoCo physics, Isaac torso camera, motor driver, stop conditions and Main phase scorer. A separate process runs the policy. After a two-second stance the robot has up to 180 simulated seconds. The custom bridge accepts direct motor commands. The stock model adapter expects 78 action values. Results describe a local evaluation of the direct motor interface and carry no leaderboard certification.

### Replay and video

Add `--record` when evaluating to save poses and the exact requested RGB frames. Keep the prepared scene files available for replay.

```sh
python replay.py runs/demo/H03/00 --view
python replay.py runs/demo/H03/00 --video demo.mp4 --ego
```

Drag in the viewer to orbit. Video plays at normal speed at 25 fps. The third-person view reconstructs recorded poses in MuJoCo. The optional side panel holds the last RGB sent to the policy and shows its timestamp. Neither view feeds back into control. Use `--angle 90` to change the viewpoint or `--workspace PATH` to locate a relocated prepared workspace. The viewer needs a desktop. For headless video, use a working EGL context with `MUJOCO_GL=egl`.

### Results and parallel runs

`results.csv` lists individual episodes. `summary.json` includes success rate (SR), mean weighted phase score (PS), valid attempts and missing cases. The runner verifies the final verdict against recorded observations and calls the benchmark's aggregation code. SR and PS use judged attempts. Unresolved cases are counted separately.

Repeat the same command to resume. Keep each worker's output directory and prepared workspace separate. To split across four machines, use `--shard 1/4` through `--shard 4/4`, changing the output name on each machine. Bring the four folders together before merging.

```sh
python evaluate.py --shard 1/4 --out runs/part1
python evaluate.py --merge runs/part1 runs/part2 runs/part3 runs/part4 --out runs/all
python evaluate.py --summarize --task H03 --trial 0 --out runs/demo
```

Merging checks the saved evidence, rejects duplicates and incompatible runs, and reports gaps. Use the same start mode and selection when summarizing. A summary of a subset covers only the requested cases.

## Setup

Use benchmark revision `4ff6e0e9dda2a20cf4fe0cf493621d03de362947`. Follow the installation section in its `portable/evaluation/README.md` for the shared reference runtime, `full40-render-control` delivery and separate Isaac environment. Install the system `zstd` utility. Review and accept the simulator terms before enabling Isaac. This runner requires the operator to set `OMNI_KIT_ACCEPT_EULA=YES` for live rendering.

If the checkout already has a native `runs/evaluation-config.json`, use it directly. Otherwise, replace the paths below and run the benchmark's configuration command from this project directory.

```sh
python "$DOJO_BENCHMARK/evaluate.py" configure --backend conda \
  --reference-runtime /path/to/xr1-runtime \
  --scene-bundle /path/to/full40 \
  --workspace /path/to/prepared-scenes \
  --sim-python "$(command -v python)" \
  --isaac-python /path/to/eval-isaac/bin/python --gpu 0
```

Use an independent workspace outside the scene and runtime directories. Pass `--config PATH` to select another configuration. The current Python process runs physics and spawns the policy with the same interpreter. The renderer uses the configured Isaac interpreter. The benchmark installer may include reference model assets. This policy loads no model checkpoints and uses only the motor functions of the bridge.

## Use the policy

Copy `policy.py` and install the four packages in `requirements.txt`. Create a new instance for each episode.

```python
from policy import Policy

policy = Policy(instruction)
while active():
    observation = read_proprioception()
    image = read_rgb() if policy.need_rgb else None
    motors = policy(observation, image)
    apply_motors(motors)
```

The host supplies the four callbacks and advances physics by 20 ms per call. Read `need_rgb` before each call. Requests fall on a 5 Hz time grid. All other ticks use proprioception and the current episode’s history.

| Signal | Layout |
| --- | --- |
| `instruction` | One English task description at reset |
| `observation` | 46 float32 values. Joint angles in radians in the order given by `JOINTS`, then the gravity direction in the pelvis frame |
| `image` | RGB uint8, 480 × 640 × 3, or `None` |
| `motors` | 43 × 5 float64 values. Each row gives position, velocity, position gain, velocity gain and feedforward torque |

For the motor bridge, `policy.packet(observation, image)` returns the same command flattened with four reserved zeros. Choose one entry point per tick. Each advances the policy once.

## How it works

1. Interpret the instruction. Word and phrase tests select grasp geometry, visual features and handling preferences derived from demonstrations.
2. Look and reach. Color, edges and changes across views locate the object relative to the robot. Arm and finger feedback guide the approach and grip.
3. Move and balance. The controller computes footsteps and wrist targets, solves for joint angles and adjusts motor commands from the latest measurement.

All object locations and contact estimates are computed from the allowed observations. The embedded rigid-body calculation uses the robot's own dimensions and inertia.

Offline calibration uses demonstration statistics, a weighted least-squares estimate of turning motion, and derivative-free tuning. Word and phrase splits encode task-specific preferences. At runtime the policy estimates geometry from images and solves small linear systems for joint corrections. No action sequence is replayed.

## License and credits

Original code is MIT licensed. See [NOTICE](NOTICE) for the demonstration and robot model credits and the applicable terms.
