# Heuristic Humanoid

Feedback controllers for humanoid robots in simulation.

## [G1-Boneseed-tracker](G1-Boneseed-tracker/)

A 50 Hz controller that follows whole-body reference motions on a 29-joint Unitree G1. It uses fixed control rules and parameters tuned offline with derivative-free search.

In simulation, the controller completed **124,013 of 129,514 standard motions (95.7526%)** with a mean normalized reward of **0.861626**. The standard set was available during development.

### Try the demo

Use a fresh Python 3.12 environment. The demo generates its own reference motion.

```sh
cd G1-Boneseed-tracker
python -m pip install -r requirements.txt
python demo.py --view
```

See the [project guide](G1-Boneseed-tracker/README.md) for the policy interface, viewer controls and [standard benchmark](G1-Boneseed-tracker/README.md#evaluate-the-129514-standard-motions).

## [G1-HumanoidDojo](G1-HumanoidDojo/)

A single-file heuristic policy for a simulated G1 with two dexterous hands. It uses task text, joint angles, gravity and RGB observations to drive 43 motors at 50 Hz. It receives no privileged simulator state. The controller, visual rules and robot parameters fit in 761 KiB of Python.

### Try the controller

Use a fresh Python 3.11 environment.

```sh
cd G1-HumanoidDojo
python -m pip install -r requirements.txt
python check.py
```

See the [project guide](G1-HumanoidDojo/README.md) for the policy interface, [Main evaluation](G1-HumanoidDojo/README.md#evaluate-on-humanoiddojo-main) and [video replay](G1-HumanoidDojo/README.md#replay-and-video).

## License and credits

The original code in this repository is available under the [MIT License](LICENSE). The [Unitree G1 meshes](G1-Boneseed-tracker/assets/G1-LICENSE.txt) and the [MimicNow motion selection](G1-Boneseed-tracker/benchmark/LICENSE-MimicNow.txt) retain their own licenses. See the [benchmark notice](G1-Boneseed-tracker/benchmark/NOTICE).

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.

## Citation

If you'd like to credit this repo, please consider citing the following.

```bibtex
@misc{meng2026heuristic,
  author = {Meng, Zichong},
  title  = {Heuristic Humanoid},
  year   = {2026},
  url    = {https://github.com/cr8br0ze/heuristic-humanoid}
}
```
