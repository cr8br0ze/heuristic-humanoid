"""G1 tracking in simulation, 50 Hz. One Controller instance per world.

    python -m pip install numpy
    python -m pip install ziglang==0.14.1    # Windows
    python controller.py                     # compile and check
    python -m pip install mujoco==3.5.0
    python demo.py                           # closed-loop example

On Linux use a C11 compiler (CC or cc). The controller needs only this file
and g1.c. No simulator, dataset, network connection or weights are read by it.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

DT = 0.02
PREVIEW = (1, 6, 11, 16, 21, 26, 31, 36, 41, 46)
JOINTS = (
    'left_hip_pitch', 'left_hip_roll', 'left_hip_yaw',
    'left_knee', 'left_ankle_pitch', 'left_ankle_roll',
    'right_hip_pitch', 'right_hip_roll', 'right_hip_yaw',
    'right_knee', 'right_ankle_pitch', 'right_ankle_roll',
    'waist_yaw', 'waist_roll', 'waist_pitch',
    'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw',
    'left_elbow', 'left_wrist_roll', 'left_wrist_pitch', 'left_wrist_yaw',
    'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw',
    'right_elbow', 'right_wrist_roll', 'right_wrist_pitch', 'right_wrist_yaw',
)
WIDTH = 763
N = len(JOINTS)


def _checked(name, data, shape):
    x = np.require(data, dtype=np.float64, requirements=("C", "A"))
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {x.shape}")
    return x


@lru_cache(maxsize=1)
def _library():
    """Compile an architecture-specific, dependency-free C library, once."""
    source = Path(__file__).resolve().with_name("g1.c")
    version = sha256(source.read_bytes()).hexdigest()[:20]
    win = sys.platform == "win32"
    cache = Path(os.environ.get("G1_CACHE", Path.home() / ".cache" / "g1-tracker")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    suffix = ".dll" if win else ".dylib" if sys.platform == "darwin" else ".so"
    target = cache / f"{sys.platform}-{platform.machine()}-{version}{suffix}"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / ("tracker" + suffix)
            env = dict(os.environ)
            flags = ["-O3", "-std=c11", "-fno-math-errno", "-march=native"]
            if win:
                env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(cache / "zig"))
                cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-shared"]
            else:
                cmd = [env.get("CC", "cc"), "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
                if platform.machine() == "arm64":
                    flags.remove("-march=native")
            try:
                subprocess.run(cmd + flags + [str(source), "-o", str(output)] + ([] if win else ["-lm"]),
                               env=env, cwd=tmp, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                help_text = "python -m pip install ziglang==0.14.1" if win else "install a C11 compiler, or set CC"
                raise RuntimeError(f"Could not build g1.c. Try {help_text}") from exc
            try:
                os.replace(output, target)
            except OSError:
                if not target.is_file():
                    raise
    lib = ct.CDLL(str(target))
    ptr = ct.c_void_p
    for name, args, result in [
        ("g1_bytes", [], ct.c_int),
        ("g1_reset", [ptr], None),
        ("g1_scale", [ptr, ptr], None),
        ("g1_step", [ptr, ptr, ptr], ct.c_int),
    ]:
        func = getattr(lib, name)
        func.argtypes = args
        func.restype = result
    return lib


def command_window(joints, rates, displacement, rotation):
    """Pack ten already-selected public reference frames.

    joints, rates       (10,29) absolute angles and angular velocities
    displacement        (10,3) pelvis offsets, expressed in first goal frame
    rotation            (10,3,3) relative rotations R_measured.T @ R_goal
    Take rows +1, +6, ... +46, repeating the final frame if needed.
    """
    out = np.empty((10, 67))
    out[:, :29] = _checked("joints", joints, (10, N))
    out[:, 29:58] = _checked("rates", rates, (10, N))
    out[:, 58:61] = _checked("displacement", displacement, (10, 3))
    out[:, 61:] = _checked("rotation", rotation, (10, 3, 3))[:, :, :2].reshape(10, 6)
    return out


class Controller:
    """Call either policy(obs763) or policy.act(...) every 20 ms.

    The call returns 29 absolute position targets in radians. Reset at each
    episode boundary. A controller holds mutable history. Do not share it
    across worlds. Private simulation state never crosses this interface.
    """
    def __init__(self):
        self._lib = _library()
        self._memory = ct.create_string_buffer(self._lib.g1_bytes())
        self.neutral = np.empty(N)
        self.scale = np.empty(N)
        self._lib.g1_scale(self.neutral.ctypes.data, self.scale.ctypes.data)
        self.neutral.flags.writeable = self.scale.flags.writeable = False
        self.reset()

    def reset(self):
        self._lib.g1_reset(self._memory)
        self._previous = np.zeros(N)

    def normalize(self, targets):
        """Convert absolute target angles to normalized actuator commands."""
        return (_checked("targets", targets, (N,)) - self.neutral) / self.scale

    def __call__(self, observation):
        """Apply one packed observation. Its previous action takes precedence."""
        x = _checked("observation", observation, (WIDTH,))
        if np.linalg.norm(x[61:64]) < 1e-8:
            raise ValueError("Projected gravity must be a nonzero direction")
        out = np.empty(N)
        if self._lib.g1_step(self._memory, x.ctypes.data, out.ctypes.data):
            self.reset()
            raise FloatingPointError("Invalid motor target, controller history reset")
        self._previous = (out - self.neutral) / self.scale
        return out

    def observe(self, q, dq, gyro, gravity, goals, *, previous=None):
        """Build the flat vector. Pass absolute angles, base-frame angular
        rates and the unit downward direction in the base frame. If the
        actuator clips a target, pass its normalized applied value as previous.
        """
        x = np.empty(WIDTH)
        x[:29] = _checked("q", q, (N,)) - self.neutral
        x[29:58] = _checked("dq", dq, (N,))
        x[58:61] = _checked("gyro", gyro, (3,))
        x[61:64] = _checked("gravity", gravity, (3,))
        x[64:93] = self._previous if previous is None else _checked("previous", previous, (N,))
        x[93:] = _checked("goals", goals, (10, 67)).ravel()
        return x

    def act(self, q, dq, gyro, gravity, goals, *, previous=None):
        """Step with separate inputs. The previous action defaults to feedback
        of this instance's last output, and to zero right after reset.
        """
        return self(self.observe(q, dq, gyro, gravity, goals, previous=previous))


if __name__ == "__main__":
    policy = Controller()
    goals = command_window(np.tile(policy.neutral, (10, 1)), np.zeros((10, N)),
                           np.zeros((10, 3)), np.tile(np.eye(3), (10, 1, 1)))

    def sample():
        return policy.act(policy.neutral, np.zeros(N), np.zeros(3), [0, 0, -1], goals)

    first = sample()
    for _ in range(12):
        sample()
    policy.reset()
    np.testing.assert_array_equal(first, sample())
    print("OK | 763 observations -> 29 targets | reset verified | run demo.py for physics")
