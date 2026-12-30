"""Run the G1 controller on the 129,514 standard motions with GPU physics.

    python evaluate.py --data g1.tar.gz
    python evaluate.py --data g1.tar.gz --limit 64
    python evaluate.py --data g1.tar.gz --replay 96789 --view

Use a separate Python environment with benchmark/requirements.txt.
Results measure coverage of the known library, one start per motion.
"""
import argparse
import csv
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import threading

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmark"
CACHE = (
    Path(os.environ.get("G1_CACHE", Path.home() / ".cache" / "g1-tracker")).expanduser().resolve()
)
CHUNK = 16384
ORDER = 4417035
FIELDS = (
    "id",
    "planned",
    "failure",
    "reward",
    "steps",
    "max_height",
    "max_tilt",
    "raw_reward",
    "tracking",
    "action_change",
    "limit_excess",
    "solver_flags",
)


def options():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="g1.tar.gz, its folder or the prepared g1-50hz directory",
    )
    p.add_argument("--cache", type=Path, help="new or previously prepared 50 Hz cache directory")
    p.add_argument(
        "--out", type=Path, help="results directory, completed chunks resume automatically"
    )
    p.add_argument(
        "--limit", type=int, default=0, help="smoke test on N standard motions"
    )
    p.add_argument(
        "--workers", type=int, default=5, help="CPU threads for the policy and data conversion"
    )
    p.add_argument("--worlds", type=int, default=1024, help="simultaneous GPU worlds")
    p.add_argument(
        "--prepare-only", action="store_true", help="prepare and verify data, skip simulation"
    )
    p.add_argument(
        "--replay",
        type=int,
        help="run one original standard motion ID with the same controller and scorer",
    )
    p.add_argument("--view", action="store_true", help="open the replay viewer")
    p.add_argument("--video", type=Path, help="write a replay to a new .mp4 file")
    a = p.parse_args()
    if min(a.workers, a.worlds) < 1 or a.limit < 0:
        p.error("Invalid count")
    if (a.video or a.view) and a.replay is None:
        p.error("--view and --video require --replay ID")
    if a.limit > 129514:
        p.error("--limit cannot exceed 129514")
    if a.replay is not None:
        if a.limit or a.prepare_only:
            p.error("--replay runs on its own")
        with (BENCH / "standard.txt").open(encoding="utf8") as file:
            ranges = (map(int, line.split()) for line in file if line.strip() and not line.startswith("#"))
            if not any(lo <= a.replay <= hi for lo, hi in ranges):
                p.error("--replay requires an original ID listed in benchmark/standard.txt")
    if a.limit == 129514:
        a.limit = 0
    return a


def compile_score():
    """Build the simulation adapter alone. The controller is loaded separately."""
    source = BENCH / "score.c"
    inc = Path(mj.__file__).resolve().parent
    win = sys.platform == "win32"
    key = hashlib.sha256(source.read_bytes() + mj.__version__.encode()).hexdigest()[:20]
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / f"score-{platform.machine()}-{key}{'.dll' if win else '.so'}"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=CACHE) as stage:
            temp = Path(stage)
            obj = temp / target.name
            env = dict(os.environ)
            flags = [
                "-shared",
                "-O3",
                "-std=c11",
                "-fno-math-errno",
                "-march=native",
                "-I" + str(inc / "include"),
                str(source),
                "-o",
                str(obj),
            ]
            if win:
                zig = [sys.executable, "-m", "ziglang"]
                env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(CACHE / "zig"))
                names = [
                    "mj_kinematics",
                    "mj_comPos",
                    "mj_comVel",
                    "mj_subtreeVel",
                    "mju_normalize4",
                    "mju_quat2Mat",
                ]
                (temp / "mj.def").write_text(
                    "LIBRARY mujoco.dll\nEXPORTS\n" + "\n".join(names) + "\n", encoding="ascii"
                )
                subprocess.run(
                    zig + ["lib", "/machine:x64", "/def:mj.def", "/out:mj.lib"],
                    cwd=temp,
                    env=env,
                    check=True,
                )
                args = zig + ["cc", "-target", "x86_64-windows-gnu", *flags, "mj.lib"]
            else:
                lib = next(inc.glob("libmujoco.so*"))
                args = [
                    env.get("CC", "cc"),
                    "-fPIC",
                    *flags,
                    str(lib),
                    "-Wl,-rpath," + str(inc),
                    "-lm",
                ]
            subprocess.run(args, env=env, cwd=temp, check=True)
            try:
                os.replace(obj, target)
            except OSError:
                if not target.is_file():
                    raise
    return ct.CDLL(str(target))


def start_gpu():
    global wp, mw
    import warp as wp

    path = Path(os.environ.get("G1_WARP_CACHE", CACHE / "warp")).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    wp.config.kernel_cache_dir = str(path)
    if sys.platform == "win32":
        buf = ct.create_unicode_buffer(2048)
        if 0 < ct.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf)) < len(buf):
            wp.config.kernel_cache_dir = buf.value
    wp.config.enable_backward = False
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("The full evaluation requires an NVIDIA CUDA device")
    wp.set_device("cuda:0")
    import mujoco_warp as mw

    if (mj.__version__, mw.__version__, wp.__version__) != ("4.2.0", "4.2.0", "1.20.1"):
        raise RuntimeError("Use the pinned GPU environment in benchmark/requirements.txt")


class Batch:
    """Run physics on the GPU. Each recycled world gets fresh CPU policy memory."""

    def __init__(self, width, workers):
        self.width = width
        self.m = m = demo.model()
        m.opt.jacobian = mj.mjtJacobian.mjJAC_DENSE
        self.actor = Controller()
        self.lib = compile_score()
        ptr = ct.c_void_p
        self.lib.bind_actor.argtypes = [ptr, ct.c_int]
        self.lib.bind_actor.restype = ct.c_int
        lib = self.actor._lib
        if not self.lib.bind_actor(ct.cast(lib.g1_step, ptr), lib.g1_bytes()):
            raise ValueError("Incompatible policy memory size")
        self.size = self.lib.bundle_size()
        self.step = self.lib.forward_batch
        self.step.argtypes = [ptr] * 5 + [ct.c_int] * 2 + [ptr] * 6
        self.step.restype = ct.c_int
        self.model = mw.put_model(m)
        self.warnings = int(mw.OverflowType.LS_ITERATIONS | mw.OverflowType.ITERATIONS)
        self.model.opt.warn_overflow = int(self.model.opt.warn_overflow) & ~self.warnings
        self.model.opt.deterministic = 3
        self.data = mw.make_data(
            m, nworld=width, nconmax=48, njmax=256
        )
        self.host = [
            wp.empty((width, n), dtype=wp.float32, device="cpu", pinned=True) for n in (36, 35, 29)
        ]
        self.q, self.v, self.u = [h.numpy() for h in self.host]
        self.mask = wp.zeros(width, dtype=wp.bool)
        self.select = wp.zeros(width, dtype=wp.bool, device="cpu", pinned=True)
        self.bits = self.select.numpy()
        self.graph = self.reload = None
        self.local = threading.local()
        self.workers = workers
        self.pool = ThreadPoolExecutor(workers)

    def close(self):
        self.pool.shutdown()

    def reset(self, first):
        m, d = self.model, self.data
        if first:
            if self.graph is None:
                d.qpos.assign(self.q.copy())
                d.qvel.assign(self.v.copy())
                d.ctrl.assign(self.q[:, 7:].copy())
                mw.step(m, d)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    for _ in range(4):
                        mw.step(m, d)
                self.graph = cap.graph
            mw.reset_data(m, d)
            wp.copy(d.ctrl, self.host[2])
        else:
            wp.copy(self.mask, self.select)
            if self.reload is None:
                mw.reset_data(m, d, self.mask)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    mw.reset_data(m, d, self.mask)
                self.reload = cap.graph
            else:
                wp.capture_launch(self.reload)
        wp.copy(d.qpos, self.host[0])
        wp.copy(d.qvel, self.host[1])
        if first:
            mw.forward(m, d)
        wp.synchronize()

    def simulate(self, cat, clips, replay=False):
        queue = sorted(clips, key=lambda c: -c.frames)
        W = self.width
        block = max(16, (W + 3 * self.workers - 1) // (3 * self.workers))
        count = np.zeros(W, dtype=np.int32)
        pointers = np.zeros((W, 2), dtype=np.int64)
        states = np.zeros((W, self.size), dtype=np.uint8)
        result = np.full((W, 28), np.nan)
        flags = np.zeros(W, dtype=np.int32)
        active = [None] * W
        lo, hi = self.m.jnt_range[1:].T
        center, span = 0.5 * (lo + hi), 0.45 * (hi - lo)
        addresses = [a.ctypes.data for a in (pointers, count, self.q, self.v, self.u, result)]

        def act(start):
            if not hasattr(self.local, "buffers"):
                self.local.buffers = mj.MjData(self.m), mj.MjData(self.m)
            d, r = self.local.buffers
            error = self.step(
                self.m._address,
                d._address,
                r._address,
                self.actor.neutral.ctypes.data,
                states.ctypes.data,
                start,
                min(start + block, W),
                *addresses,
            )
            if error:
                raise ArithmeticError(f"Policy adapter failed with code {error}")

        rows, trace = [], []
        tick = next_clip = 0
        report = 2048
        while len(rows) < len(queue):
            if tick % 4 == 0 and next_clip < len(queue):
                slots = np.flatnonzero(count == 0)[: len(queue) - next_clip]
                if len(slots):
                    self.bits.fill(False)
                    self.bits[slots] = True
                    states[slots] = 0
                    result[slots] = np.nan
                    flags[slots] = 0
                    for i in slots:
                        clip = queue[next_clip]
                        next_clip += 1
                        q, v = motions.reference(cat.poses(clip))
                        active[i] = (clip, q, v)
                        pointers[i] = q.ctypes.data, v.ctypes.data
                        count[i] = len(q)
                        self.q[i] = q[0]
                        self.q[i, 7:] = np.clip(q[0, 7:], center - span, center + span)
                        self.v[i] = v[0]
                        self.u[i] = self.q[i, 7:]
                    if tick == 0 and len(slots) < W:
                        for arr in (self.q, self.v, self.u):
                            arr[len(slots) :] = arr[0]
                    self.reset(tick == 0)
            if replay:
                trace.append(self.q[0].astype(float))
            list(self.pool.map(act, range(0, W, block)))
            for i in np.flatnonzero((count > 0) & np.isfinite(result[:, 0])):
                c = active[i][0]
                a = result[i]
                if not np.isfinite(a).all():
                    raise ArithmeticError("Non-finite result")
                rows.append(
                    (
                        c.i,
                        c.frames - 1,
                        int(a[0]),
                        a[1],
                        int(a[5]),
                        a[6],
                        a[7],
                        a[8],
                        a[23],
                        a[16],
                        a[17],
                        int(flags[i]),
                    )
                )
                count[i] = 0
                active[i] = None
            if len(rows) >= report:
                print(f"  {len(rows):,} / {len(queue):,} motions in chunk", flush=True)
                report += 2048
            if len(rows) == len(queue):
                break
            wp.copy(self.data.ctrl, self.host[2])
            wp.capture_launch(self.graph)
            wp.copy(self.host[0], self.data.qpos)
            wp.copy(self.host[1], self.data.qvel)
            wp.synchronize()
            bits = self.data.overflow.numpy()
            if (bits & ~self.warnings).any():
                raise RuntimeError("GPU simulation exceeded contact buffer capacity")
            flags |= bits
            tick += 1
        return rows, trace


def validate(rows, clips):
    expected = {c.i: c.frames - 1 for c in clips}
    for row in rows:
        i, n, reason, reward, steps, height, tilt, raw, track, action, limits, flags = row
        if len(row) != len(FIELDS) or not np.isfinite(row).all():
            raise ValueError("Invalid result row")
        if expected.pop(i, None) != n or not 1 <= steps <= n or (not reason and steps != n):
            raise ValueError("Missing, repeated or truncated motion")
        if reason != int(height > 0.25) + 2 * int(tilt > 0.8):
            raise ValueError("Incorrect termination")
        if (
            abs(raw - 0.02 * (track - 0.1 * action - 2 * limits)) > 1e-8
            or abs(reward - raw / (0.1 * n)) > 1e-9
        ):
            raise ValueError("Incorrect reward")
        if reward > steps / n + 1e-8:
            raise ValueError("Invalid reward bound")
    if expected:
        raise ValueError("Incomplete chunk")


def summarize(rows):
    passed = sum(r[2] == 0 for r in rows)
    rewards = [r[3] for r in rows]
    return dict(
        motions=len(rows),
        passed=passed,
        failed=len(rows) - passed,
        success_rate=passed / len(rows),
        mean_reward=float(np.mean(rewards)),
        median_reward=float(np.median(rewards)),
        played_steps=sum(r[4] for r in rows),
        planned_steps=sum(r[1] for r in rows),
        solver_warnings=sum(r[-1] != 0 for r in rows),
    )


def display(group, s):
    print(
        f"{group:>10}  {s['passed']:,} / {s['motions']:,}  |  "
        f"success {s['success_rate']:.5%}  |  mean reward {s['mean_reward']:.9f}  |  "
        f"solver warnings {s['solver_warnings']:,}",
        flush=True,
    )


def save(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf8"
    )
    temp.replace(file)


def load_csv(path):
    rows = []
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Unexpected result columns")
        for record in reader:
            rows.append(
                tuple(int(x) if j in (0, 1, 2, 4, 11) else float(x) for j, x in enumerate(record))
            )
    return rows


def evaluate(cat, args):
    tag = "sample-" + str(args.limit) if args.limit else "full"
    out = (args.out or Path(f"results-standard-{tag}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = [
        "controller.py",
        "g1.c",
        "demo.py",
        "evaluate.py",
        "benchmark/motions.py",
        "benchmark/score.c",
        "benchmark/standard.txt",
    ]
    protocol = dict(
        files={k: motions.sha(ROOT / k) for k in files},
        pose_hash=motions.POSES,
        catalog_hash=motions.INDEX,
        python=platform.python_version(),
        numpy=np.__version__,
        mujoco=mj.__version__,
        physics=mw.__version__,
        warp=wp.__version__,
        gpu=wp.get_device().name,
        worlds=args.worlds,
        order=ORDER,
        chunk=CHUNK,
        scope="standard",
        limit=args.limit,
        initialization="nominal",
        deterministic=3,
    )
    stamp = out / "protocol.json"
    if stamp.exists():
        if json.loads(stamp.read_text(encoding="utf8")) != protocol:
            raise ValueError("Incompatible results. Choose a new --out directory.")
    else:
        if any(out.iterdir()):
            raise ValueError("Select an empty --out directory")
        save(stamp, protocol)
    if len(cat.rows) != 129514 or len({c.i for c in cat.rows}) != 129514:
        raise ValueError("Expected exactly 129,514 unique standard motions")
    if args.limit:
        print(f"Sample only: {args.limit:,} standard motions", flush=True)
    clips = random.Random(ORDER).sample(cat.rows, args.limit or len(cat.rows))
    rows = []
    engine = None
    try:
        for start in range(0, len(clips), CHUNK):
            chunk = clips[start : start + CHUNK]
            file = out / f"standard-{start//CHUNK:04d}.csv"
            stamp = file.with_suffix(".json")
            if stamp.exists():
                if motions.sha(file) != json.loads(stamp.read_text())["sha256"]:
                    raise ValueError(f"Corrupt saved chunk {file.name}")
                done = load_csv(file)
                validate(done, chunk)
                print("Reused verified chunk", file.name, flush=True)
            else:
                if engine is None:
                    engine = Batch(min(len(clips), args.worlds), args.workers)
                done, _ = engine.simulate(cat, chunk)
                validate(done, chunk)
                temp = file.with_suffix(".part")
                with temp.open("w", encoding="utf8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(FIELDS)
                    writer.writerows(done)
                temp.replace(file)
                save(stamp, dict(sha256=motions.sha(file), **summarize(done)))
            rows.extend(done)
            print(f"standard  {len(rows):,} / {len(clips):,} verified", flush=True)
    finally:
        if engine:
            engine.close()
        del engine
    result = summarize(rows)
    display("standard", result)
    save(out / "summary.json", dict(sample=bool(args.limit), groups={"standard": result}))
    print("Saved", out / "summary.json", flush=True)


def replay(cat, args):
    clip = next(c for c in cat.rows if c.i == args.replay)
    engine = Batch(min(args.worlds, 64), args.workers)
    try:
        rows, trace = engine.simulate(cat, [clip], replay=True)
    finally:
        engine.close()
    validate(rows, [clip])
    display("#" + str(clip.i), summarize(rows))
    if args.view or args.video:
        from viewer import show

        ref = motions.reference(cat.poses(clip))[0]
        actual = np.array(trace)
        actual[:, 3:7] /= np.linalg.norm(actual[:, 3:7], axis=1, keepdims=True)
        if len(actual) != 1 + rows[0][4]:
            raise ValueError("Replay timing mismatch")
        show(
            ref[: len(actual)],
            actual,
            f"Motion #{clip.i}",
            clip.frames - 1,
            rows[0][2],
            rows[0][3],
            video=args.video,
            view=args.view,
        )


def main():
    global np, mj, demo, Controller, motions
    args = options()
    sys.path.insert(0, str(BENCH))
    try:
        import numpy as np
        import motions
        import mujoco as mj
        import demo
        from controller import Controller
    except ImportError as exc:
        raise SystemExit(f"{exc}. Install benchmark/requirements.txt in a fresh environment.")
    if not args.prepare_only:
        if mj.__version__ != "4.2.0":
            raise SystemExit(
                "Use a fresh environment with benchmark/requirements.txt for GPU simulation"
            )
        start_gpu()
    cat = motions.Catalog(args.data, args.cache, args.workers)
    if args.prepare_only:
        return
    if args.replay is not None:
        replay(cat, args)
    else:
        evaluate(cat, args)


if __name__ == "__main__":
    main()
