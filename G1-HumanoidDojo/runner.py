"""HumanoidDojo Main host. Physics and judging stay outside the policy process."""

import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

import numpy as np

HERE = Path(__file__).resolve().parent
POLICY = HERE / "policy.py"
PACKET = 1 + 219 * 8
CONTROL_TICKS = 9000


def policy_worker():
    """A new process receives one string, then a stream of angles, gravity and RGB."""
    import runpy

    Policy = runpy.run_path(str(POLICY))["Policy"]
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    agent = Policy(json.loads(source.readline()))
    if agent.need_rgb:
        raise RuntimeError("Unexpected initial RGB request")
    sink.write(b"OK")
    sink.flush()
    while sample := source.read(46 * 4):
        obs = np.frombuffer(sample, dtype="<f4")
        image = None
        if agent.need_rgb:
            raw = source.read(480 * 640 * 3)
            image = np.frombuffer(raw, dtype=np.uint8).reshape(480, 640, 3)
        command = agent.packet(obs, image)
        sink.write(bytes([int(agent.need_rgb)]) + np.asarray(command, dtype="<f8").tobytes())
        sink.flush()
    if agent.fault is not None:
        raise RuntimeError(f"Policy fault: {agent.fault}")


class Controller:
    def __init__(self, prompt):
        self.prompt = prompt
        self.need_rgb = False
        self.steps = self.frames = 0
        self.inputs = hashlib.sha256()
        self.outputs = hashlib.sha256()

    def __enter__(self):
        keep = {
            "SYSTEMROOT",
            "WINDIR",
            "PATH",
            "TMP",
            "TEMP",
            "SYSTEMDRIVE",
            "COMSPEC",
            "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS",
            "HOME",
        }
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        args = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve())]
        self.proc = subprocess.Popen(
            args, cwd=HERE, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            self.send((json.dumps(self.prompt, ensure_ascii=False) + "\n").encode())
            if self.proc.stdout.read(2) != b"OK":
                raise RuntimeError("Policy startup failed")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def send(self, message):
        self.proc.stdin.write(message)
        self.proc.stdin.flush()
        self.inputs.update(message)

    def __call__(self, obs, image=None):
        if obs.shape != (46,) or not np.isfinite(obs).all():
            raise ValueError("Invalid proprioception")
        block = obs.astype("<f4", copy=False).tobytes()
        if self.need_rgb != (image is not None):
            raise ValueError("Unexpected or missing RGB")
        if self.need_rgb:
            if self.steps < 100 or self.steps % 10:
                raise ValueError("RGB outside the observation grid")
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError("Invalid RGB")
            block += image.tobytes()
            self.frames += 1
        self.send(block)
        packet = self.proc.stdout.read(PACKET)
        if len(packet) != PACKET or packet[0] not in (0, 1):
            raise RuntimeError("Invalid policy response")
        command = np.frombuffer(packet, dtype="<f8", offset=1)
        if not np.isfinite(command).all() or command[215:].any():
            raise ValueError("Invalid motor command")
        self.outputs.update(packet)
        self.need_rgb = bool(packet[0])
        self.steps += 1
        return command

    def __exit__(self, error, *_):
        p = self.proc
        try:
            p.stdin.close()
            if p.wait(timeout=15) and error is None:
                raise RuntimeError("Policy process failed")
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
            p.stdout.close()


def proprioception(driver):
    q = driver.data.qpos
    k = driver.rootqa + 3
    w, x, y, z = q[k : k + 4]
    gravity = [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1]
    return np.concatenate((q[driver.qa], gravity)).astype("<f4")


@contextmanager
def renderer(runtime, out):
    """Use the benchmark's renderer worker and its private Unix socket."""
    from core import write

    if not sys.platform.startswith("linux"):
        raise RuntimeError("Live rendering requires the Linux benchmark installation")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("Review and accept the Isaac Sim terms before starting its renderer")
    local, config = runtime.local, runtime.config
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="g1-", dir="/tmp") as tmp, (out / "isaac.log").open(
        "wb"
    ) as log:
        address = Path(tmp) / "rgb.sock"
        request = out / "request.json"
        write(
            request,
            dict(
                service_dir=str(runtime.service),
                batch_dir=config["batch_dir"],
                scene_bundle=local["scene_bundle"],
                gpu=local.get("gpu", 0),
                assets_manifest=str(Path(local["workspace"]) / "assets-manifest.json"),
                render_socket=str(address),
                renderer_output=str(out),
            ),
        )
        args = [
            local["isaac_python"],
            "-I",
            "-B",
            str(runtime.tools / "renderer_worker.py"),
            "--request",
            str(request),
        ]
        env = dict(os.environ, MUJOCO_GL="disable", PYTHONUNBUFFERED="1")
        for name in ("PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYOPENGL_PLATFORM"):
            env.pop(name, None)
        child = subprocess.Popen(
            args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            end = time.monotonic() + config["rendering"]["startup_timeout_s"]
            while not address.exists():
                if child.poll() is not None or time.monotonic() >= end:
                    raise RuntimeError(f"Isaac startup failed. See {out / 'isaac.log'}")
                time.sleep(0.2)
            yield address
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


@contextmanager
def camera(address, env, task, root, settings):
    import mujoco as mj
    from core import sha
    from isaac_bridge import MODEL_FIELDS, DATA_FIELDS
    from isaac_transport import receive, send

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(settings["request_timeout_s"])
        channel.connect(str(address))
        registration = dict(
            task_id=task, camera_id=int(env.camera_id), warmup_frames=settings["warmup_frames"]
        )
        with tempfile.TemporaryDirectory(dir=root) as work:
            model = Path(work) / "render.mjb"
            mj.mj_saveModel(env.model, str(model))
            send(
                channel,
                op="register",
                model_path=str(model),
                model_sha=sha(model),
                settings=json.dumps(registration),
            )
            answer = receive(channel)
            if str(answer.get("status")) != "READY":
                raise RuntimeError(str(answer.get("error", "Camera registration failed")))
        sequence = 0

        def render():
            nonlocal sequence
            sequence += 1
            at = float(env.data.time)
            arrays = {"model_" + k: getattr(env.model, k) for k in MODEL_FIELDS}
            arrays.update({"data_" + k: getattr(env.data, k) for k in DATA_FIELDS})
            send(channel, sim_time=at, sequence=sequence, **arrays)
            reply = receive(channel)
            if "error" in reply:
                raise RuntimeError(str(reply["error"]))
            if int(reply["sequence"]) != sequence or float(reply["sim_time"]) != at:
                raise ValueError("Stale camera observation")
            return reply["rgb"]

        yield render


def judge(env, driver, render, root, identity, asset, case, record, scoring_dir):
    import mujoco as mj
    from core import read, write
    from formal_scoring import ReviewedLiveScorer
    from leaderboard import compact, replay
    from outcome_monitor import OutcomeMonitor
    from terminal_monitor import EpisodeTerminal

    if driver.transport is not None:
        raise RuntimeError("Motor bridge has an external policy attached")
    poses, stamps = [], []
    if record:
        import cv2
        from replay import save_scene

        save_scene(env, root)
    reason = "control_step_limit"
    with Controller(asset["prompt"]) as policy:

        def tick():
            if record:
                poses.append(env.data.qpos.copy())
                stamps.append(env.data.time)
            rgb = render() if policy.need_rgb else None
            cmd = policy(proprioception(driver), rgb)
            if record and rgb is not None:
                name = root / f"rgb-{policy.steps - 1:04d}.png"
                if not cv2.imwrite(str(name), rgb[:, :, ::-1]):
                    raise OSError(f"Could not write {name}")
            return cmd

        for _ in range(100):
            cmd = tick()
            for _ in range(10):
                driver.apply_command(cmd)
                env.step()
                driver.check()
        monitor = OutcomeMonitor(env, root, identity, read(case["manifest"]), asset)
        scorer = ReviewedLiveScorer(env, scoring_dir, root, identity)
        try:
            monitor.check()
            for k in range(CONTROL_TICKS):
                if k % 10 == 0:
                    mj.mj_forward(env.model, env.data)
                cmd = tick()
                for _ in range(10):
                    driver.apply_command(cmd)
                    env.step()
                    scorer.capture_step()
                    monitor.capture_step()
                    if not all(
                        np.isfinite(x).all() for x in (env.data.qpos, env.data.qvel, env.data.ctrl)
                    ):
                        raise RuntimeError("Nonfinite simulation state")
        except EpisodeTerminal as stop:
            reason = stop.reason
    if scorer.step != monitor.step or (reason == "control_step_limit" and monitor.step != 90000):
        raise RuntimeError("Inconsistent physics clocks")
    outcome = monitor.close("deadline" if reason == "control_step_limit" else reason)
    report = scorer.finish(reason, outcome)
    if replay(read(root / "observations.jsonl")) != report["runtime_snapshot"]:
        raise RuntimeError("Verdict did not match the recorded evidence")
    if record:
        poses.append(env.data.qpos.copy())
        stamps.append(env.data.time)
        np.savez_compressed(root / "motion.npz", time=stamps, qpos=poses)
    write(root / "grasp-history.json", driver.grasp_assist.diagnostics())
    result = compact(report)
    return dict(
        status=result["status"],
        stage_score=result,
        reason=reason,
        scoring_protocol=result["protocol"],
        observer_revision=report["observer_revision"],
        steps=scorer.step,
        commands=policy.steps,
        frames=policy.frames,
        inputs_sha256=policy.inputs.hexdigest(),
        outputs_sha256=policy.outputs.hexdigest(),
        physics_sha256=scorer.trace.hexdigest(),
        verified_replay=True,
        recorded=record,
    )


class Runtime:
    def __init__(self, tools, local):
        from core import read

        self.tools, self.local = tools, local
        base = Path(local["reference_runtime"]) / "runtime/xr1-741"
        self.service = base / "active/releases/outcome_compact_v2_20261202"
        cfg = self.config = read(base / "deployment/config.json")
        sys.path[:0] = [
            str(self.service),
            cfg["batch_dir"],
            cfg["scoring_dir"],
            cfg["humanoidbench_dir"],
            cfg["controller_dir"],
        ]
        bundle = Path(local["scene_bundle"])
        self.mapping = read(bundle / "task-numbering.json")["public_to_runtime"]
        self.assets = read(Path(local["workspace"]) / "assets-manifest.json")

    def check(self, fresh):
        import mujoco as mj
        import zstandard
        import native_worker, outcome_monitor, formal_scoring
        from g1_humanoidbench_bridge import SonicAdapter
        from isaac_bridge import MODEL_FIELDS, DATA_FIELDS
        from isaac_transport import send, receive
        from core import sha
        from scene_queue import RULES, RULE_HASH

        if mj.__version__ != "3.3.1" or sha(RULES) != RULE_HASH:
            raise ValueError("Use the pinned Main runtime with MuJoCo 3.3.1")
        if fresh:
            from random_start import generate
            from g1_spatial_randomization import SpatialRandomizer

        motor = Path(self.config["sonic_root"]) / "gear_sonic_deploy/g1/g1_29dof_with_hand.xml"
        for path in (
            motor,
            Path(self.local["isaac_python"]),
            self.tools / "renderer_worker.py",
            self.service / "figure_renderer_optimized.py",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
        return dict(
            motor=sha(motor),
            rules=RULE_HASH,
            driver=sha(Path(sys.modules[SonicAdapter.__module__].__file__)),
            renderer=sha(self.service / "figure_renderer_optimized.py"),
            scorer=sha(formal_scoring.__file__),
            mujoco=mj.__version__,
        )

    def episode(self, address, root, task, trial, seed, fingerprint, record):
        import mujoco as mj
        from core import read, write
        from camera_profile import apply_camera
        from fullspeed import case_seed
        from g1_humanoidbench_bridge import SonicAdapter
        from native_worker import load_environment, restore
        from scene_queue import RULE_ID
        from simulation_visibility import apply_live_visibility

        rid = self.mapping[task]
        asset = copy.deepcopy(self.assets["tasks"][rid])
        index, master = trial, self.config["master_seed"]
        if seed is not None:
            from random_start import generate

            index, master = 0, seed
            asset["cases"] = []
            manifest = root / "assets-manifest.json"
            write(manifest, dict(protocol=self.assets["protocol"], tasks={rid: asset}))
            request = dict(
                assets_manifest=str(manifest),
                internal_task=rid,
                run_dir=str(root),
                random_seed=seed,
            )
            write(root / "provenance.json", request)
            generate(request, dict(self.config, assets_manifest=str(manifest), master_seed=seed))
            asset = read(manifest)["tasks"][rid]

        case = asset["cases"][index]
        identity = dict(
            checkpoint="direct",
            task=rid,
            trial=index,
            seed=case_seed(master, rid, index),
            checkpoint_sha256=fingerprint["policy"],
            max_control_steps=CONTROL_TICKS,
            formal_denominator=1,
            smoke_test=False,
        )
        write(
            root / "episode_manifest.json",
            dict(
                **identity,
                control_hz=50,
                physics_dt=0.002,
                ruleset=RULE_ID,
                public_task=task,
                initial_sha256=case["sha256"],
                model_sha256=asset["model_sha256"],
                policy_prompt=asset["prompt"],
                trajectory_fps=12,
                raw_hz=50,
                repetition=trial,
                random_seed=seed,
                formal_baseline=False,
            ),
        )
        with load_environment(asset) as env:
            driver = SonicAdapter(env, Path(self.config["sonic_root"]))
            restore(env, driver, case)
            write(root / "visibility.json", apply_live_visibility(env.model, mj, rid))
            override = self.config.get("camera_overrides", {}).get(rid)
            if override:
                apply_camera(env, override)
            with camera(address, env, rid, root, self.config["rendering"]) as render:
                result = judge(
                    env,
                    driver,
                    render,
                    root,
                    identity,
                    asset,
                    case,
                    record,
                    Path(self.config["scoring_dir"]),
                )

        return dict(
            **result,
            public_task=task,
            runtime_task=rid,
            trial=trial,
            random_seed=seed,
            initial_sha256=case["sha256"],
            model_sha256=asset["model_sha256"],
            fingerprint=fingerprint,
            checkpoint_sha256=identity["checkpoint_sha256"],
        )


if __name__ == "__main__":
    policy_worker()
