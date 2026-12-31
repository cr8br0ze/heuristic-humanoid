"""View or export an already scored motion. This never calls the policy or steps physics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np


def save_scene(env, root):
    """Keep the episode's geometry changes and share the large compiled model."""
    fields = ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_rgba", "geom_group")
    values = {k: getattr(env.model, k) for k in fields}
    np.savez_compressed(
        root / "scene.npz",
        **values,
        model=str(env.model_path),
        mocap_pos=env.data.mocap_pos,
        mocap_quat=env.data.mocap_quat,
    )


class Replay:
    def __init__(self, folder, workspace=None):
        self.folder = folder
        self.row = json.loads((folder / "receipt.json").read_bytes())
        if not self.row.get("recorded"):
            raise ValueError("Use --record during evaluation to save replay data")
        with np.load(folder / "scene.npz", allow_pickle=False) as archive:
            path = Path(str(archive["model"]))
            if workspace:
                path = workspace / "scenes" / self.row["runtime_task"] / "model.mjb"
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != self.row["model_sha256"]:
                    raise ValueError("Wrong scene model")
            m = self.model = mj.MjModel.from_binary_path(str(path))
            d = self.data = mj.MjData(m)
            for k in ("body_pos", "body_quat", "geom_pos", "geom_quat", "geom_rgba", "geom_group"):
                getattr(m, k)[:] = archive[k]
            mj.mj_setConst(m, d)
            d.mocap_pos[:] = archive["mocap_pos"]
            d.mocap_quat[:] = archive["mocap_quat"]
        with np.load(folder / "motion.npz", allow_pickle=False) as archive:
            self.q, self.t = archive["qpos"], archive["time"]
        if self.q.shape != (len(self.t), m.nq) or not np.isfinite(self.q).all():
            raise ValueError("Invalid motion")
        self.t = self.t - self.t[0]
        self.body = m.body("g1_pelvis").id
        self.pose(0)
        x = d.xmat[self.body].reshape(3, 3)[:, 0]
        self.heading = np.degrees(np.arctan2(x[1], x[0]))
        m.vis.global_.offwidth = max(960, m.vis.global_.offwidth)
        m.vis.global_.offheight = max(540, m.vis.global_.offheight)
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.29
        m.vis.headlight.diffuse[:] = 0.38

    def pose(self, seconds):
        i = min(
            len(self.t) - 1, max(0, int(np.searchsorted(self.t, seconds + 1e-8, side="right")) - 1)
        )
        self.data.qpos[:] = self.q[i]
        self.data.time = self.t[i]
        mj.mj_fwdPosition(self.model, self.data)
        return i

    def camera(self, cam, opts, angle):
        cam.lookat[:] = self.data.xpos[self.body]
        cam.lookat[2] = 0.78
        cam.distance, cam.elevation = 2.32, -19
        cam.azimuth = self.heading + angle + 180
        opts.geomgroup[2:] = 0
        opts.sitegroup[:] = 0

    def view(self, args):
        from mujoco import viewer

        self.pose(args.start)
        with viewer.launch_passive(self.model, self.data) as window:
            self.camera(window.cam, window.opt, args.angle)
            start = time.monotonic()
            while window.is_running():
                stamp = args.start + time.monotonic() - start
                with window.lock():
                    self.pose(min(stamp, self.t[-1]))
                window.sync()
                if stamp >= self.t[-1]:
                    break
                time.sleep(0.01)

    def video(self, args):
        import cv2
        import imageio_ffmpeg

        if args.video.exists():
            raise FileExistsError(args.video)
        stop = self.t[-1]
        if args.seconds is not None:
            stop = min(stop, args.start + args.seconds)
        cam, opts = mj.MjvCamera(), mj.MjvOption()
        self.camera(cam, opts, args.angle)
        shots = sorted((int(p.stem[4:]), p) for p in self.folder.glob("rgb-*.png"))
        ego = np.zeros((540, 384, 3), dtype=np.uint8)
        args.video.parent.mkdir(parents=True, exist_ok=True)
        size = (1344 if args.ego else 960, 540)
        frames = int(np.ceil((stop - args.start) * 25 - 1e-7)) + 1
        with mj.Renderer(
            self.model, 540, 960, max_geom=max(2000, self.model.ngeom + 100)
        ) as render:
            writer = imageio_ffmpeg.write_frames(
                str(args.video),
                size,
                fps=25,
                codec="libx264",
                macro_block_size=1,
                output_params=["-threads", "2"],
            )
            writer.send(None)
            try:
                for f in range(frames):
                    i = self.pose(min(stop, args.start + f / 25))
                    cam.lookat[:2] = self.data.xpos[self.body, :2]
                    render.update_scene(self.data, camera=cam, scene_option=opts)
                    frame = render.render()
                    if args.ego:
                        while shots and shots[0][0] <= i:
                            k, path = shots.pop(0)
                            rgb = cv2.imread(str(path))[:, :, ::-1]
                            ego[120:408] = cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_AREA)
                            ego[420:] = 0
                            cv2.putText(
                                ego,
                                f"Last policy RGB   {self.t[k]:.2f} s",
                                (16, 450),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.66,
                                (222, 228, 238),
                                1,
                                cv2.LINE_AA,
                            )
                        frame = np.hstack((frame, ego))
                    writer.send(frame.tobytes())
            finally:
                writer.close()
        if not args.video.is_file() or args.video.stat().st_size == 0:
            raise OSError("No video was written")
        print(f"{args.video}  |  {frames} frames at 25 fps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="completed task/trial directory")
    p.add_argument("--workspace", type=Path, help="alternate prepared benchmark workspace")
    p.add_argument("--angle", type=float, default=-110, help="azimuth relative to initial heading")
    p.add_argument("--start", type=float, default=0, help="seconds, including the 2 s stance")
    p.add_argument("--seconds", type=float, help="optional video duration")
    p.add_argument("--ego", action="store_true", help="include the latest policy RGB in the video")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--view", action="store_true")
    mode.add_argument("--video", type=Path, metavar="MP4")
    args = p.parse_args()
    if args.view and (args.ego or args.seconds is not None):
        p.error("--ego and --seconds require --video")
    motion = Replay(args.folder, args.workspace)
    if not 0 <= args.start < motion.t[-1] or (args.seconds is not None and args.seconds <= 0):
        p.error("Invalid replay time range")
    if args.view:
        motion.view(args)
    else:
        motion.video(args)


if __name__ == "__main__":
    main()
