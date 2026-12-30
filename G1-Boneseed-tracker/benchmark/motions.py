"""Stream the licensed BONES-SEED G1 archive to an indexed cache.

Motion Data by Bones Studio. The data remains on the evaluation machine.
Motion IDs, membership and scores are never passed to the controller.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib, json, re, shutil, tarfile, tempfile, time
from pathlib import Path
from typing import NamedTuple

from isal import igzip
import numpy as np
from scipy.spatial.transform import Rotation

DT = 0.02
INDEX = "8357d7f686386248089269e06abdf8863cf0b6d9ec07b3540263c3074b19ca82"
POSES = "a522c88684e1878b2b8f45ef4e6b49db300db82ec0f8086525c72ffdab3387d9"
ARCHIVE = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"
CAT = "a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def names():
    a = ["Frame"] + ["root_" + k + s for k in ("translate", "rotate") for s in "XYZ"]
    for limbs in [
        ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"),
        None,
        (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        ),
    ]:
        if limbs is None:
            a += ["waist_" + k + "_joint_dof" for k in ("yaw", "roll", "pitch")]
        else:
            a += [s + "_" + k + "_joint_dof" for s in ("left", "right") for k in limbs]
    return a


HEADER = ",".join(names()).encode("ascii")


def decode(data):
    header, raw = data.split(b"\n", 1)
    if header.strip() != HEADER:
        raise ValueError("Unexpected 36-column G1 CSV header")
    raw = raw.rstrip(b"\r\n").replace(b"\r", b"")
    x = np.fromstring(raw.replace(b"\n", b","), sep=",", dtype=np.float64).reshape(-1, 36)
    n = len(x)
    if (
        n < 4
        or raw.count(b"\n") + 1 != n
        or not np.array_equal(x[:, 0], np.arange(n))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid frame sequence")
    frames = int(np.floor(((n - 1) / 120.0) / 0.02)) + 1
    if frames < 2:
        raise ValueError("short clip")
    t = np.arange(frames, dtype=np.float32) * np.float32(0.02) * np.float32(120)
    i = np.minimum(t.astype(np.int64), n - 2)
    u = np.clip(t - i.astype(np.float32), 0.0, 1.0)[:, None]
    src = Rotation.from_euler("xyz", x[:, 4:7], degrees=True).as_quat(scalar_first=True)
    qa, qb = src[i], src[i + 1]
    dot = (qa * qb).sum(axis=1, keepdims=True)
    qb = np.where(dot < 0, -qb, qb)
    theta = np.arccos(np.minimum(np.abs(dot), 1.0))
    a = np.sinc((1.0 - u) * theta / np.pi) * (1.0 - u)
    b = np.sinc(u * theta / np.pi) * u
    quat = qa * a + qb * b
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    y = np.empty((frames, 36), dtype="<f4")
    p = x[:, 1:4].astype(np.float32) / np.float32(100.0)
    j = np.deg2rad(x[:, 7:]).astype(np.float32)
    y[:, :3] = p[i] * (1.0 - u) + p[i + 1] * u
    y[:, 3:7] = quat
    y[:, 7:] = j[i] * (1.0 - u) + j[i + 1] * u
    if not np.isfinite(y).all():
        raise ValueError("nonfinite at 50 Hz")
    return n, y


def convert(batch):
    out = []
    for path, payload in batch:
        try:
            n, y = decode(payload)
        except Exception as e:
            raise RuntimeError(f"decode failed for {path}: {e}") from e
        out.append((path, n, len(y), y.tobytes()))
    return out


def bodies(src):
    with igzip.open(src, "rb") as f, tarfile.open(fileobj=f, mode="r|", bufsize=1024 * 256) as arc:
        for m in arc:
            if not m.isfile():
                continue
            p = m.name.removeprefix("./")
            if not p.endswith(".csv"):
                continue
            if (
                re.fullmatch(r"g1/csv/\d+/[^/]+\.csv", p) is None
                or not 0 < m.size < 512 * 1024 * 1024
            ):
                raise ValueError("Unexpected member")
            yield p, arc.extractfile(m).read()
            if len(arc.members) > 4096:
                arc.members.clear()


def prepared(src, pool, jobs):
    q = deque()
    batch = []
    size = 0
    for path, payload in bodies(src):
        batch.append((path, payload))
        size += len(payload)
        if size >= 1.5e6:
            q.append(pool.submit(convert, batch))
            batch = []
            size = 0
            if len(q) >= jobs * 3:
                yield from q.popleft().result()
    if batch:
        q.append(pool.submit(convert, batch))
    for f in q:
        yield from f.result()


class Clip(NamedTuple):
    i: int
    start: int
    frames: int


def write_cache(src, root, jobs):
    """Stream the compressed archive once. Record original disk order as offsets."""
    print("Checking the original archive...", flush=True)
    if sha(src) != ARCHIVE:
        raise ValueError("Unexpected archive SHA-256. Use the unmodified G1 .tar.gz.")
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root.parent).free < 8_000_000_000:
        raise OSError(
            "Need 8 GB of free space for the 50 Hz cache. Choose --cache on another disk."
        )
    with tempfile.TemporaryDirectory(prefix=".g1-", dir=root.parent) as scratch:
        temp = Path(scratch) / "cache"
        temp.mkdir()
        records = {}
        pos = 0
        begin = time.monotonic()
        with (temp / "qpos.f32").open("xb") as file, ProcessPoolExecutor(jobs) as pool:
            for path, n, m, raw in prepared(src, pool, jobs):
                if path in records:
                    raise ValueError("Duplicate motion")
                records[path] = (pos, n, m)
                file.write(raw)
                pos += m
                if len(records) % 5000 == 0:
                    print(
                        f"Building the 50 Hz cache... {time.monotonic()-begin:.0f} s",
                        flush=True,
                    )
        paths = sorted(records)
        if (
            len(paths) != 142220
            or hashlib.sha256(("\n".join(paths) + "\n").encode()).hexdigest() != CAT
        ):
            raise ValueError("Unexpected catalog")
        mask = selection()
        with (temp / "catalog.tsv").open("w", encoding="utf8", newline="\n") as f:
            f.write("id\tstart\traw_frames\tframes\tbench\tpath\n")
            for i, p in enumerate(paths):
                offset, raw, frames = records[p]
                f.write(f"{i}\t{offset}\t{raw}\t{frames}\t{int(mask[i])}\t{p}\n")
        verify(temp)
        (temp / "ready.json").write_text(
            json.dumps(
                dict(
                    all=len(paths),
                    bench=int(mask.sum()),
                    frames=pos,
                    paths_sha256=CAT,
                    catalog_sha256=INDEX,
                    archive_sha256=ARCHIVE,
                    qpos_sha256=POSES,
                )
            ),
            encoding="utf8",
        )
        temp.rename(root)


def selection():
    file = Path(__file__).with_name("standard.txt")
    mask = np.zeros(142220, dtype=bool)
    for lo, hi in np.loadtxt(file, dtype=int):
        if not 0 <= lo <= hi < 142220 or mask[lo : hi + 1].any():
            raise ValueError("Invalid standard motion ranges")
        mask[lo : hi + 1] = True
    if mask.sum() != 129514:
        raise ValueError("Incomplete standard motion ranges")
    return mask


def verify(root):
    if sha(root / "catalog.tsv") != INDEX:
        raise ValueError("Unexpected catalog, select a fresh --cache directory")
    file = root / "qpos.f32"
    if file.stat().st_size != 51914189 * 36 * 4 or sha(file) != POSES:
        raise ValueError("Unexpected pose data, select a fresh --cache directory")


class Catalog:
    def __init__(self, data, cache, jobs):
        data = data.expanduser().resolve()
        if data.is_dir() and (data / "catalog.tsv").is_file():
            root, src = data, None
            if cache is not None:
                raise ValueError("Use --cache with the original archive or its parent directory")
        else:
            src = data / "g1.tar.gz" if data.is_dir() else data
            if not src.is_file():
                raise FileNotFoundError("Give the archive path or a verified 50 Hz cache directory")
            root = cache.expanduser().resolve() if cache else src.with_name("g1-50hz")
        if not root.exists():
            write_cache(src, root, jobs)
        else:
            print("Checking cached motion data...", flush=True)
            if not (root / "catalog.tsv").is_file():
                raise ValueError("--cache must name a new directory or a complete 50 Hz cache")
            verify(root)
        mask = selection()
        self.rows = []
        with (root / "catalog.tsv").open(encoding="utf8") as f:
            next(f)
            for original_id, row in enumerate(f):
                i, start, _, n, b, _ = row.split("\t")
                i = int(i)
                if i != original_id or mask[i] != bool(int(b)):
                    raise ValueError("Motion selection differs from the standard catalog")
                if mask[i]:
                    self.rows.append(Clip(i, int(start), int(n)))
        self.q = np.memmap(root / "qpos.f32", mode="r", dtype="<f4", shape=(51914189, 36))
        if (
            len(self.rows) != 129514
            or sum(c.frames - 1 for c in self.rows) != 47204016
        ):
            raise ValueError("Unexpected number of clips or steps")
        print("Verified 129,514 standard motions", flush=True)

    def poses(self, c):
        return self.q[c.start : c.start + c.frames]


def reference(q):
    q = np.array(q, dtype=float, order="C", copy=True)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v = np.empty((len(q), 35))
    v[:, :3] = np.gradient(q[:, :3], DT, axis=0)
    v[:, 6:] = np.gradient(q[:, 7:], DT, axis=0)
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    i = np.arange(len(q))
    b = np.minimum(i + 1, len(q) - 1)
    a = np.maximum(i - 1, 0)
    w = (rot[b] * rot[a].inv()).as_rotvec() / ((b - a)[:, None] * DT)
    v[:, 3:6] = rot.inv().apply(w)
    return q, v
