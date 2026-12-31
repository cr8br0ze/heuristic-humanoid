"""Evaluate one controller on HumanoidDojo Main using a local benchmark installation."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
TASKS = [f"{group}{i:02}" for group in "HIOR" for i in range(1, 11)]
REVISION = "4ff6e0e9dda2a20cf4fe0cf493621d03de362947"


def select(args):
    tasks = args.task or TASKS
    trials = args.trial or list(range(20))
    if len(set(tasks)) != len(tasks) or len(set(trials)) != len(trials):
        raise ValueError("Duplicate task or trial")
    jobs = [(t, k) for t in sorted(tasks) for k in sorted(trials)]
    i, n = map(int, args.shard.split("/"))
    if not 1 <= i <= n <= len(jobs):
        raise ValueError("Use --shard i/n with 1 <= i <= n <= number of cases")
    return jobs[i - 1 :: n]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--benchmark",
        type=Path,
        default=os.getenv("DOJO_BENCHMARK"),
        help="HumanoidDojo benchmark checkout (or DOJO_BENCHMARK)",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=os.getenv("HUMANOIDDOJO_EVAL_CONFIG"),
        help="defaults to runs/evaluation-config.json in the checkout",
    )
    p.add_argument("--out", type=Path, default=Path("runs/main"))
    p.add_argument(
        "--task", choices=TASKS, nargs="+", metavar="H01", help="public IDs, default all"
    )
    p.add_argument(
        "--trial",
        type=int,
        choices=range(20),
        nargs="+",
        metavar="N",
        help="zero-based repetitions or saved indices, default 0 through 19",
    )
    p.add_argument("--starts", choices=["fresh", "fixed"], default="fresh")
    p.add_argument("--shard", default="1/1", help="one-based shard, e.g. 1/4")
    p.add_argument("--record", action="store_true", help="keep motion and requested RGB for replay")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="show selection without reading scenes")
    mode.add_argument("--prepare", action="store_true", help="verify resources and imports only")
    mode.add_argument("--summarize", action="store_true", help="recheck recorded verdicts only")
    mode.add_argument(
        "--merge", type=Path, nargs="+", help="recheck and combine disjoint run folders"
    )
    args = p.parse_args()
    try:
        jobs = select(args)
    except ValueError as err:
        p.error(str(err))
    if not args.plan and not args.benchmark:
        p.error("Set DOJO_BENCHMARK or pass --benchmark")
    return args, jobs


def verify_case(folder, task, trial, mode):
    import zstandard
    from core import read
    from leaderboard import compact, replay, OBSERVER_REVISION, PROTOCOL

    row = read(folder / "receipt.json")
    stage = read(folder / "stage-score.json")
    with (folder / "observations.jsonl.zst").open("rb") as source:
        with zstandard.ZstdDecompressor().stream_reader(source) as data:
            evidence = json.loads(data.read())
    if (row["public_task"], row["trial"], row["fingerprint"]["starts"]) != (task, trial, mode):
        raise ValueError(f"Wrong task, repetition or start mode in {folder}")
    if row["checkpoint_sha256"] != row["fingerprint"]["policy"]:
        raise ValueError(f"Different policy in {folder}")
    if (row["scoring_protocol"], row["observer_revision"]) != (PROTOCOL, OBSERVER_REVISION):
        raise ValueError(f"Different scoring protocol in {folder}")
    if (
        evidence["task_id"] != row["runtime_task"]
        or replay(evidence) != stage["runtime_snapshot"]
        or compact(stage) != row["stage_score"]
        or stage["status"] != row["status"]
    ):
        raise ValueError(f"Scoring evidence mismatch in {folder}")
    return row


def collect(inputs, jobs, mode):
    rows = {}
    for root in inputs:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for key in jobs:
            task, trial = key
            folder = root / task / f"{trial:02d}"
            if not folder.exists():
                continue
            if key in rows:
                raise ValueError(f"Duplicate case {task}/{trial:02d}")
            rows[key] = verify_case(folder, task, trial, mode)
    return rows


def summarize(out, jobs, rows, mode):
    from core import aggregate, write

    results = [rows[key] for key in jobs if key in rows]
    if not results:
        raise ValueError("No completed cases for this selection")
    if any(r["fingerprint"] != results[0]["fingerprint"] for r in results):
        raise ValueError("Cannot combine different policies, runtimes or starts")
    report = aggregate(results, len(jobs))
    report.update(
        starts=mode,
        formal_baseline=False,
        interface="direct-motor",
        missing=[f"{t}/{k:02}" for t, k in jobs if (t, k) not in rows],
    )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", report)
    with (out / "results.csv").open("w", newline="", encoding="utf8") as stream:
        table = csv.writer(stream)
        table.writerow(["task", "trial", "status", "PS", "reason", "steps", "RGB", "seconds"])
        for r in results:
            table.writerow(
                [
                    r["public_task"],
                    r["trial"],
                    r["status"],
                    r["stage_score"]["official_score"],
                    r["reason"],
                    r["steps"],
                    r["frames"],
                    r["seconds"],
                ]
            )
    print(
        json.dumps(
            {
                key: report.get(key)
                for key in (
                    "starts",
                    "requested",
                    "completed",
                    "valid_attempts",
                    "successes",
                    "invalid_or_review",
                    "sr",
                    "ps",
                )
            },
            indent=2,
        )
    )
    if report["missing"]:
        print(f"Incomplete selection. Missing {len(report['missing'])} cases.", file=sys.stderr)
        return 2
    return 0


def compress(path):
    import zstandard

    raw = path.read_bytes()
    dest = path.with_suffix(path.suffix + ".zst")
    with dest.open("xb") as f:
        f.write(zstandard.ZstdCompressor(level=4, write_checksum=True).compress(raw))
    if zstandard.ZstdDecompressor().decompress(dest.read_bytes()) != raw:
        raise OSError(f"Archive mismatch at {dest}")
    path.unlink()


def execute(args, jobs, tools, out):
    from core import read, sha, write
    from prepare import prepare
    from runner import Runtime, renderer, POLICY

    config = args.config or tools.parents[1] / "runs/evaluation-config.json"
    local = read(config)
    if local.get("backend") != "conda":
        raise ValueError("Configure the benchmark's native Conda runtime first")
    tasks = sorted({t for t, _ in jobs})
    verified = prepare(local, tasks)
    runtime = Runtime(tools, local)
    fingerprint = dict(
        starts=args.starts,
        benchmark=REVISION,
        policy=sha(POLICY),
        host=sha(HERE / "runner.py"),
        mapping=verified["task_numbering_sha256"],
        assets=verified["source_assets_manifest_sha256"],
        **runtime.check(args.starts == "fresh"),
    )
    # The installer expands this path inside the renderer source on each machine.
    source = (runtime.service / "figure_renderer_optimized.py").read_text(encoding="utf8")
    source = source.replace(local["reference_runtime"], "@WORKSPACE@")
    fingerprint["renderer"] = hashlib.sha256(source.encode()).hexdigest()
    fingerprint["launcher"] = sha(HERE / "evaluate.py")
    fingerprint["judge"] = sha(tools.parents[1] / "extensions/scoring/python/leaderboard.py")
    print(f"Verified {verified['frozen_files_verified']} scene files.", flush=True)
    if args.prepare:
        print("Prepared. No episode or renderer started.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    spec = dict(fingerprint=fingerprint, record=args.record)
    if manifest.exists() and read(manifest) != spec:
        raise ValueError("Different run settings. Choose another --out directory")
    write(manifest, spec)
    rows = collect([out], jobs, args.starts)
    if any(row["fingerprint"] != fingerprint for row in rows.values()):
        raise ValueError("Incompatible previous result")
    pending = [key for key in jobs if key not in rows]
    if pending:
        with renderer(runtime, out / "renderer" / str(time.time_ns())) as address:
            for task, trial in pending:
                if (
                    sha(POLICY) != fingerprint["policy"]
                    or sha(HERE / "runner.py") != fingerprint["host"]
                ):
                    raise RuntimeError("Controller or host changed during evaluation")
                dest = out / task / f"{trial:02}"
                folder = dest.with_name(dest.name + ".partial." + str(time.time_ns()))
                folder.mkdir(parents=True)
                seed = None
                if args.starts == "fresh":
                    ticket = dest.with_suffix(".seed.json")
                    if not ticket.exists():
                        write(ticket, {"seed": secrets.randbits(63)})
                    seed = read(ticket)["seed"]
                print(f"[{len(rows)+1}/{len(jobs)}] {task}/{trial:02}", flush=True)
                start = time.monotonic()
                row = runtime.episode(address, folder, task, trial, seed, fingerprint, args.record)
                row["seconds"] = round(time.monotonic() - start, 3)
                for name in ("stage-events.jsonl", "observations.jsonl"):
                    compress(folder / name)
                write(folder / "receipt.json", row)
                if sha(POLICY) != fingerprint["policy"]:
                    raise RuntimeError("Policy changed during episode")
                folder.rename(dest)
                rows[task, trial] = row
                print(row["status"], "PS", row["stage_score"]["official_score"], flush=True)
    return summarize(out, jobs, rows, args.starts)


def main():
    args, jobs = cli()
    print(
        f"Main | {args.starts} | {len({t for t,_ in jobs})} tasks | {len(jobs)} episodes"
        f" | shard {args.shard}",
        flush=True,
    )
    if args.plan:
        print(" ".join(f"{t}/{k:02}" for t, k in jobs))
        return 0
    tools = args.benchmark.resolve() / "portable/evaluation"
    core = tools / "core.py"
    if (
        hashlib.sha256(core.read_bytes()).hexdigest()
        != "6845a3e6b6388bf0a0799c4681a80d9b872292c7e72de5b4d66a06ba76ca50b1"
    ):
        raise ValueError(f"Use the Main benchmark revision {REVISION}")
    sys.path[:0] = [str(HERE), str(tools), str(tools.parents[1] / "extensions/scoring/python")]
    out = args.out.resolve()
    if args.merge or args.summarize:
        rows = collect(args.merge or [out], jobs, args.starts)
        return summarize(out, jobs, rows, args.starts)
    return execute(args, jobs, tools, out)


if __name__ == "__main__":
    sys.exit(main())
