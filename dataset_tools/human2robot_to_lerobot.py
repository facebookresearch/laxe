# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert the HumanAndRobot HDF5 episodes into one LeRobot v3.0 dataset root.

Input: a local download of https://huggingface.co/datasets/dannyXSC/HumanAndRobot. ``--src`` is the
repository root; every directory below it that holds ``.hdf5`` episodes (``data/v0/<task>``,
``data/v1/<task>[/<variant>]``) is one task directory.

Output (``--out``), per episode:

* ``action`` and ``observation.state``: end-effector pose and gripper
  ``[x, y, z, roll, pitch, yaw, gripper]`` in metres and radians (the source stores millimetres and
  degrees). The source ``/action`` field is the human hand pose in the robot frame, not a robot
  command; it is written as ``observation.state.human_hand`` where present.
* ``observation.state.joint`` / ``observation.state.joint_velocity`` (radians) where the source has
  ``qpos`` / ``qvel``.
* h264 videos ``observation.images.robot_camera`` and ``observation.images.human_camera`` (the
  source stores BGR frames; they are written as RGB).
* ``fps`` measured per episode from the ``/timestamp`` span (1 s resolution) and rounded;
  timestamps are ``frame_index / fps``.

Episodes shorter than 8 frames are skipped, held-out ``eval``/``val``/``test`` directories are
skipped unless ``--include-eval``, and depth maps are not converted. Surviving episodes are
numbered densely ``0..N-1`` with explicit Arrow schemas, and ``--out`` must be absent or empty so
stale files from earlier runs can never mix with the new dataset.

Example::

    python human2robot_to_lerobot.py --src HumanAndRobot --out human2robot_lerobot
    python human2robot_to_lerobot.py --src HumanAndRobot --out sample_out --only data/v0/grab_cube --limit 4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROBOT_VIEW = "observation.images.robot_camera"
HUMAN_VIEW = "observation.images.human_camera"
CHUNK_SIZE = 1000

# Instruction sentence per source task directory, keyed on the directory name with any trailing
# "_v1"/"_v0" removed. A directory name is never used as an instruction.
TASK_INSTRUCTIONS: dict[str, str] = {
    "grab_cube": "grab the cube",
    "grab_cube2": "grab the cube",
    "grab_both_cubes": "grab both cubes",
    "grab_two_cubes1": "grab the two cubes",
    "grab_two_cubes2": "grab the two cubes",
    "grab_cup": "grab the cup",
    "grab_pencil": "grab the pencil",
    "grab_pencil1": "grab the pencil",
    "grab_pencil2": "grab the pencil",
    "grab_to_plate1": "grab the object and put it on the first plate",
    "grab_to_plate2": "grab the object and put it on the second plate",
    "grab_to_plate1_and_back": "grab the object, put it on the first plate, and bring it back",
    "grab_to_plate2_and_back": "grab the object, put it on the second plate, and bring it back",
    "grab_to_plate2_and_pull": "grab the object, put it on the second plate, and pull the plate",
    "pull_plate": "pull the plate",
    "pull_plate_grab_cube": "pull the plate and grab the cube",
    "push_box": "push the box",
    "push_box_common": "push the box",
    "push_box_random": "push the box to a random position",
    "push_box_two": "push the two boxes",
    "push_plate": "push the plate",
    "cloth": "fold the cloth",
    "cloth12": "fold the cloth",
    "cloth13": "fold the cloth",
    "cloth21": "fold the cloth",
    "cloth31": "fold the cloth",
    "roll": "roll the object",
    "writing": "write with the pen",
    "writing_a": "write the letter a",
    "writing_t": "write the letter t",
    "writing_circle": "draw a circle",
    "writing_circle_inv": "draw a circle counter-clockwise",
    "writing_cross": "draw a cross",
    "writing_rec": "draw a rectangle",
    "writing_tri": "draw a triangle",
    "writing_random": "draw a random shape",
    "gripper": "open and close the gripper",
}

# Path components that mark a held-out split nested inside a task directory (data/v1/cloth/eval).
EVAL_COMPONENTS = frozenset({"eval", "val", "test"})


def is_eval_dir(reldir: str) -> bool:
    return bool(EVAL_COMPONENTS & set(Path(reldir).parts))


def instruction_for(reldir: str) -> str:
    """Instruction for a task directory, from its deepest known path component; unknown is fatal."""
    for part in reversed(Path(reldir).parts):
        name = part
        for suffix in ("_v1", "_v0"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        if name in TASK_INSTRUCTIONS:
            return TASK_INSTRUCTIONS[name]
    raise KeyError(
        f"No instruction for task dir {reldir!r}. Add it to TASK_INSTRUCTIONS; a directory name "
        "is never used as an instruction."
    )


def find_task_dirs(src: Path) -> dict[str, list[str]]:
    """``{task dir: [episode paths]}`` for every ``.hdf5`` below ``src``, as paths relative to it.

    Hidden files and directories (for example a download cache) are ignored.
    """
    by_dir: dict[str, list[str]] = {}
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel = Path(dirpath).relative_to(src).as_posix()
        rel = "" if rel == "." else rel
        for name in sorted(filenames):
            if name.endswith(".hdf5") and not name.startswith("."):
                by_dir.setdefault(rel, []).append(f"{rel}/{name}" if rel else name)
    return by_dir


def encode_mp4(frames: np.ndarray, path: Path, fps: int, crf: int = 23) -> float:
    """Write ``[T, H, W, 3]`` uint8 RGB as h264/yuv420p (keyframe every 2 frames). Returns seconds."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast", "g": "2"}
        for frame in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return len(frames) / fps


def episode_table_schema(*, has_joint: bool, has_joint_vel: bool, has_hand: bool):
    """Explicit PyArrow schema for one converted episode parquet."""
    import pyarrow as pa

    vec7 = pa.list_(pa.float32(), 7)
    fields = [
        pa.field("action", vec7),
        pa.field("observation.state", vec7),
        pa.field("timestamp", pa.float32()),
        pa.field("frame_index", pa.int64()),
        pa.field("episode_index", pa.int64()),
        pa.field("index", pa.int64()),
        pa.field("task_index", pa.int64()),
    ]
    if has_joint:
        fields.append(pa.field("observation.state.joint", vec7))
    if has_joint_vel:
        fields.append(pa.field("observation.state.joint_velocity", vec7))
    if has_hand:
        fields.append(pa.field("observation.state.human_hand", vec7))
    return pa.schema(fields)


def read_episode(h5_path: Path, default_fps: int) -> dict | None:
    """Load one HDF5 episode into SI-unit arrays, or None if it is shorter than 8 frames."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        n = int(f["end_position"].shape[0])
        if n < 8:
            return None
        # uint16 arrays holding 8-bit BGR values.
        human = np.asarray(f["/cam_data/human_camera"][()], dtype=np.uint8)[..., ::-1]
        robot = np.asarray(f["/cam_data/robot_camera"][()], dtype=np.uint8)[..., ::-1]

        end_position = np.asarray(f["end_position"][()], dtype=np.float64)
        gripper = np.asarray(f["gripper_state"][()], dtype=np.float64).reshape(-1)
        stamps = np.asarray(f["timestamp"][()], dtype=np.float64)
        # Optional: absent from several task directories.
        qpos = np.asarray(f["qpos"][()], dtype=np.float64) if "qpos" in f else None
        qvel = np.asarray(f["qvel"][()], dtype=np.float64) if "qvel" in f else None
        hand_action = (
            np.asarray(f["action"][()], dtype=np.float64) if "action" in f else None
        )
        has_depth = "depth_data" in f

    span = float(stamps[-1] - stamps[0])
    fps = int(round(n / span)) if span > 0 else default_fps
    if not 1 <= fps <= 120:
        fps = default_fps

    # mm -> m, deg -> rad.
    state = np.concatenate(
        [
            end_position[:, :3] / 1000.0,
            np.deg2rad(end_position[:, 3:6]),
            gripper[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    if hand_action is not None:
        hand = np.concatenate(
            [
                hand_action[:, :3] / 1000.0,
                np.deg2rad(hand_action[:, 3:6]),
                hand_action[:, 6:7],
            ],
            axis=1,
        ).astype(np.float32)
    else:
        hand = None

    t = min(n, len(human), len(robot))
    return {
        "n": t,
        "fps": fps,
        "human": human[:t],
        "robot": robot[:t],
        "action": state[:t],
        "state": state[:t],
        "joint": None if qpos is None else np.deg2rad(qpos[:t]).astype(np.float32),
        "joint_velocity": (
            None if qvel is None else np.deg2rad(qvel[:t]).astype(np.float32)
        ),
        "hand": None if hand is None else hand[:t],
        "has_depth": has_depth,
    }


def convert_one(job: dict) -> dict:
    """Convert one episode into staging files (worker process). Reports errors instead of raising."""
    try:
        ep = read_episode(Path(job["h5"]), job["default_fps"])
        if ep is None:
            return {"ok": True, "skipped": "too_short", "h5": job["h5"]}

        raw_dir = Path(job["raw_dir"])
        job_id = int(job["job_id"])
        stem = f"job_{job_id:07d}"

        robot_mp4 = raw_dir / f"{stem}_robot.mp4"
        human_mp4 = raw_dir / f"{stem}_human.mp4"
        dur = encode_mp4(ep["robot"], robot_mp4, ep["fps"])
        encode_mp4(ep["human"], human_mp4, ep["fps"])

        n = ep["n"]
        timestamps = (np.arange(n, dtype=np.float32) / ep["fps"]).astype(np.float32)
        table = {
            "action": [r.tolist() for r in ep["action"]],
            "observation.state": [r.tolist() for r in ep["state"]],
            "timestamp": timestamps.tolist(),
            "frame_index": list(range(n)),
            "episode_index": [0] * n,  # assigned densely in write_meta
            "index": list(range(n)),  # made global in write_meta
            "task_index": [int(job["task_index"])] * n,
        }
        # Optional columns only where the source has them (never zero-filled).
        for column, key in (
            ("observation.state.joint", "joint"),
            ("observation.state.joint_velocity", "joint_velocity"),
            ("observation.state.human_hand", "hand"),
        ):
            if ep[key] is not None:
                table[column] = [r.tolist() for r in ep[key]]

        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = episode_table_schema(
            has_joint=ep["joint"] is not None,
            has_joint_vel=ep["joint_velocity"] is not None,
            has_hand=ep["hand"] is not None,
        )
        raw_parquet = raw_dir / f"{stem}.parquet"
        raw_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(table, schema=schema), raw_parquet)

        return {
            "ok": True,
            "job_id": job_id,
            "raw_parquet": str(raw_parquet),
            "raw_robot_mp4": str(robot_mp4),
            "raw_human_mp4": str(human_mp4),
            "length": n,
            "fps": ep["fps"],
            "duration": dur,
            "task_index": int(job["task_index"]),
            "task": job["task"],
            "has_hand": ep["hand"] is not None,
            "has_joint": ep["joint"] is not None,
            "has_depth": bool(ep["has_depth"]),
            "source": job["h5"],
            "height": int(ep["robot"].shape[1]),
            "width": int(ep["robot"].shape[2]),
        }
    except Exception as exc:  # noqa: BLE001 - a worker reports, it does not die
        return {
            "ok": False,
            "h5": job["h5"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1200:],
        }


def _check_empty_output(out: Path) -> None:
    """Refuse an existing non-empty output path so stale files can never mix with a new build."""
    if not out.exists():
        return
    if not out.is_dir():
        raise SystemExit(f"--out {out} exists and is not a directory")
    if any(out.iterdir()):
        raise SystemExit(
            f"--out {out} already exists and is not empty; give a new or empty directory "
            "so stale files from earlier runs cannot remain."
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert the HumanAndRobot HDF5 dataset into one LeRobot v3.0 root."
    )
    ap.add_argument(
        "--src",
        required=True,
        help="local download of the dannyXSC/HumanAndRobot repository (the directory holding data/)",
    )
    ap.add_argument("--out", required=True, help="output LeRobot v3.0 root (must not exist or be empty)")
    ap.add_argument(
        "--only",
        default=None,
        help="convert only this task directory, relative to --src (e.g. data/v0/grab_cube)",
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="max episodes per task directory (0 = all)"
    )
    ap.add_argument("--workers", type=int, default=20, help="parallel worker processes")
    ap.add_argument(
        "--default-fps",
        type=int,
        default=30,
        help="fps used when the /timestamp span is zero or outside 1-120",
    )
    ap.add_argument(
        "--include-eval",
        action="store_true",
        help="also convert the held-out eval/val/test directories (excluded by default)",
    )
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        print(f"--src {src} is not a directory", file=sys.stderr)
        return 2
    out = Path(args.out).resolve()
    try:
        _check_empty_output(out)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2

    by_dir = find_task_dirs(src)
    dirs = sorted(by_dir)
    if args.only:
        dirs = [d for d in dirs if d == args.only]
    if not args.include_eval:
        held_out = [d for d in dirs if is_eval_dir(d)]
        if held_out:
            print(
                f"EXCLUDING {len(held_out)} held-out split dir(s) "
                f"({sum(len(by_dir[d]) for d in held_out)} episodes): {held_out}. "
                "Pass --include-eval to convert them anyway.",
                flush=True,
            )
        dirs = [d for d in dirs if not is_eval_dir(d)]
    if not dirs:
        print(f"no .hdf5 task dirs under {src} (--only {args.only!r})", file=sys.stderr)
        return 2

    # Resolve every instruction before encoding anything (unknown directories are fatal).
    task_of_dir = {d: instruction_for(d) for d in dirs}
    tasks = sorted(set(task_of_dir.values()))
    task_index = {t: i for i, t in enumerate(tasks)}

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    raw_dir = stage / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (stage / "meta").mkdir(parents=True, exist_ok=True)

    episodes: list[dict] = []
    failures: list[dict] = []
    next_job_id = 0
    t0 = time.time()

    try:
        for di, reldir in enumerate(dirs, 1):
            paths = sorted(
                by_dir[reldir],
                key=lambda p: int("".join(c for c in Path(p).stem if c.isdigit()) or 0),
            )
            if args.limit:
                paths = paths[: args.limit]

            jobs = []
            for p in paths:
                jobs.append(
                    {
                        "h5": str(src / p),
                        "raw_dir": str(raw_dir),
                        "job_id": next_job_id,
                        "task": task_of_dir[reldir],
                        "task_index": task_index[task_of_dir[reldir]],
                        "default_fps": args.default_fps,
                    }
                )
                next_job_id += 1

            done = skipped = 0
            if args.workers <= 1:
                results = map(convert_one, jobs)
            else:
                with ProcessPoolExecutor(args.workers) as pool:
                    results = list(pool.map(convert_one, jobs))
            for res in results:
                if not res["ok"]:
                    failures.append(res)
                elif res.get("skipped"):
                    skipped += 1
                else:
                    episodes.append(res)
                    done += 1
            print(
                f"[{di}/{len(dirs)}] {reldir}: {done} converted, {skipped} skipped "
                f"(too short), {len(failures)} failed so far  [{time.time() - t0:.0f}s]",
                flush=True,
            )

        if not episodes:
            print("no episodes converted", file=sys.stderr)
            for f in failures[:5]:
                print(f, file=sys.stderr)
            shutil.rmtree(stage, ignore_errors=True)
            return 1

        write_meta(stage, episodes, tasks, failures)
        shutil.rmtree(raw_dir, ignore_errors=True)
        if out.exists():
            _check_empty_output(out)
            out.rmdir()
        os.rename(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    print(
        f"DONE {len(episodes)} episodes, {sum(e['length'] for e in episodes)} frames, "
        f"{len(failures)} failures in {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )
    for f in failures[:10]:
        print(f"  FAIL {f['h5']}: {f['error']}", flush=True)
    return 1 if failures else 0


def write_meta(
    out: Path, episodes: list[dict], tasks: list[str], failures: list
) -> None:
    """Assign dense ``0..N-1`` episode indices, move staged files into place, and write ``meta/``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    episodes = sorted(episodes, key=lambda e: e["job_id"])
    fps = int(round(float(np.median([e["fps"] for e in episodes]))))
    shapes = {(e["height"], e["width"]) for e in episodes}
    if len(shapes) != 1:
        raise ValueError(
            f"episodes have {len(shapes)} distinct frame shapes {sorted(shapes)}; "
            "info.json can only declare one. Convert each shape to its own root."
        )
    height, width = episodes[0]["height"], episodes[0]["width"]
    n_hand = sum(bool(e["has_hand"]) for e in episodes)
    n_joint = sum(bool(e.get("has_joint")) for e in episodes)
    n_depth = sum(bool(e.get("has_depth")) for e in episodes)

    cursor = 0
    rows = []
    for dense_idx, ep in enumerate(episodes):
        chunk, filei = dense_idx // CHUNK_SIZE, dense_idx % CHUNK_SIZE
        rel = f"chunk-{chunk:03d}/file-{filei:03d}"

        for view, raw_key in (
            (ROBOT_VIEW, "raw_robot_mp4"),
            (HUMAN_VIEW, "raw_human_mp4"),
        ):
            dst_mp4 = out / "videos" / view / f"{rel}.mp4"
            dst_mp4.parent.mkdir(parents=True, exist_ok=True)
            os.replace(ep[raw_key], dst_mp4)

        raw_pth = Path(ep["raw_parquet"])
        table = pq.read_table(raw_pth)
        n = table.num_rows
        table = table.set_column(
            table.column_names.index("episode_index"),
            "episode_index",
            pa.array([dense_idx] * n, type=pa.int64()),
        )
        table = table.set_column(
            table.column_names.index("index"),
            "index",
            pa.array(list(range(cursor, cursor + n)), type=pa.int64()),
        )
        dst_parquet = out / "data" / f"{rel}.parquet"
        dst_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst_parquet)
        raw_pth.unlink(missing_ok=True)

        row = {
            "episode_index": dense_idx,
            "tasks": [ep["task"]],
            "length": n,
            # The recording rate varies per episode; info["fps"] is only the median.
            "fps": int(ep["fps"]),
            "data/chunk_index": chunk,
            "data/file_index": filei,
            "dataset_from_index": cursor,
            "dataset_to_index": cursor + n,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for view in (ROBOT_VIEW, HUMAN_VIEW):
            row[f"videos/{view}/chunk_index"] = chunk
            row[f"videos/{view}/file_index"] = filei
            row[f"videos/{view}/from_timestamp"] = 0.0
            row[f"videos/{view}/to_timestamp"] = float(ep["duration"])
        rows.append(row)
        cursor += n

    episodes_schema = pa.schema(
        [
            pa.field("episode_index", pa.int64()),
            pa.field("tasks", pa.list_(pa.string())),
            pa.field("length", pa.int64()),
            pa.field("fps", pa.int64()),
            pa.field("data/chunk_index", pa.int64()),
            pa.field("data/file_index", pa.int64()),
            pa.field("dataset_from_index", pa.int64()),
            pa.field("dataset_to_index", pa.int64()),
            pa.field("meta/episodes/chunk_index", pa.int64()),
            pa.field("meta/episodes/file_index", pa.int64()),
            *(
                field
                for view in (ROBOT_VIEW, HUMAN_VIEW)
                for field in (
                    pa.field(f"videos/{view}/chunk_index", pa.int64()),
                    pa.field(f"videos/{view}/file_index", pa.int64()),
                    pa.field(f"videos/{view}/from_timestamp", pa.float64()),
                    pa.field(f"videos/{view}/to_timestamp", pa.float64()),
                )
            ),
        ]
    )
    (out / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=episodes_schema),
        out / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    tasks_schema = pa.schema(
        [pa.field("task_index", pa.int64()), pa.field("task", pa.string())]
    )
    pq.write_table(
        pa.table({"task_index": list(range(len(tasks))), "task": tasks}, schema=tasks_schema),
        out / "meta" / "tasks.parquet",
    )

    def video_feature() -> dict:
        return {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": fps,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    features = {
        ROBOT_VIEW: video_feature(),
        HUMAN_VIEW: video_feature(),
        "action": {
            "dtype": "float32",
            "shape": [7],
            "fps": fps,
            "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": [7],
            "fps": fps,
            "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    # Partial features: present only on the episodes whose source has them.
    if n_joint:
        features["observation.state.joint"] = {
            "dtype": "float32",
            "shape": [7],
            "fps": fps,
        }
        features["observation.state.joint_velocity"] = {
            "dtype": "float32",
            "shape": [7],
            "fps": fps,
        }
    if n_hand:
        features["observation.state.human_hand"] = {
            "dtype": "float32",
            "shape": [7],
            "fps": fps,
            "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "human2robot",
        "total_episodes": len(episodes),
        "total_frames": cursor,
        "total_tasks": len(tasks),
        "chunks_size": CHUNK_SIZE,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": fps,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
        "conversion_notes": {
            "source": "https://huggingface.co/datasets/dannyXSC/HumanAndRobot",
            "source_units": "end_position mm+deg, qpos deg; converted to m+rad here",
            "action_definition": (
                "end-effector pose + gripper, for v0 and v1 alike. The v1 /action "
                "field is the HUMAN HAND pose in the robot frame and is emitted "
                "separately as observation.state.human_hand."
            ),
            "timestamps": "reconstructed as frame_index/fps; source /timestamp is 1 s resolution",
            "fps_is_heterogeneous": (
                "the source recording rate varies per episode (~14-30 fps measured). "
                "info.fps is the MEDIAN; each episode carries its own `fps` column in "
                "meta/episodes and its mp4 and parquet timestamps use that rate."
            ),
            "fps_min": int(min(e["fps"] for e in episodes)),
            "fps_max": int(max(e["fps"] for e in episodes)),
            "skipped_episodes_shorter_than": 8,
            "failures": len(failures),
            "partial_feature_coverage": {
                "observation.state.joint": f"{n_joint}/{len(episodes)}",
                "observation.state.joint_velocity": f"{n_joint}/{len(episodes)}",
                "observation.state.human_hand": f"{n_hand}/{len(episodes)}",
            },
            "depth_present_but_not_converted": f"{n_depth}/{len(episodes)} episodes",
        },
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
