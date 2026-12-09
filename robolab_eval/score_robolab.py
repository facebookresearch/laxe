# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Score RoboLab results: success rate, success rate per difficulty tier, and RoboLab score.

Input: ``episode_results.jsonl`` files (or directories searched recursively for them), e.g. the
120 per-task output folders of ``scripts/eval_robolab.sh``. Rules:

* rows are deduplicated by (task_name, run_name, episode); the first row wins;
* SR = successes / episodes over all deduplicated rows;
* tier = the row's ``simple`` / ``moderate`` / ``complex`` attribute;
* score = mean over episodes of 1.0 on success, else the episode's final subtask score
  (``score``, or 0.0 when ``score`` is ``None`` / absent), x100.

    python robolab_eval/score_robolab.py <RoboLab>/output/<run prefix>_*  [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

TIERS = ("simple", "moderate", "complex")


def result_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.rglob("episode_results.jsonl")) if p.is_dir() else [p])
    return files


def score(files: list[Path]) -> dict:
    rows: dict[tuple, dict] = {}
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows.setdefault(
                    (r["task_name"], r.get("run_name"), r.get("episode")), r
                )
    tier = {t: {"success": 0, "episodes": 0, "tasks": set()} for t in TIERS}
    scores: list[float] = []
    failed_without_score = 0
    for r in rows.values():
        (t,) = [a for a in r["attributes"] if a in TIERS]
        succeeded = bool(r["success"])
        tier[t]["success"] += succeeded
        tier[t]["episodes"] += 1
        tier[t]["tasks"].add(r["task_name"])
        if succeeded:
            scores.append(1.0)
        else:
            raw_score = r.get("score")
            if raw_score is None:
                failed_without_score += 1
                scores.append(0.0)
            else:
                scores.append(float(raw_score))
    s = sum(v["success"] for v in tier.values())
    n = sum(v["episodes"] for v in tier.values())
    per_task = collections.Counter(r["task_name"] for r in rows.values())
    return {
        "files": len(files),
        "tasks": len(per_task),
        "episodes": n,
        "successes": s,
        "success_rate": 100.0 * s / n if n else float("nan"),
        "tiers": {
            t: {
                "successes": v["success"],
                "episodes": v["episodes"],
                "tasks": len(v["tasks"]),
                "success_rate": 100.0 * v["success"] / v["episodes"]
                if v["episodes"]
                else float("nan"),
            }
            for t, v in tier.items()
        },
        "score": 100.0 * sum(scores) / len(scores) if scores else float("nan"),
        "score_episodes": len(scores),
        "failed_without_score": failed_without_score,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "paths", nargs="+", help="episode_results.jsonl files or directories"
    )
    p.add_argument("--json", default="", help="also write the summary here")
    a = p.parse_args()
    out = score(result_files(a.paths))
    tiers = "  ".join(
        f"{t} {v['successes']}/{v['episodes']} = {v['success_rate']:.1f} ({v['tasks']} tasks)"
        for t, v in out["tiers"].items()
    )
    print(
        f"SR {out['successes']}/{out['episodes']} = {out['success_rate']:.2f} ({out['tasks']} tasks) | {tiers} | "
        f"score {out['score']:.2f} over {out['score_episodes']} episodes"
    )
    n_failed = out["episodes"] - out["successes"]
    if n_failed > 0 and out["failed_without_score"] == n_failed:
        print(
            f"WARNING: all {n_failed} failed episode(s) have score=None (counted as 0.0); "
            "subtask progress checking may have been disabled (pass --enable-subtask).",
            file=sys.stderr,
        )
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
