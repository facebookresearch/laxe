#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Fit the action normaliser statistics of every dataset in the codec mixture into
# LAXE_ACTION_STATS_DIR: one <dataset>_aligned_stats.json per dataset plus action_scale_pin.json,
# the position scale shared by all datasets, fitted on DROID, RoboCasa365 and RoboTwin (or on the
# datasets in PIN_POOL). Run it once, before scripts/train_codec.sh; every later step reads
# LAXE_ACTION_STATS_DIR.
#
#   LAXE_ACTION_STATS_DIR=$OUT/stats DROID_ROOT=... ROBOCASA_ROOT=... bash scripts/fit_action_stats.sh
#
# Required environment:
#   LAXE_ACTION_STATS_DIR  output directory (must not hold statistics yet)
#   the dataset roots of the mixture (DROID_ROOT, ROBOCASA_ROOT, ...; the script names the missing
#   ones), EGODEX_GHOST_MASK_DIR and ROBOTWIN_ARX5_URDF, as for training (README, "Datasets")
#
# Optional environment:
#   LAXE_SKIP_DATASETS  colon-separated datasets to leave out, as for training
#   PIN_POOL            datasets action_scale_pin.json is fitted from, separated by commas or colons
#                       (default droid,robocasa365,robotwin). Needed when LAXE_SKIP_DATASETS leaves
#                       out any of these three: name the datasets the pin is fitted from instead, for
#                       example PIN_POOL=droid for a DROID-only run (or set PIN_FROM)
#   PIN_FROM            an existing action_scale_pin.json to use instead of fitting one
#   STATS_WORK_DIR      cache of extracted action rows (default: $LAXE_ACTION_STATS_DIR.work)
#   WORKERS             extraction processes (default: min(16, CPUs))
#
# Paths may be relative to the directory the script is run from. Extra arguments are passed to
# `python -m cosmos_framework.data.generator.action.stats_fit`, which runs in cosmos_framework/ (give
# paths in them as absolute paths).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath LAXE_ACTION_STATS_DIR STATS_WORK_DIR PIN_FROM
laxe_abspath_datasets
: "${LAXE_ACTION_STATS_DIR:?set LAXE_ACTION_STATS_DIR (output directory)}"
export PYTHONPATH="${ROOT}/cosmos_framework${PYTHONPATH:+:${PYTHONPATH}}"

# The helper writes the arguments to file descriptor 3 and its standard output to stderr, so that log
# lines printed while the recipe is imported cannot become arguments.
ROOT_LINES="$(python - 3>&1 1>&2 <<'PY'
import os, re, sys
from cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec import (
    dataset_roots,
)

missing = set()


def resolve(template: str) -> str:
    def env(match: re.Match) -> str:
        value = os.environ.get(match.group(1), "")
        if not value:
            missing.add(match.group(1))
        return value

    return re.sub(r"\$\{oc\.env:([A-Za-z0-9_]+)\}", env, template)


pairs = [
    (member, resolve(root))
    for member, root in dataset_roots(normalized_only=True)
]
if not pairs:
    sys.exit("fit_action_stats: no normalizable datasets selected; nothing to fit")
if missing:
    sys.exit("fit_action_stats: set " + ", ".join(sorted(missing)))
args = []
for member, root in pairs:
    args.append(f"--root={member}={root}")
    if member == "egodex":
        if not os.environ.get("EGODEX_GHOST_MASK_DIR"):
            sys.exit("fit_action_stats: set EGODEX_GHOST_MASK_DIR")
        args.append(f"--egodex-ghost-mask-dir={os.environ['EGODEX_GHOST_MASK_DIR']}")
with os.fdopen(3, "w") as out:
    out.write("".join(f"{arg}\n" for arg in args))
PY
)"
mapfile -t ROOT_ARGS <<< "${ROOT_LINES}"

ARGS=("${ROOT_ARGS[@]}" --out "${LAXE_ACTION_STATS_DIR}" --work-dir "${STATS_WORK_DIR:-${LAXE_ACTION_STATS_DIR%/}.work}")
if [ -n "${WORKERS:-}" ]; then
  ARGS+=(--workers "${WORKERS}")
fi
if [ -n "${PIN_FROM:-}" ]; then
  ARGS+=(--pin-from "${PIN_FROM}")
fi
if [ -n "${PIN_POOL:-}" ]; then
  ARGS+=(--pin-pool "${PIN_POOL//:/,}")
fi
cd "${ROOT}/cosmos_framework"
exec python -m cosmos_framework.data.generator.action.stats_fit "${ARGS[@]}" "$@"
