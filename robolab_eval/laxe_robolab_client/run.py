# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluate the latent policy on RoboLab tasks (joint-position DROID envs, wrist + 2 shoulder cameras).

Start the policy server first (``scripts/serve_policy.sh``), then from the RoboLab checkout
(results go to RoboLab's ``output/<output-folder-name>/episode_results.jsonl``)::

    python -m laxe_robolab_client.run --task AnimalsInBinTask --num-envs 10 --headless \\
        --instruction-type default --output-folder-name my_eval --policy-port 8001
"""

import argparse

import cv2  # noqa: F401  (must be imported before isaaclab)
from isaaclab.app import AppLauncher

POLICY = "laxe"

parser = argparse.ArgumentParser(
    description="RoboLab evaluation of the LAXE latent policy."
)
parser.add_argument("--policy-host", default="127.0.0.1")
parser.add_argument("--policy-port", type=int, default=8001)
parser.add_argument("--ready-timeout-s", type=float, default=2400.0)

from robolab.eval.runner import add_common_eval_args, run_evaluation  # noqa: E402

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa: E402
import robolab.eval.episode as robolab_episode  # noqa: E402
from laxe_robolab_client.client import LaxePolicyClient  # noqa: E402
from laxe_robolab_client.episode import run_policy_episode  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import (  # noqa: E402
    auto_register_droid_envs,
)
from robolab.registrations.droid.camera_presets import (  # noqa: E402
    WRIST_LEFT_RIGHT_HEAD,
)

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = bool(args_cli.enable_subtask)
auto_register_droid_envs(task=args_cli.task, cameras=WRIST_LEFT_RIGHT_HEAD)
# RoboLab's runner imports `run_episode` from this module when it starts; use the chunked loop.
robolab_episode.run_episode = run_policy_episode


def make_client(args: argparse.Namespace) -> LaxePolicyClient:
    return LaxePolicyClient(args.policy_host, args.policy_port, args.ready_timeout_s)


def main() -> None:
    clients: list[LaxePolicyClient] = []

    def _make_tracked_client(args: argparse.Namespace) -> LaxePolicyClient:
        # Close any earlier task's client before opening a new connection: the policy server
        # services one TCP connection at a time.
        for prev in clients:
            try:
                prev.close()
            except OSError:
                pass
        clients.clear()
        client = make_client(args)
        clients.append(client)
        return client

    try:
        run_evaluation(args_cli, policy=POLICY, client_factory=_make_tracked_client)
    finally:
        try:
            for client in clients:
                try:
                    client.close()
                except OSError:
                    pass
            clients.clear()
        finally:
            simulation_app.close()


if __name__ == "__main__":
    main()
