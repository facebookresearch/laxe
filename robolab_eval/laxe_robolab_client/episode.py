# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from NVIDIA RoboLab (https://github.com/NVlabs/RoboLab),
# robolab/eval/episode.py (run_episode) at commit 7d45d74904eade3b578a8eb1f2f9f89bc3d40326
# (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.), licensed under the
# Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
"""Chunked closed-loop episode: query 16 actions per env, execute them, observe every step."""

from __future__ import annotations

import logging
import time

from robolab.core.logging.results import get_all_env_subtask_infos

logger: logging.Logger = logging.getLogger(__name__)


def run_policy_episode(
    env, env_cfg, episode, client, *, headless=False, save_videos=True, video_mode="all"
):
    """Drop-in replacement for ``robolab.eval.episode.run_episode`` (videos are not written)."""
    obs, _ = env.reset()
    obs, _ = env.reset()
    client.begin_episode(obs)
    max_steps = env.max_episode_length
    exec_steps = int(client.exec_steps)
    instruction = env_cfg.instruction

    if env.recorder_manager is not None and hasattr(
        env.recorder_manager, "set_hdf5_file"
    ):
        env.recorder_manager.set_hdf5_file(f"run_{episode}.hdf5")
        for env_id in range(env.num_envs):
            env.recorder_manager.set_episode_index(env_id, env_ids=[env_id])

    subtask_status: list = []
    steps = chunks = 0
    t_policy = t_env = 0.0
    try:
        client.observe(obs)
        while steps < max_steps and not env.all_terminated:
            t0 = time.perf_counter()
            chunk = client.action_chunk(
                obs, instruction, active_ids=env.active_env_ids
            ).to(env.device)
            t_policy += time.perf_counter() - t0
            chunks += 1
            for t in range(exec_steps):
                if steps >= max_steps or env.all_terminated:
                    break
                t0 = time.perf_counter()
                obs, _, _, _, _ = env.step(chunk[t])
                t_env += time.perf_counter() - t0
                client.note_executed(chunk[t])
                client.observe(obs)
                subtask_status.append(get_all_env_subtask_infos(env))
                steps += 1
    finally:
        client.reset()
    timing = {
        "steps": steps,
        "chunks": chunks,
        "exec_steps": exec_steps,
        "policy_s": round(t_policy, 3),
        "env_step_s": round(t_env, 3),
    }
    logger.info("episode %s: %s", episode, timing)
    return env.get_env_results(), subtask_status, timing
