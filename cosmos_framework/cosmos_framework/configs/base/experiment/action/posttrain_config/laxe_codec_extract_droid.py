# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``laxe_codec_extract_droid``: the codec recipe reduced to DROID, for latent extraction.

The codec recipe (``laxe_codec``) built for DROID alone, with every per-sample draw of the encoder
input made constant (every camera at every instant, no single-camera windows), so that
each window maps to exactly one latent. ``laxe_policy.extract_latents`` composes it to compute the
latents the policy trains on, and the policy data module composes it to read the same windows.
"""

from __future__ import annotations

import copy

from cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec import (
    build_codec_experiment,
)
from hydra.core.config_store import ConfigStore

cs = ConfigStore.instance()

EXPERIMENT_NAME = "laxe_codec_extract_droid"
MEMBER = "droid"

# The encoder-input draws, each collapsed to a constant.
CONSTANT_DRAWS: dict[str, object] = {
    "p_drop_mid_frames": 0.0,
    "p_drop_aux_views": 0.0,
    "null_rate": 0.0,
    "per_view_keep_all": True,
}


def _pinned(latent_action: object) -> dict:
    """A new latent-action dict with the constant draws."""
    out = dict(latent_action)
    out.update(CONSTANT_DRAWS)
    return out


def build_extract_experiment() -> dict:
    """The DROID-only codec recipe with constant encoder inputs and all cameras on every window."""
    exp = copy.deepcopy(build_codec_experiment((MEMBER,), {MEMBER: 1}))
    datasets = exp["dataloader_train"]["dataloader"]["datasets"]
    (key,) = datasets
    exp["model"]["config"]["latent_action"] = _pinned(
        exp["model"]["config"]["latent_action"]
    )
    node = datasets[key]["dataset"]
    node["latent_action"] = _pinned(node["latent_action"])
    kwargs = dict(node.get("dataset_kwargs") or {})
    kwargs["p_single_view"] = 0.0
    node["dataset_kwargs"] = kwargs
    exp["dataloader_train"]["dataset_name"] = f"action_{key}"
    exp["job"]["name"] = EXPERIMENT_NAME
    return exp


laxe_codec_extract_droid = build_extract_experiment()

cs.store(
    group="experiment",
    package="_global_",
    name=EXPERIMENT_NAME,
    node=laxe_codec_extract_droid,
)
