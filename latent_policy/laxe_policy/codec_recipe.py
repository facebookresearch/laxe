# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compose the LAXE codec recipe with deterministic encoder-input pins.

Both latent extraction (``laxe_policy.extract_latents``) and the policy data module
(``laxe_policy.datamodule``) build the dataset through this function, so the policy reads exactly
the windows the latents were computed over. The pins make the encoder input deterministic:
every camera at every instant, no single-view draw, no CFG-null draw.
"""

from __future__ import annotations

from typing import Any

DEFAULT_DATASET_KEY = "droid_aligned"

# Encoder inputs: every camera at every instant, no CFG-null draw.
_EXPECT_LATENT_ACTION = {
    "p_drop_mid_frames": 0.0,
    "p_drop_aux_views": 0.0,
    "null_rate": 0.0,
    "per_view_drop": True,
    "per_view_keep_all": True,
}
P_SINGLE_VIEW = 0.0


def pinned_overrides(dataset_key: str) -> list[str]:
    ds = f"dataloader_train.dataloader.datasets.{dataset_key}.dataset"
    return [
        f"{ds}.cfg_dropout_rate=0.0",
        "model.config.latent_action.p_drop_mid_frames=0.0",
        "model.config.latent_action.p_drop_aux_views=0.0",
        "model.config.latent_action.null_rate=0.0",
        "model.config.latent_action.per_view_drop=true",
        "model.config.latent_action.per_view_keep_all=true",
    ]


def _read_dotted(node: Any, path: str, default: Any = None) -> Any:
    cur = node
    for part in path.split("."):
        if cur is None or part not in cur:
            return default
        cur = cur[part]
    return cur


def _p_single_view_path(node: Any) -> str | None:
    if node is None:
        return None
    if "p_single_view" in node:
        return "p_single_view"
    kwargs = node.get("dataset_kwargs")
    if kwargs is not None and "p_single_view" in kwargs:
        return "dataset_kwargs.p_single_view"
    return None


def dataset_option(node: Any, key: str, default: Any = None) -> Any:
    if key in node:
        return node[key]
    return (node.get("dataset_kwargs") or {}).get(key, default)


def dataset_root(ds_cfg: Any, leaf: Any) -> str | None:
    root = ds_cfg.get("root") if hasattr(ds_cfg, "get") else None
    if root is None:
        root = getattr(leaf, "root", None) or getattr(leaf, "_root", None)
    return None if root is None else str(root)


def compose_with_pins(
    experiment: str, extra: list[str], dataset_key: str = DEFAULT_DATASET_KEY
) -> tuple[Any, Any, Any, list[str]]:
    """The resolved recipe with the encoder-input pins applied and verified."""
    from cosmos_framework.configs.base.config import make_config
    from cosmos_framework.utils.config_helper import override

    pins = pinned_overrides(dataset_key)
    probe = override(make_config(), ["--", f"experiment={experiment}", *pins, *extra])
    datasets = probe.dataloader_train.dataloader.datasets
    if dataset_key not in datasets:
        raise SystemExit(
            f"{experiment} has no dataset node {dataset_key!r}; it has {sorted(datasets)}"
        )
    psv_path = _p_single_view_path(datasets[dataset_key]["dataset"])
    if psv_path is not None:
        pins.append(
            f"dataloader_train.dataloader.datasets.{dataset_key}.dataset.{psv_path}={P_SINGLE_VIEW}"
        )
    cfg = override(make_config(), ["--", f"experiment={experiment}", *pins, *extra])
    ds_cfg = cfg.dataloader_train.dataloader.datasets[dataset_key]["dataset"]
    latent_cfg = cfg.model.config.latent_action

    # The pins may only switch draws off; the prompt structure must be the recipe's own.
    native = override(
        make_config(),
        ["--", f"experiment={experiment}"]
        + [
            o
            for o in pins + list(extra)
            if "per_view_drop" not in o and "p_single_view" not in o
        ],
    )
    if (
        bool(native.model.config.latent_action.get("per_view_drop", False))
        != _EXPECT_LATENT_ACTION["per_view_drop"]
    ):
        raise SystemExit(
            f"{experiment} does not use per-view encoder channels (per_view_drop)"
        )
    if psv_path is not None:
        native_node = native.dataloader_train.dataloader.datasets[dataset_key][
            "dataset"
        ]
        if (
            abs(float(_read_dotted(native_node, psv_path, -1.0)) - P_SINGLE_VIEW)
            > 1e-12
        ):
            raise SystemExit(
                f"{experiment} draws single-camera windows (p_single_view > 0)"
            )

    ds_latent = ds_cfg.get("latent_action")
    if ds_latent is None:
        raise SystemExit("the dataset node carries no `latent_action`")
    for key, want in _EXPECT_LATENT_ACTION.items():
        for where, node in (("model", latent_cfg), ("dataset", ds_latent)):
            got = float(node.get(key, -1.0))
            if abs(got - float(want)) > 1e-12:
                raise SystemExit(
                    f"{where} latent_action.{key} resolved to {got}, expected {want}"
                )
    if abs(float(ds_cfg.get("cfg_dropout_rate", -1.0))) > 1e-12:
        raise SystemExit("cfg_dropout_rate did not resolve to 0.0")
    if int(latent_cfg.get("num_mid_frames", 0)) <= 0:
        raise SystemExit(
            "num_mid_frames is 0, but the codec's encoder prompt includes intermediate frames"
        )
    if (
        psv_path is not None
        and abs(float(_read_dotted(ds_cfg, psv_path, -1.0)) - P_SINGLE_VIEW) > 1e-12
    ):
        raise SystemExit("the dataset's p_single_view did not resolve to 0.0")
    return cfg, ds_cfg, latent_cfg, pins


def compose(
    experiment: str, extra: list[str], dataset_key: str = DEFAULT_DATASET_KEY
) -> tuple[Any, Any, Any]:
    """``(cfg, dataset_cfg, latent_action_cfg)`` of the pinned recipe."""
    cfg, ds_cfg, latent_cfg, _ = compose_with_pins(experiment, extra, dataset_key)
    return cfg, ds_cfg, latent_cfg
