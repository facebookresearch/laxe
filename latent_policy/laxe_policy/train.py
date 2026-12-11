# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train the latent policy with XR-1's trainer and the `laxe_policy_droid` Hydra config.

    torchrun --nnodes=N --nproc-per-node=G ... -m laxe_policy.train \\
        data.params.latents_dir=... data.params.processor_dir=... \\
        model.params.pretrained=.../model_states.pt trainer.default_root_dir=... [OVERRIDES]

Every argument is a Hydra override of `configs/laxe_policy_droid.yaml`. Checkpoints, `config.yaml`
and the TensorBoard and wandb logs land in
`<trainer.default_root_dir>/project_<trainer.project>/<trainer.exp_name>/`.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Callable

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_PARENT = os.path.dirname(_HERE)

XR1_DIR = os.environ.get("XR1_DIR") or os.path.join(
    os.path.dirname(_PACKAGE_PARENT), "xr1", "xr1"
)
CONFIG_DIR = os.path.join(_HERE, "configs")
CONFIG_NAME = "laxe_policy_droid"

# Measured tokens per DROID sample of the policy prompt: three camera videos, the instruction, the
# `<state>` rows and the answer block.
MEASURED_DROID_TOKENS_PER_SAMPLE = 997


def load_trainer_main() -> Callable[[Any], None]:
    """Return XR-1's `tools/train.py:main` without its `@hydra.main` decorator."""
    train_py = os.path.join(XR1_DIR, "tools", "train.py")
    if not os.path.isfile(train_py):
        raise FileNotFoundError(
            f"XR-1 trainer not found at {train_py}; set XR1_DIR to the XR-1 source root "
            "(`xr1/xr1` of this repository)."
        )
    spec = importlib.util.spec_from_file_location("xr1_tools_train", train_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not build an import spec for {train_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    add_tensorboard(module)

    decorated = getattr(module, "main", None)
    if decorated is None:
        raise AttributeError(f"{train_py} defines no `main`")
    inner = getattr(decorated, "__wrapped__", None)
    if inner is None:
        raise AttributeError(
            "XR-1's tools/train.py:main is not `@hydra.main`-decorated; this entry point "
            "composes the config itself and calls the undecorated function."
        )
    return inner


def _flatten_cfg(cfg: Any, prefix: str = "", out: dict | None = None) -> dict:
    """Nested config -> flat `{dotted.key: scalar}`, for TensorBoard's hparams plugin."""
    out = {} if out is None else out
    try:
        items = cfg.items()
    except Exception:  # noqa: BLE001 - not a mapping; the caller records it as a leaf
        items = None
    if items is None:
        out[prefix.rstrip(".") or "cfg"] = (
            cfg if isinstance(cfg, (str, int, float, bool)) else str(cfg)[:240]
        )
        return out
    for k, v in items:
        key = f"{prefix}{k}"
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = "" if v is None else v
        elif hasattr(v, "items"):
            _flatten_cfg(v, f"{key}.", out)
        else:
            out[key] = str(v)[:240]
    return out


def _make_logging_nonfatal(tb: Any) -> None:
    """Let a TensorBoard write error (e.g. a full disk) warn instead of ending the run."""
    for _name in ("log_metrics", "log_hyperparams", "save", "finalize"):
        _orig = getattr(tb, _name, None)
        if _orig is None:
            continue

        def _guarded(
            *a: Any, __orig: Any = _orig, __name: str = _name, **k: Any
        ) -> Any:
            try:
                return __orig(*a, **k)
            except (OSError, ValueError) as exc:  # noqa: PERF203
                _cause = exc if isinstance(exc, OSError) else exc.__cause__
                if not isinstance(_cause, OSError):
                    raise
                print(
                    f"[train] warning: tensorboard {__name} failed "
                    f"({exc.__class__.__name__}: {exc}); continuing, wandb still receives the "
                    "metrics.",
                    flush=True,
                )
                return None

        try:
            setattr(tb, _name, _guarded)
        except AttributeError:
            continue


def add_tensorboard(train_module: Any) -> None:
    """Wrap XR-1's `prepare`: wandb logs into the run directory, and a TensorBoard logger is added."""
    orig_prepare = train_module.prepare

    def prepare_with_tb(cfg: Any) -> Any:
        project = str(cfg.trainer.project)
        exp_name = str(cfg.trainer.exp_name)

        cfg, datamodule, model, logger = orig_prepare(cfg)
        root = str(cfg.trainer.default_root_dir)

        try:
            from lightning.pytorch.loggers import WandbLogger

            for i, lg in enumerate(list(logger)):
                if isinstance(lg, WandbLogger):
                    logger[i] = WandbLogger(
                        project=project, name=exp_name, save_dir=root, config=cfg
                    )
                    break
        except Exception as exc:  # noqa: BLE001
            print(
                f"[train] warning: wandb logs stay in the working directory "
                f"({type(exc).__name__}: {exc})",
                flush=True,
            )

        try:
            from lightning.pytorch.loggers import TensorBoardLogger

            tb = TensorBoardLogger(save_dir=root, name="tb", version="")
            _make_logging_nonfatal(tb)
            logger.append(tb)
            print(f"[train] tensorboard -> {root}/tb", flush=True)
            try:
                tb.log_hyperparams(_flatten_cfg(cfg))
            except Exception as exc:  # noqa: BLE001 - hyperparameters are not worth a run
                print(
                    f"[train] warning: tensorboard hparams not written "
                    f"({type(exc).__name__}: {exc})",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[train] warning: TensorBoard logger not attached ({type(exc).__name__}: "
                f"{exc}); metrics reach wandb only.",
                flush=True,
            )
        return cfg, datamodule, model, logger

    train_module.prepare = prepare_with_tb


def register_latent_components() -> None:
    """Import the modules that register `LatentDataModule`, `LaxePolicy` and `LatentPolicyRunner`."""
    if _PACKAGE_PARENT not in sys.path:
        sys.path.insert(0, _PACKAGE_PARENT)

    from laxe_policy import datamodule as _datamodule, runner as _runner  # noqa: F401


def assert_token_cap_fits_batch(cfg: Any) -> None:
    """`data.params.max_length` must hold a full batch, or packing drops windows every step."""
    try:
        cap = int(cfg.data.params.get("max_length", 13000))
        batch = int(cfg.data.params.get("batch_size", 24))
    except Exception:
        return
    need = batch * MEASURED_DROID_TOKENS_PER_SAMPLE
    if cap < need:
        raise ValueError(
            f"data.params.max_length={cap} is below batch_size={batch} x "
            f"{MEASURED_DROID_TOKENS_PER_SAMPLE} tokens/sample = {need}: only "
            f"{cap // MEASURED_DROID_TOKENS_PER_SAMPLE} of {batch} windows would fit in each "
            f"packed batch, and the longest-instruction windows would be dropped first. Set "
            f"data.params.max_length to at least {need}."
        )


def main() -> None:
    os.environ.setdefault("WANDB_MODE", "offline")
    if _PACKAGE_PARENT not in sys.path:
        sys.path.insert(0, _PACKAGE_PARENT)
    from hydra import compose, initialize_config_dir
    from laxe_policy import latent_tokens

    # XR-1 sizes its `<z_k>` table from this variable when it is imported below.
    latent_tokens.export_to_environment()

    overrides = list(sys.argv[1:])
    print(f"[train] config {CONFIG_DIR}/{CONFIG_NAME}.yaml", flush=True)
    print(f"[train] overrides={overrides}", flush=True)

    trainer_main = load_trainer_main()
    register_latent_components()

    os.makedirs(os.path.join(XR1_DIR, "assets"), exist_ok=True)
    os.chdir(XR1_DIR)

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)
    assert_token_cap_fits_batch(cfg)
    trainer_main(cfg)


if __name__ == "__main__":
    main()
