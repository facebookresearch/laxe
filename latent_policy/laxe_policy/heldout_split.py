# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The deterministic episode hold-out: which DROID episodes are kept out of training.

An episode is held out when `sha256(f"{seed}|{name}|{episode}")`, read as a uniform value in
[0, 1), is below `fraction`. `name` is the dataset name the manifest records (`droid`), and
`seed` is `data.params.heldout.seed`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MODES = ("train", "off")


def _plain(x: Any) -> Any:
    """An OmegaConf node (or anything mapping-like) as plain python, recursively."""
    try:
        from omegaconf import OmegaConf  # noqa: PLC0415

        if OmegaConf.is_config(x):
            return OmegaConf.to_container(x, resolve=True)
    except ImportError:
        pass
    if hasattr(x, "items"):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def heldout_u(seed: str, name: str, episode: int) -> float:
    """`sha256(f"{seed}|{name}|{episode}")` as a uniform value in [0, 1)."""
    digest = hashlib.sha256(f"{seed}|{name}|{int(episode)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def is_heldout(seed: str, name: str, episode: int, fraction: float) -> bool:
    return heldout_u(seed, name, episode) < float(fraction)


def latents_dataset_name(manifest: Any, latents_dir: str | None = None) -> str:
    """The dataset name the hold-out is keyed on: the manifest's `dataset`."""
    ds = getattr(manifest, "dataset", None)
    if not ds:
        raise ValueError(
            f"{latents_dir}: the manifest records no `dataset`, so the hold-out cannot key "
            "its episodes."
        )
    return str(ds)


@dataclass(frozen=True)
class HeldoutConfig:
    fraction: float
    seed: str
    mode: str
    write_keys_to: str | None

    @classmethod
    def from_params(cls, raw: Any) -> "HeldoutConfig | None":
        """`data.params.heldout` -> a validated config, or None when absent or `mode: off`."""
        if raw is None:
            return None
        d = _plain(raw)
        if not isinstance(d, dict):
            raise ValueError(f"data.params.heldout must be a mapping, got {raw!r}")
        mode = str(d.get("mode", "train"))
        if mode not in MODES:
            raise ValueError(
                f"data.params.heldout.mode={mode!r}; expected one of {MODES}"
            )
        if mode == "off":
            return None
        frac = float(d.get("fraction", 0.0))
        if not 0.0 < frac < 1.0:
            raise ValueError(
                f"data.params.heldout.fraction={frac} must be in (0, 1); use mode: off to disable"
            )
        seed = d.get("seed")
        if seed is None or str(seed) == "":
            raise ValueError("data.params.heldout.seed is empty")
        out = d.get("write_keys_to")
        return cls(
            fraction=frac,
            seed=str(seed),
            mode=mode,
            write_keys_to=None if out in (None, "") else str(out),
        )


@dataclass
class HeldoutSplit:
    """Applies one `HeldoutConfig` to the training dataset and remembers what it held out."""

    cfg: HeldoutConfig
    parts: list[dict[str, Any]] = field(default_factory=list)
    keys: list[tuple[str, int, int]] = field(default_factory=list)

    def apply(self, inner: Any, name: str, tag: str = "") -> dict[str, Any]:
        """Drop the held-out episodes' windows from `inner` in place; returns a summary."""
        windows = inner.windows
        ep = np.asarray(windows.column("episode"), dtype=np.int64)
        st = np.asarray(windows.column("start"), dtype=np.int64)
        eps = np.unique(ep).tolist()
        held = {e for e in eps if is_heldout(self.cfg.seed, name, e, self.cfg.fraction)}
        in_held = np.isin(ep, np.asarray(sorted(held), dtype=np.int64))
        h_ep, h_st = ep[in_held], st[in_held]
        order = np.lexsort((h_st, h_ep))
        keys = list(zip(h_ep[order].tolist(), h_st[order].tolist()))
        n0 = len(windows)
        dropped = inner.keep_window_mask(~in_held)
        if len(inner.windows) == 0:
            raise ValueError(
                f"{tag} {name}: the episode hold-out (fraction {self.cfg.fraction}, seed "
                f"{self.cfg.seed!r}) removed all {n0} windows ({len(eps)} episodes). Lower the "
                "fraction."
            )
        receipt = {
            "name": name,
            "part": tag,
            "mode": self.cfg.mode,
            "fraction": self.cfg.fraction,
            "seed": self.cfg.seed,
            "identity": "episode",
            "episodes_total": len(eps),
            "episodes_heldout": len(held),
            "windows_before": n0,
            "windows_heldout": len(keys),
            "windows_after": len(inner.windows),
            "windows_dropped": int(dropped),
        }
        self.parts.append(receipt)
        self.keys.extend((name, e, s) for e, s in keys)
        return receipt

    def payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "rule": "sha256(f'{seed}|{name}|{episode}')[:8] big-endian / 2**64 < fraction",
            "identity": {},
            "seed": self.cfg.seed,
            "fraction": self.cfg.fraction,
            "mode": self.cfg.mode,
            "parts": list(self.parts),
            "keys": [[n, int(e), int(s)] for n, e, s in self.keys],
        }

    def write(self, path: str | None = None) -> str | None:
        """Write the held-out `(name, episode, start)` keys as JSON, atomically, on rank 0."""
        dst = path or self.cfg.write_keys_to
        if not dst:
            return None
        if int(os.environ.get("RANK", "0") or 0) != 0:
            return dst
        os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(dst)) or ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w") as fh:
            json.dump(self.payload(), fh)
        os.replace(tmp, dst)
        return dst
