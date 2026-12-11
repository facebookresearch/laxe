# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One composite layout for an ARBITRARY subset of camera views, shared by every dataset."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_SALT_VIEW = 0x71E51F

VIEW_POLICIES: tuple[str, ...] = (
    "all",
    "single_or_all",
    "single_core_or_all",
    "uniform_cardinality",
)


def choose_view_subset(
    policy: str,
    n_cams: int,
    *,
    episode_idx: int,
    start: int,
    epoch: int = 0,
    p_single: float = 0.5,
) -> tuple[bool, ...]:
    """Which cameras THIS sample uses."""
    if policy not in VIEW_POLICIES:
        raise ValueError(f"view_policy must be one of {VIEW_POLICIES}, got {policy!r}")
    if n_cams < 1:
        raise ValueError(f"n_cams must be >= 1, got {n_cams}")
    if policy == "all" or n_cams == 1:
        return tuple([True] * n_cams)
    rng = random.Random(
        (int(episode_idx), int(start), int(epoch), _SALT_VIEW).__hash__()
    )
    if policy == "single_or_all":
        if rng.random() >= float(p_single):
            return tuple([True] * n_cams)
        pick = rng.randrange(n_cams)
        return tuple(i == pick for i in range(n_cams))
    if policy == "single_core_or_all":
        if rng.random() >= float(p_single):
            return tuple([True] * n_cams)
        return tuple(i == 0 for i in range(n_cams))
    chosen = set(rng.sample(range(n_cams), rng.choice(range(1, n_cams + 1))))
    return tuple(i in chosen for i in range(n_cams))


_VAE_ALIGN = 16

CANONICAL_ASPECTS: tuple[float, ...] = (16 / 9, 4 / 3, 1.0)

ASPECT_LABEL: dict[str, float] = {"4:3": 4 / 3, "16:9": 16 / 9, "1:1": 1.0}

CORE_H: int = 288

PANEL_HW: dict[str, tuple[int, int]] = {
    "4:3": (288, 384),
    "16:9": (288, 512),
    "1:1": (288, 288),
}

TILED_LAYOUTS: dict[tuple[str, str, int], tuple[tuple[int, int], ...]] = {
    ("1:1", "1:1", 2): ((432, 288), (288, 288), (144, 144)),
    ("1:1", "1:1", 1): ((576, 288), (288, 288), (288, 288)),
    ("16:9", "4:3", 2): ((480, 512), (288, 512), (192, 256)),
    ("4:3", "4:3", 2): ((432, 384), (288, 384), (144, 192)),
    ("16:9", "16:9", 2): ((432, 512), (288, 512), (144, 256)),
    ("16:9", "4:3", 1): ((672, 512), (288, 512), (384, 512)),
    ("4:3", "4:3", 1): ((576, 384), (288, 384), (288, 384)),
}


def label_for(aspect: float) -> str:
    """``"4:3"`` / ``"16:9"`` for a snapped aspect."""
    for name, value in ASPECT_LABEL.items():
        if abs(aspect - value) < 1e-6:
            return name
    raise ValueError(
        f"aspect {aspect:g} is not one of {sorted(ASPECT_LABEL)}. Snap it with `snap_aspect` "
        "first, or add a row to PANEL_HW and TILED_LAYOUTS for it."
    )


@dataclass(frozen=True)
class ViewLayout:
    """Everything three separate consumers need to know about ONE sample's geometry."""

    panel_hw: tuple[int, int]
    tile_hw: tuple[int, int] | None
    n_aux: int

    @property
    def composite_hw(self) -> tuple[int, int]:
        """What the DECODER emits."""
        if not self.n_aux or self.tile_hw is None:
            return self.panel_hw
        return (self.panel_hw[0] + self.tile_hw[0], self.panel_hw[1])

    @property
    def core_tokens(self) -> int:
        """What the PROMPT reserves for the full-size view."""
        return _grid_tokens(view_target_dims(self.panel_hw, 1, 1, 0))

    @property
    def aux_tokens(self) -> int:
        """What the PROMPT reserves for one tiled view."""
        if not self.n_aux or self.tile_hw is None:
            return self.core_tokens
        return _grid_tokens(view_target_dims(self.tile_hw, 1, 1, 0))


def _grid_tokens(hw: tuple[int, int]) -> int:
    return (int(hw[0]) // 32) * (int(hw[1]) // 32)


def view_layout(
    core_aspect: float,
    aux_aspect: float | None,
    n_aux: int,
) -> ViewLayout:
    """The one description of a sample's geometry, from the pinned table."""
    panel, tile = render_sizes(core_aspect, aux_aspect, n_aux)
    return ViewLayout(panel_hw=panel, tile_hw=tile, n_aux=int(max(0, n_aux)))


def render_sizes(
    core_aspect: float, aux_aspect: float | None, n_aux: int
) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """``(panel_hw, tile_hw)`` from the pinned table."""
    core = label_for(core_aspect)
    if n_aux <= 0:
        return PANEL_HW[core], None
    key = (core, label_for(aux_aspect), int(n_aux))
    if key not in TILED_LAYOUTS:
        raise ValueError(
            f"no pinned layout for {key}. The measured corpus needs only "
            f"{sorted(TILED_LAYOUTS)}; a new one must be added to the table with its composite "
            "re-derived and the 16px grid re-checked, not computed on the fly."
        )
    _composite, panel, tile = TILED_LAYOUTS[key]
    return panel, tile


def feature_hw(shape: list[int] | tuple[int, ...]) -> tuple[int, int]:
    """``(H, W)`` from a LeRobot ``info.json`` feature shape, channels-first OR channels-last."""
    s = list(shape)
    if len(s) < 2:
        raise ValueError(f"not an image feature shape: {shape!r}")
    if len(s) == 3 and s[0] == 3:
        return int(s[1]), int(s[2])
    return int(s[0]), int(s[1])


def snap_aspect(h: int, w: int, tol: float = 0.02) -> float:
    """The canonical aspect a camera belongs to, as width/height."""
    ratio = w / h
    best = min(CANONICAL_ASPECTS, key=lambda a: abs(ratio - a))
    if abs(ratio - best) / best > tol:
        raise ValueError(
            f"camera {h}x{w} has aspect {ratio:.4f}, which is not within {tol:.0%} of any of "
            f"{[f'{a:.4f}' for a in CANONICAL_ASPECTS]}. Add a layout row for it rather than "
            "snapping it to the nearest."
        )
    return best


def aspect_of_cameras(
    info: dict, keys: list[str] | tuple[str, ...], *, where: str = ""
) -> float:
    """The one canonical aspect shared by ``keys`` in this repo's ``info.json``."""
    feats = info.get("features", {})
    seen: dict[float, list[str]] = {}
    for key in keys:
        f = feats.get(key)
        if f is None or "shape" not in f:
            raise ValueError(f"{where}: info.json declares no shape for camera {key!r}")
        h, w = feature_hw(f["shape"])
        seen.setdefault(snap_aspect(h, w), []).append(f"{key}={h}x{w}")
    if len(seen) != 1:
        raise ValueError(
            f"{where}: these cameras do not share one aspect -- {seen}. A tiled row has ONE tile "
            "shape, so two aspects in one row cannot both be exact."
        )
    return next(iter(seen))


def tile_widths(total: int, k: int) -> list[int]:
    """``k`` widths summing EXACTLY to ``total``, differing by at most 1 px."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    base, rem = divmod(total, k)
    if base <= 0:
        raise ValueError(
            f"cannot tile {k} views across {total} px -- each would be under 1 px wide"
        )
    return [base + (1 if i < rem else 0) for i in range(k)]


def aux_row_height(core_h: int, core_w: int, k: int, aux_aspect: float | None) -> int:
    """How tall the auxiliary row is."""
    if aux_aspect is None:
        return core_h // k
    if not (aux_aspect > 0):
        raise ValueError(
            f"aux_aspect must be positive width/height, got {aux_aspect!r}"
        )
    if core_w % k:
        raise ValueError(
            f"a {core_w}px core does not split into {k} equal tiles ({core_w} % {k} = "
            f"{core_w % k}), so `tile_widths` emits widths differing by 1px and no single row "
            f"height gives every tile the aspect {aux_aspect:g}. Pick a core width divisible by k."
        )
    tile_w = core_w / k
    exact = tile_w / aux_aspect
    row_h = int(round(exact))
    if abs(exact - row_h) > 1e-6:
        raise ValueError(
            f"a {k}-tile row {tile_w:g}px wide at aspect {aux_aspect:g} needs a height of "
            f"{exact:g}px, which is not an integer. Pick a core width divisible by k whose tile "
            "width divides by the aspect -- e.g. 512 with k=2 for 4:3 (192) or 16:9 (144)."
        )
    if (core_h + row_h) % _VAE_ALIGN:
        raise ValueError(
            f"core {core_h}px + aux row {row_h}px = {core_h + row_h}px, which is not a multiple of "
            f"{_VAE_ALIGN}. The composite goes to the VAE at this size, which must be a multiple "
            f"of {_VAE_ALIGN}."
        )
    return row_h


def composite_views(
    core: torch.Tensor, aux: list[torch.Tensor], *, aux_aspect: float | None = None
) -> torch.Tensor:
    """``[T,C,H,W]`` core plus ``k`` auxiliaries -> ``[T,C,H + row_h,W]``."""
    if core.ndim != 4:
        raise ValueError(f"core must be [T,C,H,W], got {tuple(core.shape)}")
    if not aux:
        return core
    t, c, h, w = core.shape
    k = len(aux)
    row_h = aux_row_height(h, w, k, aux_aspect)
    if row_h < 1:
        raise ValueError(
            f"core is {h} px tall and there are {k} auxiliaries, so the tiled row would be "
            "under 1 px. Use fewer auxiliaries or a taller core."
        )
    widths = tile_widths(w, k)
    scaled = [
        F.interpolate(a, size=(row_h, wi), mode="bilinear", align_corners=False)
        for a, wi in zip(aux, widths)
    ]
    bottom = torch.cat(scaled, dim=-1)
    if bottom.shape[-1] != w:
        raise AssertionError(
            f"tiled row is {bottom.shape[-1]} px wide against a {w} px core -- tile_widths is wrong"
        )
    out = torch.cat([core, bottom], dim=-2)
    if out.shape[:2] != (t, c):
        raise AssertionError("composite changed batch or channel count")
    return out


def composite_shape(
    h: int, w: int, k: int, *, aux_aspect: float | None = None
) -> tuple[int, int]:
    """The `(H, W)` `composite_views` will return, without building it."""
    if k <= 0:
        return (h, w)
    return (h + aux_row_height(h, w, k, aux_aspect), w)


__all__ = [
    "ASPECT_LABEL",
    "ViewLayout",
    "view_layout",
    "aspect_of_cameras",
    "CORE_H",
    "label_for",
    "PANEL_HW",
    "render_sizes",
    "TILED_LAYOUTS",
    "aux_row_height",
    "CANONICAL_ASPECTS",
    "composite_shape",
    "composite_views",
    "feature_hw",
    "snap_aspect",
    "tile_widths",
]


_MERGED_PATCH = 32


def view_target_dims(
    native_hw: tuple[int, int], n_kept: int, n_cams: int, view_index: int
) -> tuple[int, int]:
    """Exact ``(H, W)`` the encoder should see for one view: the decoder's tile, ceil'd to the grid."""
    h, w = native_hw
    if n_kept not in (1, n_cams):
        raise ValueError(
            f"view_target_dims: n_kept={n_kept} with n_cams={n_cams}. Only a SINGLE camera or ALL "
            "of them are supported -- a strict subset has no canonical decoder tiling, so a size "
            "for it would be invented. Use view_policy='single_or_all'."
        )
    if n_kept == 1 or view_index == 0:
        th, tw = h, w
    else:
        k = n_kept - 1
        th, tw = h // k, w // k
    f = _MERGED_PATCH
    return (max(f, -(-th // f) * f), max(f, -(-tw // f) * f))


def view_tile_dims(
    native_hw: tuple[int, int], n_kept: int, n_cams: int, view_index: int
) -> tuple[int, int]:
    """The decoder's exact tile for one view -- what :func:`view_target_dims` rounds up from."""
    h, w = native_hw
    if n_kept not in (1, n_cams):
        raise ValueError(
            f"view_tile_dims: n_kept={n_kept} with n_cams={n_cams}; only 1 or all are supported."
        )
    if n_kept == 1 or view_index == 0:
        return h, w
    k = n_kept - 1
    return h // k, w // k


def fit_view_to_target(
    frame: torch.Tensor, tile_hw: tuple[int, int], target_hw: tuple[int, int]
) -> torch.Tensor:
    """``[C,H,W]`` -> ``[C,*target_hw]``: uniform resize to the decoder's tile, then centre-pad."""
    if frame.ndim != 3:
        raise ValueError(f"frame must be [C,H,W], got {tuple(frame.shape)}")
    th, tw = tile_hw
    gh, gw = target_hw
    if gh < th or gw < tw:
        raise ValueError(
            f"target {target_hw} is smaller than the decoder tile {tile_hw}; the encoder would "
            "see less than the decoder must draw."
        )
    out = frame
    if (int(frame.shape[-2]), int(frame.shape[-1])) != (th, tw):
        out = F.interpolate(
            frame.unsqueeze(0).float(),
            size=(th, tw),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        if frame.dtype == torch.uint8:
            out = out.round().clamp(0, 255).to(torch.uint8)
    if (th, tw) == (gh, gw):
        return out
    canvas = torch.zeros((out.shape[0], gh, gw), dtype=out.dtype)
    canvas[:, :th, :tw] = out
    return canvas
