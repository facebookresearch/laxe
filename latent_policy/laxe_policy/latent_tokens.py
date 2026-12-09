# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""K, the number of latent tokens per window (`<z_k>` readout rows), and their token ids.

The XR-1 backbone sizes its `<z_k>` embedding table from `XR1_NUM_LATENT_TOKENS` when it is
imported. This module reads the same variable so that the prompt, the readout and the embedding
table agree.
"""

from __future__ import annotations

import os

LATENT_START_ID: int = 151731

DEFAULT_NUM_LATENT_TOKENS = 1

ENV_VAR = "XR1_NUM_LATENT_TOKENS"

VOCAB_CEILING = 151936


def resolve_num_latent_tokens(env: dict[str, str] | None = None) -> int:
    """K from the environment, defaulting to 1."""
    source = os.environ if env is None else env
    raw = source.get(ENV_VAR)
    if raw is None or raw == "":
        return DEFAULT_NUM_LATENT_TOKENS
    try:
        k = int(raw)
    except ValueError:
        raise ValueError(
            f"{ENV_VAR}={raw!r} is not an integer. Leave it unset for the default "
            f"{DEFAULT_NUM_LATENT_TOKENS}."
        ) from None
    if k < 1:
        raise ValueError(f"{ENV_VAR}={k}, but K must be at least 1.")
    return k


def assert_id_range_fits(n_latent: int, ceiling: int = VOCAB_CEILING) -> None:
    """Refuse a K whose `<z_k>` token ids would run past the embedding matrix."""
    end = LATENT_START_ID + n_latent
    if end > ceiling:
        raise ValueError(
            f"{n_latent} latent tokens would need ids {LATENT_START_ID}..{end - 1}, past the "
            f"vocabulary size {ceiling}. At most {ceiling - LATENT_START_ID} fit."
        )


NUM_LATENT_TOKENS: int = resolve_num_latent_tokens()
assert_id_range_fits(NUM_LATENT_TOKENS)

LATENT_END_ID: int = LATENT_START_ID + NUM_LATENT_TOKENS


def export_to_environment() -> None:
    """Set `XR1_NUM_LATENT_TOKENS` to this process's K, for the XR-1 modules imported after this."""
    os.environ[ENV_VAR] = str(NUM_LATENT_TOKENS)


def assert_latent_k(
    latents_k: int, latents_dir: str, configured_k: int | None = None
) -> None:
    """Refuse extracted latents whose K differs from the one this process was built for."""
    want = NUM_LATENT_TOKENS if configured_k is None else int(configured_k)
    if int(latents_k) == want:
        return
    raise ValueError(
        f"the extracted latents at {latents_dir} were written with K={int(latents_k)}, but this "
        f"process is configured for K={want} ({ENV_VAR}={os.environ.get(ENV_VAR) or '<unset>'}). "
        f"Set `{ENV_VAR}={int(latents_k)}` and `data.params.n_latent={int(latents_k)} "
        f"model.params.model.n_latent={int(latents_k)}` to train on these latents."
    )
