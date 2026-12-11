# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LAXE latent policy on Xiaomi-Robotics-1: latent extraction, data, model and training.

Entry points:
    python -m laxe_policy.extract_latents ...      extract latents over the DROID windows
    python -m laxe_policy.latent_index LATENTS_DIR one-file index of extracted latents
    python -m laxe_policy.train [OVERRIDES]        training with the `laxe_policy_droid` config
"""
