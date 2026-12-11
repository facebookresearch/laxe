# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Helpers sourced by the launch scripts in this directory; not run on its own.
# shellcheck shell=bash

# Enable the on-disk dataset row-index cache across all launch scripts unless turned off (0).
export LAXE_INDEX_CACHE="${LAXE_INDEX_CACHE:-1}"

# laxe_abspath VAR...: makes each named path variable absolute, relative to the directory the script
# was started from, so that it still names the same file after the script or the trainer it starts
# changes directory. Unset or empty variables, absolute paths and URLs are left as they are; symlinks
# are kept, not resolved.
laxe_abspath() {
  local var
  for var in "$@"; do
    case "${!var:-}" in
      "" | /* | *://*) ;;
      *) printf -v "${var}" '%s/%s' "${PWD}" "${!var#./}" ;;
    esac
  done
}

# laxe_abspath_local VAR...: laxe_abspath for variables that take a local path or a Hugging Face hub
# id; a value that is not an existing path is kept as a hub id.
laxe_abspath_local() {
  local var
  for var in "$@"; do
    if [ -e "${!var:-}" ]; then
      laxe_abspath "${var}"
    fi
  done
}

# laxe_abspath_datasets: laxe_abspath for the dataset paths of the README ("Datasets") and the cache
# of dataset row indexes.
laxe_abspath_datasets() {
  laxe_abspath DROID_ROOT ROBOCASA_ROOT EGODEX_ROOT ROBODOJO_ROOT HUMAN2ROBOT_ROOT ROBOTWIN_ROOT \
    LIBERO_ROOT HUMANGEN_ROOT EGODEX_GHOST_MASK_DIR ROBOTWIN_ARX5_URDF LAXE_INDEX_CACHE_DIR
}
