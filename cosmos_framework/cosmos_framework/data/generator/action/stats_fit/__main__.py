# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Command-line entry point of the stats fit."""

from .run import main

if __name__ == "__main__":
    raise SystemExit(main())
