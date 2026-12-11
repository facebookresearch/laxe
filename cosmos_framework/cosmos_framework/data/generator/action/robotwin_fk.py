# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Forward kinematics for RoboTwin's bimanual ARX-5 arms, in pure numpy."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

SIDES: tuple[str, str] = ("l", "r")
N_ARM_JOINTS = 6

URDF_ENV = "ROBOTWIN_ARX5_URDF"
URDF_SHA256 = "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"


def urdf_path() -> Path:
    """The ARX-5 URDF named by ``ROBOTWIN_ARX5_URDF``, checked against its expected sha256."""
    import hashlib  # noqa: PLC0415
    import os  # noqa: PLC0415

    raw = os.environ.get(URDF_ENV, "").strip()
    if not raw:
        raise FileNotFoundError(
            f"set {URDF_ENV} to RoboTwin 2.0's embodiments/aloha-agilex/urdf/"
            "arx5_description_isaac.urdf (from TianxingChen/RoboTwin2.0 embodiments.zip)"
        )
    path = Path(raw).expanduser()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != URDF_SHA256:
        raise ValueError(f"{path} has sha256 {digest}; expected {URDF_SHA256}")
    return path


ROBOT_POSE_XYZ_WXYZ: tuple[float, ...] = (0.0, -0.65, 0.0, 0.707, 0.0, 0.0, 0.707)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF ``rpy`` -> ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Unit-normalising ``wxyz`` quaternion -> 3x3."""
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def robot_pose_matrix() -> np.ndarray:
    """The default RoboTwin scene's ``footprint`` -> world 4x4 homogeneous transform."""
    xyz = np.asarray(ROBOT_POSE_XYZ_WXYZ[:3], dtype=np.float64)
    return _homogeneous(quat_wxyz_to_matrix(np.asarray(ROBOT_POSE_XYZ_WXYZ[3:])), xyz)


@lru_cache(maxsize=1)
def _chains() -> dict[
    str, tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], ...]]
]:
    """Parse the URDF once into ``{side: (base_4x4, ((origin_4x4, axis3), ...))}``."""
    root = ET.parse(urdf_path()).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}

    def static(name: str) -> tuple[np.ndarray, np.ndarray]:
        joint = joints[name]
        origin = joint.find("origin")
        xyz = np.array(
            [float(v) for v in (origin.get("xyz", "0 0 0")).split()]
            if origin is not None
            else [0.0, 0.0, 0.0]
        )
        rpy = (
            [float(v) for v in (origin.get("rpy", "0 0 0")).split()]
            if origin is not None
            else [0.0, 0.0, 0.0]
        )
        axis_node = joint.find("axis")
        axis = (
            np.array([float(v) for v in axis_node.get("xyz").split()])
            if axis_node is not None
            else np.array([0.0, 0.0, 1.0])
        )
        return _homogeneous(_rpy_to_matrix(*rpy), xyz), axis

    out: dict[str, tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], ...]]] = {}
    for side in SIDES:
        base, _ = static(f"f{side}_base_joint")
        links = tuple(static(f"f{side}_joint{i + 1}") for i in range(N_ARM_JOINTS))
        out[side] = (base, links)
    return out


def _axis_rotation(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues, vectorised over ``angle``: ``[T]`` -> ``[T,3,3]``."""
    unit = np.asarray(axis, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    skew = np.array(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    sin = np.sin(angle)[:, None, None]
    cos = np.cos(angle)[:, None, None]
    return np.eye(3)[None] + sin * skew[None] + (1.0 - cos) * (skew @ skew)[None]


def fk_link6(side: str, joint_angles: np.ndarray) -> np.ndarray:
    """``[T,6]`` joint angles (rad) -> ``[T,4,4]`` pose of ``f{side}_link6`` in the ``footprint`` frame."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    angles = np.atleast_2d(np.asarray(joint_angles, dtype=np.float64))
    if angles.shape[-1] != N_ARM_JOINTS:
        raise ValueError(
            f"expected [T,{N_ARM_JOINTS}] joint angles for the ARX-5 arm, got {tuple(angles.shape)}. "
            "RoboTwin's 14-D vector is [left_arm 6, left_gripper, right_arm 6, right_gripper] -- "
            "pass columns 0:6 or 7:13, never the gripper."
        )
    base, links = _chains()[side]
    pose = np.broadcast_to(base, (angles.shape[0], 4, 4)).copy()
    for i, (origin, axis) in enumerate(links):
        pose = pose @ origin
        pose[:, :3, :3] = pose[:, :3, :3] @ _axis_rotation(axis, angles[:, i])
    return pose


def fk_shared_block(joint_vector: np.ndarray) -> np.ndarray:
    """RoboTwin ``[T,14]`` joint vector -> ``[T,20]`` = RIGHT ``(pos3, rot6d, grip)`` then LEFT."""
    vec = np.atleast_2d(np.asarray(joint_vector, dtype=np.float64))
    if vec.shape[-1] != 14:
        raise ValueError(
            f"expected [T,14] RoboTwin joint vector, got {tuple(vec.shape)}"
        )
    blocks = []
    for side, arm_slice, grip_col in (("r", slice(7, 13), 13), ("l", slice(0, 6), 6)):
        pose = fk_link6(side, vec[:, arm_slice])
        rot6d = np.concatenate([pose[:, :3, 0], pose[:, :3, 1]], axis=-1)
        closure = 1.0 - vec[:, grip_col : grip_col + 1]
        blocks += [pose[:, :3, 3], rot6d, closure]
    return np.concatenate(blocks, axis=-1).astype(np.float32)
