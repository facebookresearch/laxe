# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The aligned-layout house tool point: the shared position channels track the grip centre."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GripCentre:
    """``offset`` (metres) from the stored point to the grip centre, in the stored rotation's axes."""

    offset: tuple[float, float, float]
    tracked: str
    source: str

    def vector(self) -> np.ndarray:
        return np.asarray(self.offset, dtype=np.float64)


ARX_ALOHA_AGILEX = GripCentre(
    offset=(0.1441, 0.0, -0.0011),
    tracked="fl/fr_link6 of arx5_description_isaac.urdf (RoboTwin aloha-agilex)",
    source="finger mesh pad centre; table contact + handover on RoboTwin rows",
)

ARX_X5A = GripCentre(
    offset=(0.1461, 0.0, -0.0012),
    tracked="link6 of the RoboDojo X5A URDF",
    source="X5A finger mesh pad centre + RoboDojo gripper_bias 0.145; robodojo_sim table contact",
)

PIPER = GripCentre(
    offset=(0.0, 0.0, 0.129),
    tracked="link6 (flange) of the AgileX Piper URDF",
    source="Piper finger mesh pad centre; robocoin Cobot_2 handover argmin 0.1275 m",
)
PIPER_X = GripCentre(
    offset=(0.0, 0.0, 0.130),
    tracked="piper_sdk piper_x MDH frame 6 (robodojo_real piper_x end pose), approach z",
    source="Piper gripper on the PiPER X (images): pad centre 0.129; cross-rig table floor 0.1304 / 0.1318",
)
AGIBOT_OMNIPICKER = GripCentre(
    offset=(0.0, 0.0, 0.1433),
    tracked="AgiBot G1 arm_{l,r}_end_link (the stored states.end pose), approach z",
    source="omnipicker finger-mesh pad centre (URDF center_link 0.14918 = tip); handover distances",
)

EGODEX_LEFT = GripCentre(
    offset=(-0.0168, -0.0621, 0.1154),
    tracked="EgoDex left wrist, aligned axes (after _WRIST_FRAME_ALIGNMENT['left'])",
    source="pinched-frame thumb/index midpoint, 111 test roots; ARKit skeleton",
)
EGODEX_RIGHT = GripCentre(
    offset=(-0.0168, 0.0621, 0.1154),
    tracked="EgoDex right wrist, aligned axes (after _WRIST_FRAME_ALIGNMENT['right'])",
    source="pinched-frame thumb/index midpoint, 111 test roots; ARKit skeleton",
)


DROID_ROBOTIQ_2F85 = GripCentre(
    offset=(0.0, 0.0, 0.16317),
    tracked="DROID panda_link8 flange, flange axes (z = approach)",
    source="18.17 mm adapter + 2F-85 grip site 0.145; RoboLab table contact / carried objects, DROID wrist images",
)
ROBOLAB_ROBOTIQ_2F85 = GripCentre(
    offset=(0.0, 0.0, 0.145),
    tracked="RoboLab Robotiq base_link (= DROID flange + 0.01817 z), approach axis z",
    source="2F-85 grip site 0.145 past base_link; FK of recorded joints vs base_link, table contact",
)
ROBOMIND_FRANKA_3RGB_ROBOTIQ_2F85 = GripCentre(
    offset=(0.0, 0.0, 0.155),
    tracked="RoboMIND franka_3rgb FR3 flange (observation.states.end_effector), flange axes (z = approach)",
    source="2F-85 on the flange, pinch 0.1558; bin-lid contact 0.1563 + LED-calibrated top camera 0.1539",
)
UR5E_ROBOTIQ_2F85 = GripCentre(
    offset=(0.0, 0.0, -0.0178),
    tracked="RoboMIND UR5e TCP = DH frame 6 + 0.17362 m along z (closed 2F-85 pad tips)",
    source="ur5e_robotiq_2f85.xml pinch site 0.1558; TCP floor at the table plane",
)
XARM_GRIPPER = GripCentre(
    offset=(0.0, 0.0, -0.0175),
    tracked="Human2Robot xArm7 TCP (flange + 0.1736 m along z, closed pad tips), flange axes",
    source="Menagerie ufactory_xarm7 closed pad centre vs link_tcp; TCP z = 0 at grasps",
)


@dataclass(frozen=True)
class HouseRotation:
    """``M`` in ``R_house = R_stored @ M``: its COLUMNS are the house x (finger line), y (= z x x) and z (approach) axes written in the stored rotation's axes."""

    matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    stored: str
    source: str

    def array(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=np.float64)


ROT_ARX_LINK6 = HouseRotation(
    matrix=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    stored="ARX-5 link6 (aloha-agilex, X5A): approach +x, fingers along +-y",
    source="URDF joint7/joint8 prismatic +-y, joint6 about x; approach cosine; robosuite axes + camera side at top-down",
)
ROT_PIPER_AGILEX_LINK6 = HouseRotation(
    matrix=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    stored="AgileX piper.urdf link6 (robodojo_real piper): approach +z, fingers along +-y",
    source="URDF joint7/joint8 along -y/+y, joint6 about z; wrist camera on -x_t = +y_h",
)
ROT_PIPER_X_FRAME6 = HouseRotation(
    matrix=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="piper_sdk piper_x MDH frame 6 (robodojo_real piper_x): approach +z, fingers along +-x",
    source="wrist images at home (finger line = x6 within 4 deg); house = piper's at home to 0.5 deg; top-down yaw",
)
ROT_GALAXEA_R1_LAST_LINK = HouseRotation(
    matrix=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    stored="robocoin R1_0 / R1_1 eef_sim_pose: Galaxea R1 Lite arm last link, approach +x, fingers along +-y",
    source="wrist camera: home images 0-8 deg, motion-matched 0.1 deg [0, 6.6] from y; sign vs robosuite",
)
ROT_REALMAN_RM75_DH7 = HouseRotation(
    matrix=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    stored="robocoin RMC eef_sim_pose: Realman RM75 DH frame 7 (left @ Rz(180)), approach +z, fingers along +-y",
    source="LED-calibrated head camera: finger line 85-90 deg from x; sign vs robosuite at matched approach",
)
ROT_GENIESIM_PIPER_LINK6 = HouseRotation(
    matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="GenieSim aloha Piper link6 (robocoin Cobot/Split eef_sim_pose): approach +z, fingers along +-x",
    source="robot_physics.usd finger joints along gripper-base x; finger-line sign vs robosuite +0.79..+0.93",
)
ROT_AGIBOT_END_LINK = HouseRotation(
    matrix=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="AgiBot G1 arm_{l,r}_end_link (agibot, robocoin AgiBot): approach +z, fingers along +-x",
    source="omnipicker finger meshes along x; sign test vs robosuite at matched approach",
)
ROT_ROBOSUITE_HAND_BODY = HouseRotation(
    matrix=((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    stored="robosuite Panda right_hand body (robocasa365, libero eef quat)",
    source="panda_gripper.xml grip_site vs right_hand body; top-down yaw 0.2/-4.3 -> 90.4/85.7 deg",
)
ROBOTIQ_ON_FLANGE_ROT_DEG: float = 90.0
ROBOTIQ_ON_FLANGE_SOURCE = (
    "DROID URDF knuckles at link7 +-y, calibrated wrist camera image-right = -flange y (98.6% of "
    "episodes), wrist images; FR3 top-camera images; top-down yaw 131.1/46.8 -> 86.2/91.6 deg"
)
ROT_PANDA_SITE = HouseRotation(
    matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="robosuite Panda grip-site frame (robomind_franka_1rgb after the family transform)",
    source="Franka Hand 45-deg mount = robosuite site convention; top-down yaw 86.6 deg",
)
ROT_BRIDGE_GRIP = HouseRotation(
    matrix=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="oxe_bridge state rotation @ _STATE_TO_GRIP_ROT (finger line on x, approach z)",
    source="wx250s.urdf fingers along ee +-y; finger-line sign vs robosuite at matched pose",
)
ROT_UR5E_DH6 = HouseRotation(
    matrix=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    stored="RoboMIND UR5e DH frame 6 (finger line x, approach z)",
    source="ur5e_robotiq_2f85.xml finger axis; sign vs robosuite at matched pose",
)
ROT_XARM_FLANGE = HouseRotation(
    matrix=((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    stored="Human2Robot xArm7 flange axes (end_position RPY): approach z, fingers along +-y",
    source="Menagerie ufactory_xarm7 finger joints along y; sign vs robosuite at matched pose",
)
ROT_EGODEX_LEFT = HouseRotation(
    matrix=(
        (0.9745699998376955, -0.17348585615277057, -0.14183079049097042),
        (0.08690270115442211, 0.8760141438134161, -0.47439133673678413),
        (0.20654596570356565, 0.45000208616603987, 0.8688134935058235),
    ),
    stored="EgoDex left wrist, aligned axes (after _WRIST_FRAME_ALIGNMENT['left'])",
    source="chordal mean of the thumb/index pinch frame, 111 test roots, mirror-symmetrised",
)
ROT_EGODEX_RIGHT = HouseRotation(
    matrix=(
        (0.9745699998376955, 0.17348585615277057, -0.14183079049097042),
        (-0.08690270115442211, 0.8760141438134161, 0.47439133673678413),
        (0.20654596570356565, -0.45000208616603987, 0.8688134935058235),
    ),
    stored="EgoDex right wrist, aligned axes (after _WRIST_FRAME_ALIGNMENT['right'])",
    source="F @ ROT_EGODEX_LEFT @ F, F = diag(1, -1, 1)",
)

NO_OFFSET: dict[str, str] = {
    "robocasa365": "observation.state[0:3] is robosuite gripper0_grip_site (2.8e-08 m); the house definition",
    "libero": "robosuite 1.4 robot0_eef_pos = grip_site (LIBERO FK fit 0.096472 m from the flange)",
    "oxe_bridge": (
        "interbotix ee_gripper_link: 3.5 mm beyond the exposed-pad midpoint (finger mesh), below what the "
        "data resolves (close-onset floor 5.7 mm above the base plane); kept"
    ),
}
UNRESOLVED: dict[str, str] = {
    "robomind_franka_1rgb": (
        "Franka Hand with long custom fingers and a spacer (top-camera images); 0.0965 assumes stock "
        "fingers, the image puts the grip centre 0.15-0.20 m from the flange; the finger and spacer "
        "dimensions are not published"
    ),
    "robocoin/RoboCOIN_AIRBOT": (
        "dexterous hand (12 finger channels per hand, in degrees): no gripper, no grip centre; would need "
        "the hand's kinematics and its mount on the arm"
    ),
    "robocoin/RoboCOIN_R1_0": (
        "Galaxea R1 Lite, approach +x of an exact FK frame; the held point sits 0.10-0.15 m out, with no "
        "second source to confirm the offset"
    ),
    "robocoin/RoboCOIN_R1_1": "as R1_0: same R1 Lite FK model and gripper",
    "robocoin/RoboCOIN_RMC": (
        "eef_sim = Realman RM75 DH frame 7 (exact); grip centre (0, 0, 0.212) +- 0.012 from a calibrated "
        "head camera only, with no second source to confirm it"
    ),
    "robocoin/RoboCOIN_Tianqin_A2": (
        "eef_sim = an exact 7R chain of its arm joints (not the G1 chain its robot_type names); no robot "
        "or gripper description is published"
    ),
    "robocoin/RoboCOIN_alpha_bot": (
        "eef_sim is neither a chain of its published arm joints nor rigid to its own eef pose: it "
        "depends on an unpublished body joint"
    ),
}


UNRESOLVED_ROTATION: dict[str, str] = {
    "robocoin/RoboCOIN_AIRBOT": "dexterous hand: no finger line",
    "robocoin/RoboCOIN_Tianqin_A2": (
        "approach ~ -y from pre-close motion only; finger line unknown (no description, no images used)"
    ),
    "robocoin/RoboCOIN_alpha_bot": "eef_sim not rigidly related to its own published eef pose",
}


def to_house_rotation(rot: Any, house: HouseRotation) -> np.ndarray:
    """``[N,3,3]`` stored rotations -> ``R @ M``."""
    r = np.asarray(rot, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (3, 3):
        raise ValueError(f"rot must be [N,3,3]; got {r.shape}")
    return r @ house.array()


def to_house_quat(quat: Any, house: HouseRotation, quat_order: str) -> np.ndarray:
    """``[N,4]`` stored quaternions -> the house rotation's quaternions, same component order."""
    q = np.asarray(quat, dtype=np.float64)
    if quat_order == "wxyz":
        q = q[:, [1, 2, 3, 0]]
    elif quat_order != "xyzw":
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz'; got {quat_order!r}")
    out = Rotation.from_matrix(
        to_house_rotation(Rotation.from_quat(q).as_matrix(), house)
    ).as_quat()
    return out[:, [3, 0, 1, 2]] if quat_order == "wxyz" else out


def to_house_rot6d(rot6d: Any, house: HouseRotation) -> np.ndarray:
    """``[N,6]`` column-convention rot6d (first two columns of ``R``) -> that of ``R @ M``."""
    r6 = np.asarray(rot6d, dtype=np.float64)
    if r6.ndim != 2 or r6.shape[1] != 6:
        raise ValueError(f"rot6d must be [N,6]; got {r6.shape}")
    c1, c2 = r6[:, 0:3], r6[:, 3:6]
    rot = np.stack([c1, c2, np.cross(c1, c2)], axis=-1)
    house_rot = to_house_rotation(rot, house)
    return np.concatenate([house_rot[:, :, 0], house_rot[:, :, 1]], axis=-1)


def to_grip_centre(pos: Any, rot: Any, grip: GripCentre | Any) -> np.ndarray:
    """``[N,3]`` positions + ``[N,3,3]`` rotations (columns = stored tool axes) -> ``[N,3]`` grip centre."""
    offset = grip.vector() if isinstance(grip, GripCentre) else np.asarray(grip, float)
    p = np.asarray(pos, dtype=np.float64)
    r = np.asarray(rot, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or r.shape != (p.shape[0], 3, 3):
        raise ValueError(
            f"pos must be [N,3] and rot [N,3,3]; got {p.shape} and {r.shape}"
        )
    return p + r @ offset


def to_grip_centre_quat(
    pos: Any, quat: Any, grip: GripCentre | Any, quat_order: str
) -> np.ndarray:
    """``to_grip_centre`` for a member that holds its rotation as a quaternion (``xyzw``/``wxyz``)."""
    q = np.asarray(quat, dtype=np.float64)
    if quat_order == "wxyz":
        q = q[:, [1, 2, 3, 0]]
    elif quat_order != "xyzw":
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz'; got {quat_order!r}")
    return to_grip_centre(pos, Rotation.from_quat(q).as_matrix(), grip)


__all__ = [
    "AGIBOT_OMNIPICKER",
    "ARX_ALOHA_AGILEX",
    "ARX_X5A",
    "DROID_ROBOTIQ_2F85",
    "EGODEX_LEFT",
    "EGODEX_RIGHT",
    "GripCentre",
    "HouseRotation",
    "NO_OFFSET",
    "PIPER",
    "PIPER_X",
    "ROBOLAB_ROBOTIQ_2F85",
    "ROBOTIQ_ON_FLANGE_ROT_DEG",
    "ROBOTIQ_ON_FLANGE_SOURCE",
    "ROT_AGIBOT_END_LINK",
    "ROT_ARX_LINK6",
    "ROT_BRIDGE_GRIP",
    "ROT_EGODEX_LEFT",
    "ROT_EGODEX_RIGHT",
    "ROT_GALAXEA_R1_LAST_LINK",
    "ROT_GENIESIM_PIPER_LINK6",
    "ROT_PANDA_SITE",
    "ROT_PIPER_AGILEX_LINK6",
    "ROT_PIPER_X_FRAME6",
    "ROT_REALMAN_RM75_DH7",
    "ROT_ROBOSUITE_HAND_BODY",
    "ROT_UR5E_DH6",
    "ROT_XARM_FLANGE",
    "ROBOMIND_FRANKA_3RGB_ROBOTIQ_2F85",
    "to_grip_centre",
    "to_grip_centre_quat",
    "to_house_quat",
    "to_house_rot6d",
    "to_house_rotation",
    "UNRESOLVED",
    "UNRESOLVED_ROTATION",
    "UR5E_ROBOTIQ_2F85",
    "XARM_GRIPPER",
]
