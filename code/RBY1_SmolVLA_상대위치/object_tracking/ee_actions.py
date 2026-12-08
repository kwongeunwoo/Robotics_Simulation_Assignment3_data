"""RB-Y1 EE action format and adapter to the oracle's existing IK."""

import numpy as np


SIDES = ("right", "left")
ACTION_NAMES = [
    f"{side}_{part}" for side in SIDES
    for part in ("x_m", "y_m", "z_m", "r1_x", "r1_y", "r1_z", "r2_x", "r2_y", "r2_z")
] + ["right_gripper_0", "left_gripper_0"]
EE_STATE_NAMES = [f"current_{name}" for name in ACTION_NAMES[:18]]


class JointToEE:
    def __init__(self, robot):
        self.robot = robot
        self.q = robot.q_from_dict({})
        self.indices = [
            robot.model.joints[robot.model.getJointId(f"{side}_arm_{i}")].idx_q
            for side in SIDES for i in range(7)
        ]

    def goals(self, joints):
        self.q[self.indices] = joints
        self.robot.fk(self.q)
        return {side: (pose.translation, pose.rotation)
                for side in SIDES for pose in (self.robot.pose(side),)}

    def pose_features(self, joints):
        goals = self.goals(joints)
        return np.concatenate([
            np.r_[p, rotation[:, 0], rotation[:, 1]] for p, rotation in goals.values()
        ]).astype(np.float32)

    def encode(self, action):
        return np.r_[self.pose_features(action[:14]), action[14:]].astype(np.float32)


def decode_goals(action):
    if action.shape != (20,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite 20-D EE action")
    goals = {}
    for side, values in zip(SIDES, action[:18].reshape(2, 9), strict=True):
        x, y = values[3:6], values[6:9]
        nx = np.linalg.norm(x)
        if nx > 1e-6:
            x = x / nx
            z = np.cross(x, y)
            nz = np.linalg.norm(z)
        else:
            nz = 0
        if nz <= 1e-6:
            raise ValueError("Degenerate rotation in EE action")
        z = z / nz
        goals[side] = (values[:3], np.column_stack((x, np.cross(z, x), z)))
    return goals


def filter_goals(previous, action, alpha):
    """Smooth the requested poses before feedback, leaving the grip bits intact."""
    smoothed = action.copy()
    smoothed[:18] = previous[:18] + alpha * (action[:18] - previous[:18])
    return smoothed


def ik_targets(env, measured, goals):
    # The oracle helper also advances its finger targets. Restore command state
    # so the caller can apply the decoded arm and gripper commands once.
    previous = env.target.copy()
    try:
        env.fk(measured)
        return env.action(measured, goals)
    finally:
        env.target = previous


if __name__ == "__main__":
    from kinematics import READY, build_rby

    robot = build_rby()
    converter = JointToEE(robot)
    joints = robot.q_from_dict(READY)[converter.indices]
    labels = converter.encode(np.r_[joints, 0, 1])
    assert labels.shape == (20,) and len(ACTION_NAMES) == 20
    assert len(EE_STATE_NAMES) == 18
    np.testing.assert_array_equal(converter.pose_features(joints), labels[:18])
    reference = converter.goals(joints)
    for side, (p, orientation) in decode_goals(labels).items():
        np.testing.assert_allclose(p, reference[side][0], atol=1e-6)
        np.testing.assert_allclose(orientation, reference[side][1], atol=1e-6)
    np.testing.assert_array_equal(labels[-2:], [0, 1])
    previous = labels.copy()
    previous[0] -= .2
    previous[-2:] = [1, 0]
    filtered = filter_goals(previous, labels, .45)
    np.testing.assert_allclose(filtered[0], labels[0] - .11, atol=1e-6)
    np.testing.assert_array_equal(filtered[-2:], labels[-2:])
    print("Oracle FK to EE action and rotation round trip verified.")
