"""Evaluate the original joint policy via FK/IK or a directly trained EE policy."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root.parent / "RBY1_SmolVLA_행동묶음")]
from eval_relative import EVALUATOR, evaluator_source
from eval_lowpass import lowpass_source, save_records
from ee_actions import JointToEE, decode_goals, filter_goals, ik_targets


def source_code():
    source = evaluator_source(lowpass_source())
    changes = {
        "a = p.parse_args()": 'p.add_argument("--ee-mode", choices=("fk-ik", "direct"), required=True)\na = p.parse_args()',
        'settings = {"method": "arm_lowpass",': (
            'settings = {"method": "ee_target_lowpass", "ee_controller": a.ee_mode, "lpf_location": "ee_target",'
        ),
        "arm_limits = env.limits[arm_idx]": (
            "arm_limits = env.limits[arm_idx]\n"
            "width = 16 if a.ee_mode == 'fk-ik' else 20\n"
            "if policy.config.action_feature.shape != (width,):\n"
            '    p.error(f"Expected a {width}-D action for {a.ee_mode}")\n'
            "joint_to_ee = JointToEE(env.model)"
        ),
        "    grasp_target = None\n    marks = landmarks()": (
            "    grasp_target = None\n"
            "    filtered_ee = joint_to_ee.encode(np.r_[env.target[arm_idx], 0, 0])\n"
            "    marks = landmarks()"
        ),
        "        desired = np.clip(act[:14], arm_limits[:, 0], arm_limits[:, 1])": (
            "        if a.ee_mode == 'fk-ik':\n"
            "            joint_goal = np.clip(act[:14], arm_limits[:, 0], arm_limits[:, 1])\n"
            "            ee_action = joint_to_ee.encode(np.r_[joint_goal, act[-2:]])\n"
            "        else:\n"
            "            ee_action = act\n"
            "        filtered_ee = filter_goals(filtered_ee, ee_action, a.alpha)\n"
            "        goals = decode_goals(filtered_ee)\n"
            "        desired = ik_targets(env, q, goals)[arm_idx]\n"
            "        for side, (point, orientation) in goals.items():\n"
            "            trace[-1][f'ee_target_{side}'] = point.tolist()\n"
            "            pos, rot = env.tcp(side)\n"
            "            trace[-1][f'ee_position_error_{side}_m'] = float(np.linalg.norm(point - pos))\n"
            "            trace[-1][f'ee_rotation_error_{side}_rad'] = float(np.arccos(np.clip((np.trace(rot.T @ orientation) - 1) / 2, -1, 1)))"
        ),
        "        previous = env.target[arm_idx]\n        env.target[arm_idx] = previous + a.alpha * (desired - previous)": (
            "        env.target[arm_idx] = desired"
        ),
        "bool(act[14] > 0.5), bool(act[15] > 0.5)": "bool(act[-2] > 0.5), bool(act[-1] > 0.5)",
        "np.r_[env.target[arm_idx], act[14:]]": "np.r_[env.target[arm_idx], act[-2:]]",
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f"Unexpected evaluator anchor: {old}")
        source = source.replace(old, new, 1)
    return source


def check_observations():
    """Exercise both state schemas; state34 must never call a goal estimator."""
    import ast
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch
    import rby1_format as R
    import grasp_point
    from grasp_rotation import relative_logmap
    from kinematics import READY, build_rby

    names = [*READY, "gripper_finger_l1", "gripper_finger_l2", "gripper_finger_r1", "gripper_finger_r2"]
    q = np.r_[[READY[name] for name in READY], -.045, .045, -.045, .045]
    state = R.state16(q[None], names)
    encoder = JointToEE(build_rby())
    poses = encoder.goals(state[0, :14])
    tcp = []
    for side in ("left", "right"):
        point, rotation = poses[side]
        quat = Rotation.from_matrix(rotation).as_quat()
        tcp.extend([*point, *quat[[3, 0, 1, 2]]])
    images = {name: np.zeros((4, 6, 3), dtype=np.uint8) for name in R.CAMERA_KEYS}
    env = SimpleNamespace(names=names, capture=lambda: (images, None), get_q=lambda: q.copy(), fk=lambda _: np.array(tcp))
    function = next(node for node in ast.parse(source_code()).body if isinstance(node, ast.FunctionDef) and node.name == "observation")
    original_estimator = grasp_point.estimate
    calls = []
    grasp_point.estimate = lambda *args: calls.append(args) or np.array([.5, .2, .8])
    try:
        for dimension in (34, 40):
            namespace = dict(np=np, torch=torch, R=R, env=env, instruction="test", needs_goal=dimension == 40,
                             a=SimpleNamespace(task="T1", grasp_estimator=Path("/missing-estimator-for-schema-check.npz")),
                             grasp_target=None, use_rotation=dimension == 40,
                             estimate=grasp_point.estimate, relative_points=grasp_point.relative_points,
                             estimate_rotation=lambda *args: np.array([[1., 0, 0], [0, 0, -1.]]),
                             rotation_path=Path("/missing-rotation-for-schema-check.npz"),
                             encode_rotation=relative_logmap, stage_model=None, object_model=None,
                             check_model=None, use_grasp_check=False, use_grasp_ready=False, ee_state_encoder=encoder)
            exec(compile(ast.Module(body=[function], type_ignores=[]), "<observation-schema-check>", "exec"), namespace)
            before = len(calls)
            batch, measured = namespace["observation"]()
            observation = batch["observation.state"].numpy()
            assert observation.shape == (1, dimension) and np.isfinite(observation).all()
            assert len(calls) - before == int(dimension == 40)
            np.testing.assert_array_equal(measured, q)
            np.testing.assert_allclose(observation[0, :16], state[0])
            np.testing.assert_allclose(observation[0, -18:], encoder.pose_features(state[0, :14]))
            assert len([key for key in batch if key.startswith("observation.images.")]) == 3
    finally:
        grasp_point.estimate = original_estimator
    print("PASS: state34 uses measured q/grippers + FK only; state40 remains compatible; three images retained.")


if __name__ == "__main__":
    code = compile(source_code(), str(EVALUATOR), "exec")
    if sys.argv[1:] == ["--check"]:
        check_observations()
        print("Original evaluation, relative observation, LPF, and EE adapter compose successfully.")
    else:
        exec(code, {**globals(), "__file__": str(EVALUATOR)})
