"""Evaluate a relative-position or relative-rotation policy with original action execution."""

import os
import sys
from pathlib import Path


PROJECT = Path(os.environ.get("RBY1_TRANSFER_ROOT", Path.home() / "lightwheel_rby1_transfer")).expanduser().resolve()
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla.py"


def evaluator_source(source=None):
    if source is None:
        source = EVALUATOR.read_text()
    changes = [
        (
            "a = p.parse_args()",
            'p.add_argument("--grasp-estimator", type=Path)\n'
            'a = p.parse_args()\n'
            'a.grasp_estimator = a.grasp_estimator or a.policy_path / "grasp_point_rgb.npz"\n'
            'rotation_path = a.policy_path / "grasp_rotation_rgb.npz"\n'
            'tracker_path = a.policy_path / "object_tracker.pt"',
        ),
        (
            "policy.to(a.device).eval()",
            "policy.to(a.device).eval()\n"
            'state_shape = policy.config.input_features["observation.state"].shape\n'
            "needs_goal = state_shape != (34,)\n"
            'if needs_goal and not a.grasp_estimator.is_file():\n'
            '    p.error(f"Missing RGB grasp estimator: {a.grasp_estimator}")\n'
            "use_rotation = state_shape in ((22,), (23,), (24,), (28,), (40,))\n"
            "if state_shape not in ((19,), (22,), (23,), (24,), (28,), (34,), (40,)) or (needs_goal and use_rotation != rotation_path.is_file()):\n"
            '    p.error(f"Checkpoint state shape and rotation estimator do not match: {state_shape}")\n'
            "if use_rotation:\n"
            "    from grasp_rotation import estimate_rotation, relative_logmap, relative_rotation\n"
            "    encode_rotation = relative_logmap if state_shape in ((22,), (23,), (24,), (40,)) else relative_rotation\n"
            "ee_state_encoder = None\n"
            "if state_shape in ((34,), (40,)):\n"
            "    from object_tracking.ee_actions import JointToEE\n"
            "    ee_state_encoder = JointToEE(env.model)\n"
            "object_model = None\n"
            "if needs_goal and tracker_path.is_file():\n"
            "    if state_shape not in ((22,), (23,), (24,), (40,)):\n"
            '        p.error("Object tracking requires a 22-D, 23-D, 24-D, or 40-D logarithm-map checkpoint")\n'
            "    from object_tracking.tracked_grasp import ObjectTracker, TrackedGrasp\n"
            "    object_model = ObjectTracker()\n"
            '    object_model.load_state_dict(torch.load(tracker_path, map_location="cpu", weights_only=True))\n'
            "    object_model.to(a.device).eval()\n"
            "stage_model = None\n"
            'stage_path = a.policy_path / "t7_stage.pt"\n'
            'if a.task == "T7" and state_shape == (22,) and stage_path.is_file():\n'
            "    if object_model is None:\n"
            '        p.error("T7 stage observations require the 22-D object-tracking checkpoint")\n'
            "    from object_tracking.t7_stage import T7Tracker, TrackedT7Stages\n"
            '    stage_payload = torch.load(stage_path, map_location="cpu", weights_only=True)\n'
            '    stage_model = T7Tracker()\n'
            '    stage_model.load_state_dict(stage_payload["state_dict"])\n'
            '    stage_model.to(a.device).eval()\n'
            '    stage_calibration = stage_payload["calibration"]\n'
            "check_model = None\n"
            "use_grasp_check = state_shape in ((23,), (24,))\n"
            "use_grasp_ready = state_shape == (24,)\n"
            "if use_grasp_check and object_model is None:\n"
            '    p.error("The grasp observation requires the original object tracker")\n'
            'if use_grasp_check and a.task == "T7":\n'
            "    from object_tracking.t7_stage import T7Tracker\n"
            "    from object_tracking.t7_grasp_check import CHECK_ARTIFACT, GraspReadiness, VisionGraspCheck\n"
            "    check_path = a.policy_path / CHECK_ARTIFACT\n"
            "    if not check_path.is_file():\n"
            '        p.error(f"Missing T7 grasp confirmation tracker: {check_path}")\n'
            '    check_payload = torch.load(check_path, map_location="cpu", weights_only=True)\n'
            "    check_model = T7Tracker()\n"
            '    check_model.load_state_dict(check_payload["state_dict"])\n'
            "    check_model.to(a.device).eval()\n"
            '    check_calibration = check_payload["calibration"]',
        ),
        (
            "def observation():\n    images, _ = env.capture()\n    q = env.get_q()",
            "from grasp_point import estimate, relative_points\n\n\n"
            "def observation():\n    global grasp_target, grasp_axes, tracked_grasp, grasp_check, grasp_confirmed, readiness, grasp_ready\n    images, _ = env.capture()\n    q = env.get_q()\n"
            "    if needs_goal and grasp_target is None:\n"
            '        grasp_target = estimate(a.grasp_estimator, a.task, images["first_person"])\n'
            "        if use_rotation:\n"
            '            grasp_axes = estimate_rotation(rotation_path, a.task, images["first_person"])\n'
            "        if stage_model is not None:\n"
            "            tracked_grasp = TrackedT7Stages(object_model, stage_model, stage_calibration, grasp_target, grasp_axes)\n"
            "        elif object_model is not None:\n"
            "            tracked_grasp = TrackedGrasp(object_model, a.task, grasp_target, grasp_axes)\n"
            "        if check_model is not None:\n"
            '            grasp_check = VisionGraspCheck(check_model, check_calibration["held_bowl_offset"])\n'
            "            if use_grasp_ready:\n"
            "                readiness = GraspReadiness(check_calibration)\n"
            "    tcp = env.fk(q)\n"
            "    state = R.state16(q[None], env.names)\n"
            "    features = [state]\n"
            "    if object_model is not None:\n"
            "        features.append(tracked_grasp.features(images, state, tcp)[None])\n"
            "    elif needs_goal:\n"
            "        features.append(relative_points(tcp, grasp_target, a.task)[None])\n"
            "        if use_rotation:\n"
            "            features.append(encode_rotation(tcp, grasp_axes, a.task)[None])\n"
            "    if use_grasp_check:\n"
            "        grasp_confirmed = grasp_check.update(images, state, tcp) if check_model is not None else 0.0\n"
            "        features.append(np.array([[grasp_confirmed]], dtype=np.float32))\n"
            "    if use_grasp_ready:\n"
            "        grasp_ready = readiness.update(state[0, 15], tcp, grasp_check.bowl) if check_model is not None else 0.0\n"
            "        features.append(np.array([[grasp_ready]], dtype=np.float32))\n"
            "    if ee_state_encoder is not None:\n"
            "        features.append(ee_state_encoder.pose_features(state[0, :14])[None])",
        ),
        (
            'torch.from_numpy(R.state16(q[None], env.names)).float()',
            'torch.from_numpy(np.concatenate(features, axis=1))',
        ),
        (
            "    env.reset(seed)\n    marks = landmarks()",
            "    env.reset(seed)\n    grasp_target = None\n    marks = landmarks()",
        ),
        (
            "        trace.append(trace_row(q))",
            "        trace.append(trace_row(q))\n"
            "        if stage_model is not None:\n"
            "            trace[-1].update(tracked_grasp.trace())\n"
            "        if check_model is not None:\n"
            '            trace[-1]["t7_grasp_confirmed"] = bool(grasp_confirmed)\n'
            '            trace[-1]["t7_bowl_estimate"] = grasp_check.bowl.tolist()\n'
            '            if use_grasp_ready:\n'
            '                trace[-1]["t7_grasp_ready"] = bool(grasp_ready)',
        ),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected evaluator source around {old!r}")
        source = source.replace(old, new, 1)
    return source


def evaluator_code():
    return compile(evaluator_source(), str(EVALUATOR), "exec")


if __name__ == "__main__":
    code = evaluator_code()
    if sys.argv[1:] == ["--check"]:
        print("Original evaluator injection checked.")
    else:
        exec(code, {**globals(), "__file__": str(EVALUATOR)})
