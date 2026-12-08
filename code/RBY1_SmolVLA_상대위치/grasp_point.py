"""Estimate the first grasp point from reset head RGB in the RB-Y1 base frame."""

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


# Left/right follow observation.ee_pose and the baseline oracle's first grasp.
FIRST_HAND = {f"T{i}": "right" if i == 5 else "left" for i in range(1, 11)}
# Crop away the near image edges with robot fingers. Grasp targets are on the work surface.
IMAGE_SIZE = (80, 60)
FEATURE_NAMES = ["first_grasp_dx_tcp_m", "first_grasp_dy_tcp_m", "first_grasp_dz_tcp_m"]


def image_features(image):
    resized = np.asarray(Image.fromarray(image).resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    return resized[:52, 3:77].astype(np.float32).reshape(-1) / 255.0


def target_pose(joint_targets, tcp_poses, task):
    """Use the measured TCP just before the oracle issues its first close command."""
    side = FIRST_HAND[task]
    action_col = 14 if side == "right" else 15
    close = np.flatnonzero(joint_targets[:, action_col] < 0.5)
    if not close.size or close[0] == 0 or len(tcp_poses) != len(joint_targets):
        raise ValueError(f"Missing first grasp in episode for {task}")
    pose_col = 7 if side == "right" else 0
    return tcp_poses[close[0], pose_col : pose_col + 7]


def target_xyz(joint_targets, tcp_poses, task):
    return target_pose(joint_targets, tcp_poses, task)[:3]


def relative_points(tcp_poses, point, task):
    start = 7 if FIRST_HAND[task] == "right" else 0
    xyz = tcp_poses[..., start : start + 3]
    wxyz = tcp_poses[..., start + 3 : start + 7]
    rotation = Rotation.from_quat(wxyz[..., [1, 2, 3, 0]])
    # Native TCP +z points toward the wrist. Negate y and z to use +z for approach.
    return (rotation.inv().apply(point - xyz) * [1, -1, -1]).astype(np.float32)


def fit_points(images, labels, bandwidth=1.0, ridge=0.2):
    """Fit grasp labels from fixed-view RGB with regularized kernel regression."""
    distances = cdist(images, images, metric="sqeuclidean")
    scale = float(np.median(distances[np.triu_indices(len(images), 1)]))
    scale = max(scale * bandwidth, 1e-8)
    kernel = np.exp(-distances / scale)
    prior = labels.mean(axis=0)
    weights = np.linalg.solve(kernel + ridge * np.eye(len(images)), labels - prior)
    return images, weights, prior, scale


def predict_points(images, model):
    reference, weights, prior, scale = model
    distances = cdist(images, reference, metric="sqeuclidean")
    return (prior + np.exp(-distances / scale) @ weights).astype(np.float32)


def save_models(path, models):
    names = ("rgb", "weights", "prior", "scale")
    np.savez_compressed(path, **{
        f"{task}_{name}": value
        for task, model in models.items()
        for name, value in zip(names, model, strict=True)
    })


def estimate(path, task, rgb):
    with np.load(path) as saved:
        model = tuple(saved[f"{task}_{name}"] for name in ("rgb", "weights", "prior", "scale"))
    return predict_points(image_features(rgb)[None], model)[0]


if __name__ == "__main__":
    pose = np.array([0, 0, 0, 1, 0, 0, 0] * 2, dtype=np.float32)
    np.testing.assert_allclose(relative_points(pose, [0.01, 0.02, -0.04], "T3"), [0.01, -0.02, 0.04])
    pose[7] = 0.20
    np.testing.assert_allclose(relative_points(pose, [0.21, 0.02, -0.04], "T5"), [0.01, -0.02, 0.04], atol=1e-8)
    print("TCP relative position and task hand checked.")
