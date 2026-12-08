"""Estimate the first grasp axes and express them in the current TCP frame."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from grasp_point import FIRST_HAND, fit_points, predict_points


XX = (0, 1, 2, 0, 0, 1)
YY = (0, 1, 2, 1, 2, 2)
FEATURE_NAMES = ["first_grasp_line_" + axis for axis in ("xx", "yy", "zz", "xy", "xz", "yz")]
FEATURE_NAMES += ["first_grasp_approach_" + axis for axis in "xyz"]
LOGMAP_FEATURE_NAMES = ["first_grasp_rotvec_" + axis for axis in "xyz"]


def rotation_from_wxyz(wxyz):
    return Rotation.from_quat(wxyz[..., [1, 2, 3, 0]])


def grasp_axes(rotation):
    matrix = rotation.as_matrix()
    return np.stack((matrix[..., :, 0], -matrix[..., :, 2]), axis=-2)


def ketchup_features(image):
    # ponytail: fixed reset-camera crop for the T3 table; recalibrate if its framing changes.
    height, width = image.shape[:2]
    if (height, width) != (480, 640):
        raise ValueError(f"Unexpected head image resolution: {(height, width)}")
    bottom, top = 369, 235
    left, right = 68, 213
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_RGB2HSV)
    hue, saturation, value = np.moveaxis(hsv, -1, 0)
    mask = ((hue < 12) | (hue > 171)) & (saturation > 122) & (value > 35)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count == 1:
        return np.zeros(35 * 21, dtype=np.float32)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y = np.rint(centers[component] + (left, top)).astype(int)
    body = np.zeros((height, width), dtype=np.float32)
    body[top:bottom, left:right] = labels == component
    return cv2.resize(body[y - 24 : y + 24, x - 42 : x + 42], (35, 21)).reshape(-1)


def fit_axes(task, features, labels):
    """The T3 bottle yaws. Other first-grasp orientations are fixed by the oracle."""
    nominal = grasp_axes(labels.mean())
    if task != "T3":
        return nominal, None
    closing = grasp_axes(labels)[:, 0, :]
    yaw = np.arctan2(closing[:, 1], closing[:, 0])
    target = np.column_stack((np.cos(2 * yaw), np.sin(2 * yaw)))
    valid = np.any(features, axis=1)
    return nominal, fit_points(features[valid], target[valid], bandwidth=0.7, ridge=0.035)


def predict_axes(features, model):
    nominal, silhouette = model
    prediction = np.broadcast_to(nominal, (len(features), 2, 3)).copy()
    if silhouette is not None:
        valid = np.any(features, axis=1)
        coeff = predict_points(features[valid], silhouette)
        yaw = np.arctan2(coeff[:, 1], coeff[:, 0]) / 2
        closing = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
        approach = nominal[1]
        closing -= (closing @ approach)[:, None] * approach
        prediction[valid, 0, :] = closing / np.linalg.norm(closing, axis=1, keepdims=True)
    return prediction


def _relative_axes(tcp_poses, axes, task):
    start = 7 if FIRST_HAND[task] == "right" else 0
    hand = rotation_from_wxyz(tcp_poses[..., start + 3 : start + 7]).inv()
    # Match relative_points: x closes the fingers, +z is the direction of approach.
    closing = hand.apply(axes[0]) * [1, -1, -1]
    approach = hand.apply(axes[1]) * [1, -1, -1]
    return closing, approach


def relative_rotation(tcp_poses, axes, task):
    closing, approach = _relative_axes(tcp_poses, axes, task)
    # The two signs of the finger-closing axis denote the same line.
    line = closing[..., XX] * closing[..., YY]
    return np.concatenate((line, approach), axis=-1).astype(np.float32)


def relative_logmap(tcp_poses, axes, task):
    """Return the shortest symmetric grasp rotation in TCP-frame radians."""
    closing, approach = _relative_axes(tcp_poses, axes, task)
    # Use the same tie-break for either input sign of the closing axis.
    largest = np.argmax(np.abs(closing), axis=-1, keepdims=True)
    closing *= np.sign(np.take_along_axis(closing, largest, axis=-1))
    matrix = np.stack((closing, np.cross(approach, closing), approach), axis=-1)
    original = Rotation.from_matrix(matrix).as_rotvec()
    flipped = Rotation.from_matrix(matrix * [-1, -1, 1]).as_rotvec()
    use_original = np.linalg.norm(original, axis=-1) <= np.linalg.norm(flipped, axis=-1)
    return np.where(use_original[..., None], original, flipped).astype(np.float32)


def save_rotation_models(path, models):
    nominal = {f"{task}_axes": model[0] for task, model in models.items()}
    np.savez_compressed(path, **nominal, **dict(zip(("features", "weights", "prior", "scale"), models["T3"][1], strict=True)))


def estimate_rotation(path, task, image):
    with np.load(path) as saved:
        nominal = saved[f"{task}_axes"]
        if task != "T3":
            return nominal
        model = tuple(saved[name] for name in ("features", "weights", "prior", "scale"))
    return predict_axes(ketchup_features(image)[None], (nominal, model))[0]


if __name__ == "__main__":
    hand = np.array([0, 0, 0, 1, 0, 0, 0] * 2, dtype=np.float32)
    aligned = grasp_axes(Rotation.identity())
    result = relative_rotation(hand, aligned, "T3")
    np.testing.assert_allclose(result, [1, 0, 0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(result, relative_rotation(hand, aligned * [[-1], [1]], "T3"))
    turned = grasp_axes(Rotation.from_euler("z", 90, degrees=True))
    np.testing.assert_allclose(relative_rotation(hand, turned, "T3"), [0, 1, 0, 0, 0, 0, 0, 0, 1], atol=1e-7)
    np.testing.assert_allclose(relative_logmap(hand, aligned, "T3"), [0, 0, 0])
    tilted = grasp_axes(Rotation.from_euler("x", 30, degrees=True))
    np.testing.assert_allclose(relative_logmap(hand, tilted, "T3"), [np.pi / 6, 0, 0], atol=1e-7)
    for axes in (aligned, turned, tilted):
        result = relative_logmap(np.stack((hand, hand)), axes, "T3")
        assert result.shape == (2, 3) and result.dtype == np.float32
        np.testing.assert_allclose(result, relative_logmap(np.stack((hand, hand)), axes * [[-1], [1]], "T3"))
    flipped_native = grasp_axes(Rotation.from_euler("z", 180, degrees=True))
    np.testing.assert_allclose(relative_logmap(hand, flipped_native, "T3"), [0, 0, 0], atol=1e-7)
    print("Relative rotation, logarithm map and 180-degree closing-axis symmetry checked.")
