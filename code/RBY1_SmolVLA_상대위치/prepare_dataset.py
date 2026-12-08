"""Append a vision-estimated initial grasp point in TCP coordinates to baseline state."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from grasp_point import FEATURE_NAMES, FIRST_HAND, fit_points, image_features, predict_points
from grasp_point import relative_points, save_models, target_xyz
from lerobot.datasets.compute_stats import get_feature_stats
from rby1_format import action16, state16


STATE = "observation.state"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def task_records(task_dir, task, state, actions, index_rows, target=target_xyz, features=image_features):
    images, points, poses, seeds, bounds = [], [], [], [], []
    manifest = read_json(task_dir / "oracle/meta/keyboard_episodes.json")
    assert len(manifest) == len(index_rows) == 50, task
    for raw, row in zip(manifest, index_rows, strict=True):
        start, end = (row[key] for key in ("dataset_from_index", "dataset_to_index"))
        raw_dir = task_dir / "oracle_raw" / f"episode-{raw['raw_episode_id']}"
        seed = read_json(raw_dir / "initial_state.json")["layout"]["seed"]
        assert 0 <= seed <= 9999 and seed not in seeds, (task, seed)
        assert not raw["resampled"] and raw["frames"] == end - start, raw_dir
        meta = read_json(raw_dir / "episode.json")
        names = meta["joint_names"]
        with np.load(raw_dir / "trajectory.npz") as trajectory:
            raw_state = state16(trajectory[STATE], names)
            raw_actions = action16(trajectory["action"], names)
            np.testing.assert_array_equal(raw_state, state[start:end], err_msg=str(raw_dir))
            np.testing.assert_array_equal(raw_actions, actions[start:end], err_msg=str(raw_dir))
            tcp = trajectory["observation.ee_pose"]
        with Image.open(raw_dir / "first_person/000000.png") as image:
            images.append(features(np.asarray(image.convert("RGB"))))
        points.append(target(raw_actions, tcp, task))
        poses.append(tcp)
        seeds.append(seed)
        bounds.append(slice(start, end))
    return np.stack(images), np.stack(points), poses, np.array(seeds), bounds


def summarize_errors(estimate, priors, labels):
    errors = np.linalg.norm(estimate - labels, axis=1) * 100
    prior_errors = np.linalg.norm(priors - labels, axis=1) * 100
    return {
        "median_cm": round(float(np.median(errors)), 3),
        "p90_cm": round(float(np.quantile(errors, 0.9)), 3),
        "mean_cm": round(float(errors.mean()), 3),
        "mean_prior_error_cm": round(float(prior_errors.mean()), 3),
        "episodes": len(labels),
    }


def state_column(table, name, values):
    index = table.schema.get_field_index(name)
    return table.set_column(index, table.schema.field(index), pa.array(values.tolist(), type=table.schema.field(index).type))


def append_observations(baseline, derived, added, feature_names):
    (data_path,) = baseline.glob("data/*/*.parquet")
    (episodes_path,) = baseline.glob("meta/episodes/*/*.parquet")
    data = pq.read_table(data_path)
    episodes = pq.read_table(episodes_path)
    original = np.array(data[STATE].to_pylist(), dtype=np.float32)
    assert added.shape == (len(original), len(feature_names)) and np.isfinite(added).all()
    expanded = np.concatenate((original, added), axis=1)

    shutil.copytree(baseline / "meta", derived / "meta")
    (derived / "videos").symlink_to((baseline / "videos").resolve(), target_is_directory=True)
    new_data = derived / data_path.relative_to(baseline)
    new_data.parent.mkdir(parents=True)
    pq.write_table(state_column(data, STATE, expanded), new_data)

    info = read_json(derived / "meta/info.json")
    info["features"][STATE]["shape"] = [expanded.shape[1]]
    info["features"][STATE]["names"] += feature_names
    write_json(derived / "meta/info.json", info)
    stats = read_json(derived / "meta/stats.json")
    added_stats = get_feature_stats(added, axis=0, keepdims=False)
    for key, value in added_stats.items():
        if key != "count":
            stats[STATE][key] += value.tolist()
    write_json(derived / "meta/stats.json", stats)

    bounds = episodes.select(["dataset_from_index", "dataset_to_index"]).to_pylist()
    episode_stats = [
        get_feature_stats(added[row["dataset_from_index"] : row["dataset_to_index"]], axis=0, keepdims=False)
        for row in bounds
    ]
    for key in added_stats:
        if key != "count":
            column = f"stats/{STATE}/{key}"
            values = [old + new[key].tolist() for old, new in zip(episodes[column].to_pylist(), episode_stats, strict=True)]
            episodes = state_column(episodes, column, np.array(values))
    pq.write_table(episodes, derived / episodes_path.relative_to(baseline))

    result = pq.read_table(new_data)
    np.testing.assert_array_equal(np.array(result[STATE].to_pylist(), dtype=np.float32), expanded)
    assert result.drop([STATE]).equals(data.drop([STATE]))


def prepare(raw_root, baseline, output):
    (data_path,) = baseline.glob("data/*/*.parquet")
    (episodes_path,) = baseline.glob("meta/episodes/*/*.parquet")
    data = pq.read_table(data_path)
    episodes = pq.read_table(episodes_path)
    state = np.array(data[STATE].to_pylist(), dtype=np.float32)
    actions = np.array(data["action"].to_pylist(), dtype=np.float32)
    assert state.shape == actions.shape == (188466, 16)
    rows = episodes.select(["episode_index", "dataset_from_index", "dataset_to_index"]).to_pylist()
    assert [row["episode_index"] for row in rows] == list(range(len(rows)))
    assert len(rows) == 500
    relative = np.full((len(state), 3), np.nan, dtype=np.float32)
    models = {}
    validation = {}
    for index, task in enumerate(FIRST_HAND):
        records = rows[index * 50 : (index + 1) * 50]
        images, points, poses, seeds, bounds = task_records(raw_root / task, task, state, actions, records)
        estimates = np.empty_like(points)
        priors = np.empty_like(points)
        for fold in range(5):
            held_out = seeds % 5 == fold
            model = fit_points(images[~held_out], points[~held_out])
            estimates[held_out] = predict_points(images[held_out], model)
            priors[held_out] = model[2]
        models[task] = fit_points(images, points)
        validation[task] = summarize_errors(estimates, priors, points)
        for episode, target, frames in zip(poses, estimates, bounds, strict=True):
            relative[frames] = relative_points(episode, target, task)
        print(task, validation[task], flush=True)

    with tempfile.TemporaryDirectory(prefix=".relative-pos-", dir=output.parent) as temp_dir:
        derived = Path(temp_dir) / "dataset"
        append_observations(baseline, derived, relative, FEATURE_NAMES)
        save_models(derived / "grasp_point_rgb.npz", models)
        write_json(derived / "grasp_point_validation.json", validation)
        derived.rename(output)
    print(f"Prepared {len(rows)} episodes and {len(state)} frames in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}")
    prepare(args.raw_root, args.baseline, args.output)
