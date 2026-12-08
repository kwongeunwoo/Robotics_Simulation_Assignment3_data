"""Convert the archived oracle arm targets to EE targets and retain every observation."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ee_actions import ACTION_NAMES, JointToEE
from kinematics import build_rby
from lerobot.datasets.compute_stats import get_feature_stats
from prepare_dataset import read_json, state_column, write_json


def prepare(source, output):
    (data_path,) = source.glob("data/*/*.parquet")
    (episodes_path,) = source.glob("meta/episodes/*/*.parquet")
    data, episodes = pq.read_table(data_path), pq.read_table(episodes_path)
    original = np.array(data["action"].to_pylist(), dtype=np.float32)
    assert original.shape == (188466, 16) and episodes.num_rows == 500
    converter = JointToEE(build_rby())
    encoded = np.stack([converter.encode(action) for action in original])
    assert encoded.shape == (len(original), 20) and np.isfinite(encoded).all()
    np.testing.assert_array_equal(encoded[:, -2:], original[:, -2:])
    bounds = episodes.select(["dataset_from_index", "dataset_to_index"]).to_pylist()
    by_episode = [
        get_feature_stats(encoded[row["dataset_from_index"]:row["dataset_to_index"]], axis=0, keepdims=False)
        for row in bounds
    ]
    stats = get_feature_stats(encoded, axis=0, keepdims=False)
    with tempfile.TemporaryDirectory(prefix=".ee-data-", dir=output.parent) as directory:
        dataset = Path(directory) / "dataset"
        shutil.copytree(source / "meta", dataset / "meta")
        (dataset / "videos").symlink_to((source / "videos").resolve(), target_is_directory=True)
        target = dataset / data_path.relative_to(source)
        target.parent.mkdir(parents=True)
        pq.write_table(state_column(data, "action", encoded), target)
        info_path = dataset / "meta/info.json"
        info = read_json(info_path)
        info["features"]["action"].update(shape=[20], names=ACTION_NAMES)
        write_json(info_path, info)
        stats_path = dataset / "meta/stats.json"
        metadata = read_json(stats_path)
        metadata["action"] = {key: value.tolist() for key, value in stats.items()}
        write_json(stats_path, metadata)
        for key in stats:
            episodes = state_column(episodes, f"stats/action/{key}", np.array([row[key] for row in by_episode]))
        pq.write_table(episodes, dataset / episodes_path.relative_to(source))
        restored = pq.read_table(target)
        assert restored.drop(["action"]).equals(data.drop(["action"]))
        np.testing.assert_array_equal(restored["action"].to_pylist(), encoded)
        dataset.rename(output)
    print(f"EE dataset: 500 oracle episodes, {len(encoded)} rows, 22-D state, 20-D action", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
