"""Append measured dual-arm EE poses and expand the base policy's state input."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ee_actions import EE_STATE_NAMES, JointToEE
from kinematics import build_rby
from prepare_dataset import STATE, append_observations, read_json, state_column, write_json


def prepare_data(source, output, raw_root):
    (data_path,) = source.glob("data/*/*.parquet")
    data = pq.read_table(data_path)
    state = np.asarray(data[STATE].to_pylist(), dtype=np.float32)
    assert state.shape == (188466, 22)
    encoder = JointToEE(build_rby())
    added = np.stack([encoder.pose_features(row[:14]) for row in state])
    (episodes_path,) = source.glob("meta/episodes/*/*.parquet")
    episodes = pq.read_table(episodes_path, columns=["episode_index", "dataset_from_index", "dataset_to_index"]).to_pylist()
    assert len(episodes) == 500
    max_error = 0.0
    for task in range(1, 11):
        folder = raw_root / f"T{task}"
        manifest = read_json(folder / "oracle/meta/keyboard_episodes.json")
        for record, bounds in zip(manifest, episodes[(task - 1) * 50:task * 50], strict=True):
            raw = folder / "oracle_raw" / f"episode-{record['raw_episode_id']}"
            assert 0 <= read_json(raw / "initial_state.json")["layout"]["seed"] <= 9999
            with np.load(raw / "trajectory.npz", allow_pickle=False) as trajectory:
                tcp = trajectory["observation.ee_pose"]
            first, end = bounds["dataset_from_index"], bounds["dataset_to_index"]
            assert len(tcp) == end - first
            for index in (0, len(tcp) // 2, len(tcp) - 1):
                expected = []
                for start in (7, 0):  # Archive TCP is left/right, new state is right/left.
                    pose = tcp[index, start:start + 7]
                    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                    expected.extend([*pose[:3], *rotation[:, 0], *rotation[:, 1]])
                error = float(np.max(np.abs(added[first + index] - expected)))
                max_error = max(max_error, error)
                np.testing.assert_allclose(added[first + index], expected, atol=2e-5, rtol=0)
    with tempfile.TemporaryDirectory(prefix=".ee-state-", dir=output.parent) as temporary:
        derived = Path(temporary) / "dataset"
        append_observations(source, derived, added, EE_STATE_NAMES)
        write_json(derived / "ee_state_validation.json", dict(
            episodes=500, frames=len(state), old_state_dim=22, new_state_dim=40,
            action_dim=20, reference="robot base", source="measured observation joint positions",
            archive_pose_checks=1500, maximum_archive_pose_component_error=max_error,
        ))
        derived.rename(output)
    print(f"Validated state 40, action 20, 500 episodes; archive FK max component error {max_error:.8g}", flush=True)


def prepare_without_relative(source, output):
    """Keep measured state16 + current EE18; remove the six estimated-goal features."""
    (data_path,) = source.glob("data/*/*.parquet")
    (episode_path,) = source.glob("meta/episodes/*/*.parquet")
    data, episodes = pq.read_table(data_path), pq.read_table(episode_path)
    original = np.asarray(data[STATE].to_pylist(), dtype=np.float32)
    assert original.shape == (188466, 40) and episodes.num_rows == 500
    keep = np.r_[0:16, 22:40]
    selected = original[:, keep]
    info = read_json(source / "meta/info.json")
    names = info["features"][STATE]["names"]
    assert all(name.startswith("first_grasp_") for name in names[16:22])
    assert names[22:] == EE_STATE_NAMES
    encoder = JointToEE(build_rby())
    samples = np.unique(np.linspace(0, len(selected) - 1, 100, dtype=int))
    for index in samples:
        np.testing.assert_allclose(encoder.pose_features(selected[index, :14]), selected[index, 16:], atol=2e-5, rtol=0)
    with tempfile.TemporaryDirectory(prefix=".state34-", dir=output.parent) as temporary:
        derived = Path(temporary) / "dataset"
        shutil.copytree(source / "meta", derived / "meta")
        (derived / "videos").symlink_to((source / "videos").resolve(), target_is_directory=True)
        target = derived / data_path.relative_to(source)
        target.parent.mkdir(parents=True)
        pq.write_table(state_column(data, STATE, selected), target)
        info["features"][STATE].update(shape=[34], names=[names[i] for i in keep])
        write_json(derived / "meta/info.json", info)
        stats = read_json(source / "meta/stats.json")
        for key, values in stats[STATE].items():
            if key != "count":
                assert len(values) == 40
                stats[STATE][key] = [values[i] for i in keep]
                column = f"stats/{STATE}/{key}"
                values_by_episode = np.asarray(episodes[column].to_pylist())[:, keep]
                episodes = state_column(episodes, column, values_by_episode)
        write_json(derived / "meta/stats.json", stats)
        pq.write_table(episodes, derived / episode_path.relative_to(source))
        restored = pq.read_table(target)
        np.testing.assert_array_equal(restored[STATE].to_pylist(), selected)
        assert restored.drop([STATE]).equals(data.drop([STATE]))
        write_json(derived / "ee_state_validation.json", dict(
            episodes=500, frames=len(selected), old_state_dim=40, new_state_dim=34, action_dim=20,
            reference="robot base", removed_features=names[16:22], current_pose_fk_checks=len(samples),
            state_source="measured joint/gripper positions; current EE from forward kinematics",
            goal_estimator_required=False, actions_and_other_columns_identical=True,
            videos_reused_by_symlink=True,
        ))
        derived.rename(output)
    print("Prepared state34: measured state16 + current dual EE18; goal-relative features removed.", flush=True)


def prepare_base(output, state_dim=40, retained_columns=22):
    source = Path(snapshot_download("lerobot/smolvla_base", local_files_only=True))
    weights = load_file(source / "model.safetensors", device="cpu")
    key = "model.state_proj.weight"
    original = weights[key]
    assert original.shape == (960, 32)
    expanded = original.new_zeros((original.shape[0], state_dim))
    expanded[:, :retained_columns] = original[:, :retained_columns]
    weights[key] = expanded
    generator = torch.Generator().manual_seed(1000)
    old_state = torch.randn((3, 32), generator=generator, dtype=original.dtype)
    old_state[:, retained_columns:] = 0
    new_state = torch.randn((3, state_dim), generator=generator, dtype=original.dtype)
    new_state[:, :retained_columns] = old_state[:, :retained_columns]
    bias = weights["model.state_proj.bias"]
    torch.testing.assert_close(torch.nn.functional.linear(old_state, original, bias),
                               torch.nn.functional.linear(new_state, expanded, bias))
    with tempfile.TemporaryDirectory(prefix=".ee-base-", dir=output.parent) as temporary:
        derived = Path(temporary) / "pretrained_model"
        derived.mkdir()
        for file in source.iterdir():
            if file.suffix == ".json":
                shutil.copy2(file, derived / file.name)
            elif file.suffix == ".safetensors" and file.name != "model.safetensors":
                (derived / file.name).symlink_to(file.resolve())
        config = read_json(derived / "config.json")
        config["max_state_dim"] = state_dim
        config["input_features"][STATE]["shape"] = [state_dim]
        write_json(derived / "config.json", config)
        save_file(weights, derived / "model.safetensors", metadata={"format": "pt"})
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as before, \
                safe_open(derived / "model.safetensors", framework="pt", device="cpu") as after:
            assert set(before.keys()) == set(after.keys())
            for name in before.keys():
                if name != key:
                    assert torch.equal(before.get_tensor(name), after.get_tensor(name)), name
        write_json(derived / "ee_state_initialization.json", dict(
            source="lerobot/smolvla_base", source_snapshot=source.name,
            changed_tensor=key, old_shape=list(original.shape), new_shape=list(expanded.shape),
            retained_active_columns=retained_columns, new_observation_weights="zero initialized",
            initial_projection_equivalent=True, other_weights_identical=True,
        ))
        derived.rename(output)
    print(f"Expanded SmolVLA state projection to {state_dim}; retained {retained_columns} original inputs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--without-relative", action="store_true", help="Derive state34 from an existing state40 dataset")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dimension = 34 if args.without_relative else 40
    if not (args.output / "dataset").exists():
        if args.without_relative:
            prepare_without_relative(args.source, args.output / "dataset")
        else:
            prepare_data(args.source, args.output / "dataset", args.raw_root)
    base = args.output / f"smolvla_base_state{dimension}"
    if not base.exists():
        prepare_base(base, dimension, 16 if args.without_relative else 22)
    config_path = args.source.parent / "training_config.json" if args.without_relative else args.source.parent / "smolvla_ee_t1_t10/checkpoints/025000/pretrained_model/train_config.json"
    config = read_json(config_path)
    config["dataset"].update(repo_id=f"local/RBY1-T1-T10-EE-State{dimension}", root=str((args.output / "dataset").resolve()))
    config["policy"]["input_features"][STATE]["shape"] = [dimension]
    config["policy"].update(max_state_dim=dimension, pretrained_path=str(base.resolve()))
    config.update(output_dir=str((args.output / f"smolvla_ee_state{dimension}_t1_t10").resolve()), resume=False, checkpoint_path=None)
    write_json(args.output / "training_config.json", config)
    print(f"Prepared state{dimension} training config with the source experiment's learning settings.", flush=True)
