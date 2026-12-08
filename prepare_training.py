"""Check the share bundle and its original camera videos, then prepare retraining."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "code/RBY1_SmolVLA_상대위치/object_tracking"),
                str(ROOT / "code/RBY1_SmolVLA_상대위치")]


def check_videos(videos):
    videos = videos.expanduser().resolve(strict=True)
    expected = json.loads((ROOT / "configs/video_files.json").read_text())
    for name, size in expected.items():
        path = videos / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"The matching training video is missing or has a different size (run git lfs pull): {path}")
    print(f"PASS: {len(expected)} original camera videos, {sum(expected.values()):,} bytes.")
    return videos


def check():
    import numpy as np
    import pyarrow.parquet as pq
    from safetensors import safe_open
    from ee_actions import JointToEE
    from kinematics import build_rby

    dataset = ROOT / "data/dataset"
    info = json.loads((dataset / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"]) == (500, 188466)
    assert info["features"]["observation.state"]["shape"] == [34]
    assert info["features"]["action"]["shape"] == [20]
    tables = [pq.read_table(p, columns=["observation.state", "action"])
              for p in sorted((dataset / "data").rglob("*.parquet"))]
    assert sum(table.num_rows for table in tables) == info["total_frames"]
    encoder = JointToEE(build_rby())
    for table in tables:
        for index in np.unique(np.linspace(0, table.num_rows - 1, 25, dtype=int)):
            state = np.asarray(table["observation.state"][int(index)].as_py())
            action = np.asarray(table["action"][int(index)].as_py())
            assert state.shape == (34,) and action.shape == (20,)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            np.testing.assert_allclose(encoder.pose_features(state[:14]), state[16:], atol=2e-5, rtol=0)
    model = ROOT / "model/pretrained_model"
    config = json.loads((model / "config.json").read_text())
    assert config["input_features"]["observation.state"]["shape"] == [34]
    assert config["output_features"]["action"]["shape"] == [20]
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as weights:
        assert weights.get_slice("model.state_proj.weight").get_shape() == [960, 34]
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in json.loads((model / name).read_text())["steps"]:
            if step.get("state_file"):
                assert (model / step["state_file"]).is_file()
    if (dataset / "videos").exists():
        check_videos(dataset / "videos")
    print("PASS: 500 demos, state34/action20, current-EE FK, model and normalizer files; CPU only.")


def prepare(videos):
    from prepare_ee_state import prepare_base

    videos = check_videos(videos)
    link = ROOT / "data/dataset/videos"
    if link.is_symlink():
        if link.resolve() != videos:
            raise ValueError(f"Existing videos link points elsewhere: {link}")
    elif link.exists():
        if link.resolve() != videos:
            raise FileExistsError(link)
    else:
        link.symlink_to(videos, target_is_directory=True)
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    base = work / "smolvla_base_state34"
    if not base.exists():
        prepare_base(base, 34, 16)
    config = json.loads((ROOT / "configs/training_config.json").read_text())
    config["dataset"]["root"] = str(link.parent)
    config["policy"]["pretrained_path"] = str(base)
    config["output_dir"] = str(ROOT / "runs/training")
    (work / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print("Prepared original camera videos, SmolVLA initialization, and portable training configuration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--videos", type=Path)
    args = parser.parse_args()
    if args.check:
        check()
    else:
        prepare(args.videos)
