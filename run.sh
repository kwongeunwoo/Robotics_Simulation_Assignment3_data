#!/usr/bin/env bash
set -euo pipefail
bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="${RBY1_TRANSFER_ROOT:-$HOME/lightwheel_rby1_transfer}"
project="$(cd -- "$project" && pwd)"
export RBY1_TRANSFER_ROOT="$project" PYTHONDONTWRITEBYTECODE=1
code="$bundle/code/RBY1_SmolVLA_상대위치/object_tracking"
cd "$project"
case "${1:-}" in
  check)
    ./run_python.sh "$code/ee_actions.py"
    ./run_python.sh "$code/eval_ee.py" --check
    ./run_python.sh "$code/train_master_fp32.py" --check
    ./run_python.sh "$bundle/prepare_training.py" --check
    ;;
  eval)
    task="${2:?Usage: bash run.sh eval T7 [episodes]}"
    ./run_python.sh "$code/eval_ee.py" --ee-mode direct --task "$task" \
      --policy-path "$bundle/model/pretrained_model" --n-action-steps 50 \
      --episodes "${3:-50}" --alpha .45 --output "$bundle/runs/evaluation"
    ;;
  eval-all)
    for task in T7 T1 T2 T3 T4 T5 T6 T8 T9 T10; do
      bash "$bundle/run.sh" eval "$task"
    done
    ./run_python.sh vla_lab/scripts/eval_summary.py --output "$bundle/runs/evaluation"
    ./run_python.sh vla_lab/scripts/failure_analysis.py --eval "$bundle/runs/evaluation"
    ;;
  prepare|train)
    videos="${2:?Usage: bash run.sh prepare|train /path/to/original/merged/videos}"
    ./run_python.sh "$bundle/prepare_training.py" --videos "$videos"
    if [[ "$1" == train ]]; then
      ./run_python.sh vla_lab/scripts/vram_monitor.py --out "$bundle/work/training_vram.csv" -- \
        ./run_python.sh "$code/train_master_fp32.py" --max-vram-gb 7.0 -- \
        "--config_path=$bundle/work/training_config.json"
    fi
    ;;
  *) printf 'Usage: bash run.sh {check|eval TASK [episodes]|eval-all|prepare VIDEOS|train VIDEOS}\n' >&2; exit 2 ;;
esac
