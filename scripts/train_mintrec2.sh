#!/usr/bin/env bash
set -eu
# Set DATA_ROOT to the parent of the two dataset directories.
: "${DATA_ROOT:?Set DATA_ROOT to the dataset parent directory}"
project_dir=$(cd "$(dirname "$0")/.." && pwd)
python "$project_dir/train.py" --dataset MIntRec2.0 --dataset_path "$DATA_ROOT" \
    --gen_cond per_source --modality t_a_v_ --diag_families conf,epi,rel,mag \
    --seed "${SEED:-1}" "$@"
