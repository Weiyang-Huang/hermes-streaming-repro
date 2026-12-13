#!/bin/bash
#SBATCH --job-name=hermes-prep
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=%x-%j.out
# CPU-only: installs the environment and downloads the model and data (~110 GB on disk).
# Safe to resubmit: every step skips work that is already done.
# Submit from the repo root:  BASE=/path/with/space sbatch slurm/prepare.sbatch
set -euo pipefail

BASE=${BASE:?set BASE to a directory with ~150 GB free}
HERMES_COMMIT=8d699b16a6bedb9086c1b39ec4253c6a1d1ce789
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
mkdir -p "$BASE"/{bin,raw/ovo,raw/sb}
cd "$BASE"
export HF_HOME=$BASE/hf_cache UV_CACHE_DIR=$BASE/uv_cache PATH=$BASE/bin:$PATH

echo "[1/6] uv + Python env  $(date)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BASE/bin" INSTALLER_NO_MODIFY_PATH=1 sh
[ -d HERMES ] || git clone https://github.com/haowei-freesky/HERMES.git
git -C HERMES fetch -q origin "$HERMES_COMMIT" 2>/dev/null || true
git -C HERMES checkout -q "$HERMES_COMMIT"
[ -x venv/bin/python ] || uv venv --python 3.12 venv
uv pip install --python venv/bin/python -q -r HERMES/requirements_qwen.txt
venv/bin/python -c "import torch, transformers, decord; print('torch', torch.__version__, 'transformers', transformers.__version__)"

echo "[2/6] Qwen2.5-VL-7B-Instruct  $(date)"
venv/bin/hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir HERMES/models/Qwen2.5-VL-7B-Instruct

echo "[3/6] OVO-Bench source videos (~46 GB download)  $(date)"
mkdir -p HERMES/data/ovobench/videos
if [ ! -f raw/ovo/.extracted ]; then
  venv/bin/hf download JoeLeelyf/OVO-Bench --repo-type dataset --include "src_videos.tar.part*" --local-dir raw/ovo
  cat raw/ovo/src_videos.tar.part* | tar -x -C HERMES/data/ovobench/videos
  touch raw/ovo/.extracted && rm -f raw/ovo/src_videos.tar.part*
fi

echo "[4/6] StreamingBench real-time videos 1-100 (~18 GB download)  $(date)"
mkdir -p HERMES/data/streamingbench/videos
for part in "1-50" "51-100"; do
  f="Real-Time Visual Understanding_${part}.zip"
  if [ ! -f "raw/sb/.done_${part}" ]; then
    venv/bin/hf download mjuicem/StreamingBench "$f" --repo-type dataset --local-dir raw/sb
    venv/bin/python -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "raw/sb/$f" HERMES/data/streamingbench/videos
    touch "raw/sb/.done_${part}" && rm -f "raw/sb/$f"
  fi
done

echo "[5/6] Point annotations at the downloaded videos  $(date)"
venv/bin/python "$REPO/tools/fix_annotations.py" "$BASE/HERMES"

echo "[6/6] Speed patch + OVO-Bench stratified subset (25 per task, seed 0)  $(date)"
venv/bin/python "$REPO/tools/speed_patch.py" "$BASE/HERMES"
OVO=HERMES/data/ovobench/ovobench_realtime_backeward.json
[ -f "${OVO%.json}.full.json" ] || cp "$OVO" "${OVO%.json}.full.json"
venv/bin/python "$REPO/tools/make_subset.py" "${OVO%.json}.full.json" "$OVO" --per-task 25 --seed 0
echo "DONE $(date)"
