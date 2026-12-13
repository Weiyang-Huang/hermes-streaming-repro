#!/bin/bash
#SBATCH --job-name=hermes-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH --output=%x-%j.out
# HERMES defaults with Qwen2.5-VL-7B: 0.5 fps, kv_size 6000; one HERMES process per GPU.
# Submit from the repo root:  BASE=/same/as/prepare DATASETS="ovobench streamingbench" sbatch slurm/run_eval.sbatch
set -euo pipefail

BASE=${BASE:?set BASE to the directory used by prepare.sbatch}
DATASETS=${DATASETS:-"ovobench streamingbench"}
NCHUNKS=$(nvidia-smi -L | wc -l)
cd "$BASE/HERMES"
source "$BASE/venv/bin/activate"
export PYTHONPATH=$PWD HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "chunks=$NCHUNKS  HERMES $(git rev-parse HEAD)"
for ds in $DATASETS; do
  echo "===== $ds start $(date)"
  t0=$(date +%s)
  python video_qa/run_infer.py --num_chunks "$NCHUNKS" --model qwen2.5_vl_7b --dataset "$ds" \
    --sample_fps 0.5 --kv_size 6000
  echo "===== $ds wall_seconds=$(( $(date +%s) - t0 ))"
done
