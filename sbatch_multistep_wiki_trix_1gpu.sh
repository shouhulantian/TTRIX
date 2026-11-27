#!/bin/bash
#SBATCH --partition=slowlane
#SBATCH --output=%u_job_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=06:00:00

# TRIX multi-step eval wrapper on WIKI *_extra_Temporal variants (seed 0/1/2).
# Usage:  sbatch --job-name=<name> sbatch_multistep_wiki_trix_1gpu.sh <CFG> <DATASET>
set -euo pipefail
CFG="$1"
DATASET="$2"
BS=16

echo "[sbatch] node=$(hostname) job=$SLURM_JOB_ID cfg=$CFG dataset=$DATASET"
echo "[sbatch] start: $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if command -v module >/dev/null 2>&1; then
    module purge
    module load Miniconda3 2>/dev/null && source "${EBROOTMINICONDA3}/bin/activate" && conda activate ultra_env
fi
export PATH="/mnt/nfs/home/ac139229/.conda/envs/ultra_env/bin:${PATH}"
export OMP_NUM_THREADS=16
export PYTHONUNBUFFERED=1
cd /mnt/nfs/home/ac139229/jiaxin/git/git/TTRIX
MASTER_PORT=$((29500 + RANDOM % 1000))
python -m torch.distributed.launch --nproc_per_node=1 --master_port=$MASTER_PORT src/run_entity.py \
    -c "config/${CFG}" \
    --dataset "${DATASET}" --batch_size ${BS} --epochs 0 --bpe null \
    --gpus [0]
echo "[sbatch] end: $(date -Is)"
