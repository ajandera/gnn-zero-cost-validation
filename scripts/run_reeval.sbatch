#!/bin/bash
#SBATCH --job-name=ssgine-reeval
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --qos=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/ssgine-reeval-%j.log

set -e
cd ${SLURM_SUBMIT_DIR:-$PWD}
export HF_HOME=${SLURM_SUBMIT_DIR:-$PWD}/data/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi
python -u scripts/run_unified_reeval.py --results_root results --nats_path data/NATS-tss-v1_0-3ffb9-simple --seeds 42 43 44 45 46
