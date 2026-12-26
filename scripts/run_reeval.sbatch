#!/bin/bash
#SBATCH --job-name=ssgine-reeval
#SBATCH --account=perun26011485
#SBATCH --qos=perun26011485
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/ssgine-reeval-%j.log

set -e
cd /mnt/scratch/aljake626/ss_gine_review
export HF_HOME=/mnt/scratch/aljake626/ss_gine_review/data/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi
.venv/bin/python -u run_unified_reeval.py --results_root results --nats_path data/NATS-tss-v1_0-3ffb9-simple --seeds 42 43 44 45 46
