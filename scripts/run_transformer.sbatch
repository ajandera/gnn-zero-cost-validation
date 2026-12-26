#!/bin/bash
#SBATCH --job-name=ssgine-trans
#SBATCH --account=perun26011485
#SBATCH --qos=perun26011485
#SBATCH --partition=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd /mnt/scratch/aljake626/ss_gine_review
export HF_HOME="$PWD/data/hf_cache"
export OMP_NUM_THREADS=8
nvidia-smi
.venv/bin/python -u exp_transformer_and_ood.py --n_variants 200
