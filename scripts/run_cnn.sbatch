#!/bin/bash
#SBATCH --job-name=ssgine-cnn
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
.venv/bin/python -u exp_cnn_and_compression.py --n_variants 300
