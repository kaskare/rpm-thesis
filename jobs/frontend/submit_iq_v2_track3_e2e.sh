#!/bin/bash
#SBATCH --job-name=iqv2_t3e
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=42G
#SBATCH --time=03:55:00
#SBATCH --output=logs/iqv2_track3_e2e_%j.out

cd /home/kassyask/neuro-vector-symbolic-architectures-raven
mkdir -p logs experiments/iq_v2_rec experiments/iq_v2_runs

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
set -euo pipefail
export PYTHONNOUSERSITE=1
DATA=${DATA:-iraven_iq_v2}  # iraven_iq_v2_1 for v2.1: sbatch --export=ALL,DATA=iraven_iq_v2_1 ...
REC=experiments/iq_v2_rec/slot_vit_conv
[ "$DATA" = iraven_iq_v2 ] || REC=experiments/iq_v2_rec/${DATA}_slot_vit_conv

# 1. Train SlotViT-v2 per-panel recognizers matched to each puzzle budget (300, 1000, 3000 per constellation)
python core/frontend/train_slot_vit_v2.py train --data $DATA \
  --n-train 300 --epochs 45 --width 128 --depth 6 --stem conv \
  --out ${REC}_n300_s0 --threads 8

python core/frontend/train_slot_vit_v2.py train --data $DATA \
  --n-train 1000 --epochs 30 --width 128 --depth 6 --stem conv \
  --out ${REC}_n1000_s0 --threads 8

python core/frontend/train_slot_vit_v2.py train --data $DATA \
  --epochs 22 --width 128 --depth 6 --stem conv \
  --out ${REC}_n3000_s0 --threads 8

