#!/bin/bash
#SBATCH --job-name=iq_vit224
#SBATCH --partition=gpu,amdgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/iq_vit224_%j.out

# The thesis's black-box vision model (ViT, width 224; jobs/baselines/submit_vit.sh, submit_curves.sh) on I-RAVEN-IQ v2.1, with the
# settings it had on I-RAVEN at 3,000 puzzles per layout: AdamW 5e-4, weight decay 0.05, dropout 0.1, batches of 128, 600 epochs,
# 20 of warm-up, cosine, gradients clipped at 1. Only the output differs (34 places, angle and mirror image).
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
nvidia-smi --query-gpu=name --format=csv,noheader
python -u core/baselines/train_vision_v2.py --data iraven_iq_v2_1 --arch vit-8 --width 224 --epochs 600 --batch 128 --lr 5e-4 --wd 0.05 \
    --dropout 0.1 --warmup 20 --eval-every 10 --seed ${SEED:-0} --threads 6 --resume
