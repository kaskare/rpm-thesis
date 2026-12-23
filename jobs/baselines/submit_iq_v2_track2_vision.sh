#!/bin/bash
#SBATCH --job-name=iqv2_t2v
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=03:55:00
#SBATCH --array=0-2
#SBATCH --output=logs/iqv2_track2_vision_%A_%a.out

cd /home/kassyask/neuro-vector-symbolic-architectures-raven
mkdir -p logs experiments/iq_v2_runs

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
set -euo pipefail
export PYTHONNOUSERSITE=1
DATA=${DATA:-iraven_iq_v2}  # iraven_iq_v2_1 for v2.1: sbatch --export=ALL,DATA=iraven_iq_v2_1 ...

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    # 16-Panel Discriminative Per-Panel Spatial ResNet + 2D-Symmetric 3x3 Transformer (Zero symbolic labels!)
    python core/baselines/train_vision_v2.py --data $DATA --arch panel-tf-sym-16 --n-train 300  --epochs 140 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch panel-tf-sym-16 --n-train 1000 --epochs 120 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch panel-tf-sym-16                --epochs 110 --eval-every 5 --seed 0 --threads 6 --resume
    ;;
  1)
    # 16-Panel Discriminative 9-Channel ResNet-16 (Classic RAVEN/I-RAVEN CV baseline, zero symbolic labels!)
    python core/baselines/train_vision_v2.py --data $DATA --arch resnet-16 --n-train 300  --epochs 140 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch resnet-16 --n-train 1000 --epochs 120 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch resnet-16                --epochs 110 --eval-every 5 --seed 0 --threads 6 --resume
    ;;
  2)
    # 8-Panel Generative Black-Box Vision Baselines: ViT-Sym-8, ViT-8, CNN-8
    python core/baselines/train_vision_v2.py --data $DATA --arch vit-sym-8 --n-train 1000 --epochs 140 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch vit-sym-8                --epochs 120 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch vit-8                    --epochs 120 --eval-every 5 --seed 0 --threads 6 --resume
    python core/baselines/train_vision_v2.py --data $DATA --arch cnn-8                    --epochs 120 --eval-every 5 --seed 0 --threads 6 --resume
    ;;
esac
