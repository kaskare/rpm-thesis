#!/bin/bash
#SBATCH --job-name=iqv2_t1
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:55:00
#SBATCH --array=0-5
#SBATCH --output=logs/iqv2_track1_%A_%a.out

cd /home/kassyask/neuro-vector-symbolic-architectures-raven
mkdir -p logs experiments/iq_v2_runs

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
set -euo pipefail
export PYTHONNOUSERSITE=1
DATA=${DATA:-iraven_iq_v2}  # iraven_iq_v2_1 for v2.1: sbatch --export=ALL,DATA=iraven_iq_v2_1 ...

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    # Flagship 2D-Symmetric Whole-Panel Slot-Facet Transformer (learning curve + 4x vision-matched budget)
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-sym --n-train 300  --epochs 240 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-sym --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-sym                --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-sym --scale 4.0    --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
  1)
    # Symmetry & Relational Bias Ablations: Absolute 81-pair vs Pure No-Bias Transformer
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-abs  --n-train 300  --epochs 240 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-abs  --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-abs                 --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch slot-facet-tf-pure                --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
  2)
    # Bottleneck A Ablation: Legacy Panel-Averaged Target vs Slot-Bound Generation
    python core/baselines/train_iq_v2.py --data $DATA --arch panel-mean-tf-sym --n-train 300  --epochs 240 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch panel-mean-tf-sym --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch panel-mean-tf-sym                --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
  3)
    # Bottleneck B2 Ablation: Component-Isolated Workspace (comp 0 and comp 1 masked apart)
    python core/baselines/train_iq_v2.py --data $DATA --arch comp-silo-tf --n-train 300  --epochs 240 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch comp-silo-tf --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch comp-silo-tf                --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
  4)
    # Bottleneck B1 Ablation: Strict Factorized Per-Attribute & Per-Component Silo
    python core/baselines/train_iq_v2.py --data $DATA --arch attr-silo-tf --n-train 300  --epochs 240 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch attr-silo-tf --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch attr-silo-tf                --epochs 180 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
  5)
    # Classical Baselines: MLP-v2 and All-to-All Object GNN-v2
    python core/baselines/train_iq_v2.py --data $DATA --arch mlp-v2 --n-train 300  --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch mlp-v2 --n-train 1000 --epochs 180 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch mlp-v2                --epochs 160 --eval-every 5  --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch gnn-v2 --n-train 300  --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch gnn-v2 --n-train 1000 --epochs 180 --eval-every 10 --seed 0 --threads 6 --resume
    python core/baselines/train_iq_v2.py --data $DATA --arch gnn-v2                --epochs 160 --eval-every 5  --seed 0 --threads 6 --resume
    ;;
esac
