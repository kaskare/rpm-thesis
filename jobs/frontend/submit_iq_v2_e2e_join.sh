#!/bin/bash
#SBATCH --job-name=iqv2_join
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=logs/iqv2_e2e_join_%j.out

cd /home/kassyask/neuro-vector-symbolic-architectures-raven

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
set -euo pipefail
export PYTHONNOUSERSITE=1
DATA=${DATA:-iraven_iq_v2}  # iraven_iq_v2_1 for v2.1: sbatch --export=ALL,DATA=iraven_iq_v2_1 ...
REC=experiments/iq_v2_rec/slot_vit_conv
[ "$DATA" = iraven_iq_v2 ] || REC=experiments/iq_v2_rec/${DATA}_slot_vit_conv

python core/frontend/train_slot_vit_v2.py eval-e2e --data $DATA \
  --recognizer ${REC}_n300_s0 \
  --reasoner experiments/iq_v2_runs/${DATA}_slot-facet-tf-sym_n300_s0 \
  --out experiments/iq_v2_runs/${DATA}_e2e_slot_vit_sym_n300_s0 --threads 8

python core/frontend/train_slot_vit_v2.py eval-e2e --data $DATA \
  --recognizer ${REC}_n1000_s0 \
  --reasoner experiments/iq_v2_runs/${DATA}_slot-facet-tf-sym_n1000_s0 \
  --out experiments/iq_v2_runs/${DATA}_e2e_slot_vit_sym_n1000_s0 --threads 8

python core/frontend/train_slot_vit_v2.py eval-e2e --data $DATA \
  --recognizer ${REC}_n3000_s0 \
  --reasoner experiments/iq_v2_runs/${DATA}_slot-facet-tf-sym_s0 \
  --out experiments/iq_v2_runs/${DATA}_e2e_slot_vit_sym_s0 --threads 8

python core/frontend/train_slot_vit_v2.py eval-e2e --data $DATA \
  --recognizer ${REC}_n3000_s0 \
  --reasoner experiments/iq_v2_runs/${DATA}_slot-facet-tf-sym_x4_s0 \
  --out experiments/iq_v2_runs/${DATA}_e2e_slot_vit_sym_x4_s0 --threads 8
