#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-15
#SBATCH --job-name=iq_s12
#SBATCH --output=log/iq_s12_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

# Completes seeds 1 and 2 across all 8 architectures and 3 data regimes (300, 1000, 3000) for 3-seed error bars
ARCHS=(mlp gnn attr-rel attr-abs obj-tf facet-tf-pure facet-tf-abs facet-tf-sym)
ARCH=${ARCHS[$((SLURM_ARRAY_TASK_ID / 2))]}
SEED=$((1 + SLURM_ARRAY_TASK_ID % 2))

NORM=""
if [ "${ARCH}" = "mlp" ]; then NORM="--norm"; fi

echo "Node $(hostname), arch=${ARCH}, seed=${SEED}"
for NTRAIN in 300 1000 3000; do
  python -u core/baselines/train_attention.py \
      --data iraven_iq --arch "${ARCH}" --n-train "${NTRAIN}" --seed "${SEED}" \
      --epochs 200 ${NORM} --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
      --eval-every 25 --threads 16
done
