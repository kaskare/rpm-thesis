#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --job-name=iq_x4_ir
#SBATCH --output=log/iq_x4_ir_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

# Tasks 0-4: 4x capacity scaling (~1.06M weights) on I-RAVEN-IQ n=3000 (seeds 0, 1)
# Tasks 5-8: Original I-RAVEN benchmark (--data iraven, n=300, 1000, 6000) + Section 8.4 Transposed I-RAVEN test!
if [ "${SLURM_ARRAY_TASK_ID}" -lt 5 ]; then
  ARCHS=(gnn obj-tf facet-tf-abs facet-tf-sym facet-tf-grid)
  ARCH=${ARCHS[$SLURM_ARRAY_TASK_ID]}
  for SEED in 0 1; do
    python -u core/baselines/train_attention.py \
        --data iraven_iq --arch "${ARCH}" --n-train 3000 --scale 4 --seed "${SEED}" \
        --epochs 200 --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.1 \
        --eval-every 25 --threads 16
  done
else
  IR_ARCHS=(obj-tf facet-tf-abs facet-tf-sym facet-tf-grid)
  ARCH=${IR_ARCHS[$((SLURM_ARRAY_TASK_ID - 5))]}
  for NTRAIN in 300 1000 6000; do
    python -u core/baselines/train_attention.py \
        --data iraven --arch "${ARCH}" --n-train "${NTRAIN}" --seed 0 \
        --epochs 200 --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
        --eval-every 25 --threads 16
  done
fi
