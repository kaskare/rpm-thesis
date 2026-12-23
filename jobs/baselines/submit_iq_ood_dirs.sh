#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --job-name=iq_ood
#SBATCH --output=log/iq_ood_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

# OOD Axis Generalization (Thesis Ch 6.4 & Sec 8.4 analogue):
#   Tasks 0-4: Train ONLY on row puzzles (--train-dirs row), evaluate zero-shot on col, diag, antidiag (seeds 0,1,2)
#   Tasks 5-9: Hold out ALL col puzzles (--hold-dir col, training on row+diag+antidiag), evaluate zero-shot on col (seeds 0,1,2)
ARCHS=(attr-rel attr-abs facet-tf-abs facet-tf-sym facet-tf-grid)
ARCH=${ARCHS[$((SLURM_ARRAY_TASK_ID % 5))]}
MODE=$((SLURM_ARRAY_TASK_ID / 5))

if [ "${MODE}" -eq 0 ]; then
  FILTER="--train-dirs row"
else
  FILTER="--hold-dir col"
fi

echo "Node $(hostname), arch=${ARCH}, filter=${FILTER}"
for SEED in 0 1 2; do
  python -u core/baselines/train_attention.py \
      --data iraven_iq --arch "${ARCH}" --n-train 3000 ${FILTER} --seed "${SEED}" \
      --epochs 200 --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
      --eval-every 25 --threads 16
done
