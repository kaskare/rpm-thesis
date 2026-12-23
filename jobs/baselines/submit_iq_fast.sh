#!/bin/bash -l
#SBATCH --partition amdfast
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-14
#SBATCH --job-name=iq_fast
#SBATCH --output=log/iq_fast_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

SEED=${SEED:-0}
EPOCHS=${EPOCHS:-200}

# One dedicated SLURM task per (arch, n_train) so n=300, n=1000, and n=3000 run simultaneously in parallel!
# Also includes n=3000 for obj-tf and facet-tf-pure so they finish in parallel too.
TASKS=(
  "gnn 300" "gnn 1000" "gnn 3000"
  "attr-rel 300" "attr-rel 1000" "attr-rel 3000"
  "attr-abs 300" "attr-abs 1000" "attr-abs 3000"
  "facet-tf-abs 300" "facet-tf-abs 1000" "facet-tf-abs 3000"
  "facet-tf-sym 300" "facet-tf-sym 1000" "facet-tf-sym 3000"
)

read -r ARCH NTRAIN <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "Node $(hostname), arch=${ARCH}, n_train=${NTRAIN}, seed=${SEED}, threads=16"
python -u core/baselines/train_attention.py \
    --data iraven_iq --arch "${ARCH}" --n-train "${NTRAIN}" --seed "${SEED}" \
    --epochs "${EPOCHS}" --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
    --eval-every 20 --threads 16
