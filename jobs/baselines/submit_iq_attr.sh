#!/bin/bash -l
#SBATCH --partition amdfast
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --job-name=iq_attr
#SBATCH --output=log/iq_attr_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

SEED=${SEED:-0}
EPOCHS=${EPOCHS:-200}

TASKS=(
  "attr-rel 300" "attr-rel 1000" "attr-rel 3000"
  "attr-abs 300" "attr-abs 1000" "attr-abs 3000"
)

read -r ARCH NTRAIN <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "Node $(hostname), arch=${ARCH}, n_train=${NTRAIN}, seed=${SEED}, threads=16"
python -u core/baselines/train_attention.py \
    --data iraven_iq --arch "${ARCH}" --n-train "${NTRAIN}" --seed "${SEED}" \
    --epochs "${EPOCHS}" --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
    --eval-every 20 --threads 16
