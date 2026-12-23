#!/bin/bash -l
#SBATCH --partition amdfast
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --job-name=iq_models
#SBATCH --output=log/iq_models_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=24
export MKL_NUM_THREADS=24
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

SEED=${SEED:-0}
EPOCHS=${EPOCHS:-200}

ARCHS=(mlp gnn attr-rel attr-abs obj-tf facet-tf-pure facet-tf-abs facet-tf-sym)
ARCH=${ARCHS[$SLURM_ARRAY_TASK_ID]}

NORM=""
if [ "${ARCH}" = "mlp" ]; then NORM="--norm"; fi

echo "Node $(hostname), arch=${ARCH}, seed=${SEED}, threads=24"
for NTRAIN in 300 1000 3000; do
  echo ">>> Running arch=${ARCH} n_train=${NTRAIN} seed=${SEED} epochs=${EPOCHS}"
  python -u core/baselines/train_attention.py \
      --data iraven_iq --arch "${ARCH}" --n-train "${NTRAIN}" --seed "${SEED}" \
      --epochs "${EPOCHS}" ${NORM} --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
      --eval-every 20 --threads 24
done
