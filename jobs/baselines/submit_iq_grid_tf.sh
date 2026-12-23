#!/bin/bash -l
#SBATCH --partition amdfast,amd
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --job-name=iq_grid
#SBATCH --output=log/iq_grid_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

NTRAINS=(300 1000 3000)
NTRAIN=${NTRAINS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=$((SLURM_ARRAY_TASK_ID % 3))

echo "Node $(hostname), arch=facet-tf-grid, n_train=${NTRAIN}, seed=${SEED}"
python -u core/baselines/train_attention.py \
    --data iraven_iq --arch facet-tf-grid --n-train "${NTRAIN}" --seed "${SEED}" \
    --epochs 200 --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
    --eval-every 20 --threads 16
