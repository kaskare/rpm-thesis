#!/bin/bash -l
#SBATCH --partition amdgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --job-name=lvrf_mlp
#SBATCH --output=log/learnvrf_mlp_%A_%a.out

# The Learn-VRF paper's MLP baseline in its own setup (plan §4d, item 4; core/baselines/learnvrf_mlp.py): one MLP per
# attribute, 3 x 1024 with layer norm, lr 1e-4, batch 32, 50 epochs, lowest selection loss. Task i is seed i.
# Each run scores the test split once, into its test.json.
# N=k (300, 1000, 3000) trains on the first k puzzles per layout, the prefixes of submit_curves.sh, with 6000 / k times
# the epochs, so every run takes the same number of updates; the test split stays untouched. The control of 2026-12-22
# (does the low-data gain need a graph, or only the split into attributes?):
#   for N in 300 1000 3000; do sbatch -J lvrf_n$N --export=ALL,N=$N jobs/baselines/submit_learnvrf_mlp.sh; done

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
nvidia-smi -L
if [ -n "${N}" ]; then
    python core/baselines/learnvrf_mlp.py --seed "${SLURM_ARRAY_TASK_ID}" --n-train "${N}" --epochs $((50 * 6000 / N)) --no-test \
        --out "experiments/baselines/runs/iraven_learnvrf-mlp_n${N}_s${SLURM_ARRAY_TASK_ID}"
else
    python core/baselines/learnvrf_mlp.py --seed "${SLURM_ARRAY_TASK_ID}"
fi
