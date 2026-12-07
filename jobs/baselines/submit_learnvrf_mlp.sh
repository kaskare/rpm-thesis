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

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
nvidia-smi -L
python core/baselines/learnvrf_mlp.py --seed "${SLURM_ARRAY_TASK_ID}"
