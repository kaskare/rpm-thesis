#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=row_rec2
#SBATCH --output=log/row_recursion_v2_%A_%a.out

# Row recursion v2, no averages and no pooling of any kind (core/pynl/row_recursion_v2.py; notes docs/NOTES_2026-12-06.md).
# Trained on I-RAVEN-X rows of 3, values 0-50, 6000 puzzles, lr 3e-3, the epoch picked on 6000-6299; the checkpoint is
# then scored on puzzles 6300-7299 of rows of 3, 4, 5, 7, 10, 15 and 20 at values 0-50, of rows of 3, 10 and 20 at
# 0-100, and of rows of 3 and 10 at 0-1000 (the template rebuilt for each value range; <run>/transfer_eval.json).
# Rows of 7 and 15 are new (IBM's iravenx_task.py --n 7|15 --maxval 50 --nconf 0, seed 1234): lengths the diagnosis
# of v1 never used. Task i is seed i.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
S=${SLURM_ARRAY_TASK_ID}
python3 core/pynl/row_recursion_v2.py --seed "$S" --save-dir "experiments/row_recursion_v2_n3_m50_s$S" --jvm-gb 80
