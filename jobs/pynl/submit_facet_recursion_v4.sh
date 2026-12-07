#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=facet_rec4
#SBATCH --output=log/facet_recursion_v4_%A_%a.out

# Row recursion v4 on the facet kernel (core/pynl/facet_recursion_v4.py; notes docs/NOTES_2026-12-06.md): v3 with no
# position flags in the check between neighbours, an end check read only at the last panel, and checks that can be
# exactly 1. Trained on I-RAVEN-X rows of 3, values 0-50, 6000 puzzles, lr 3e-3, the epoch picked on 6000-6299; then
# scored on puzzles 6300-7299 of every file in TRANSFER + VALUES (<run>/transfer_eval.json). Task i is seed i.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
S=${SLURM_ARRAY_TASK_ID}
python3 core/pynl/facet_recursion_v4.py --seed "$S" --save-dir "experiments/facet_recursion_v4_n3_m50_s$S" --jvm-gb 80
