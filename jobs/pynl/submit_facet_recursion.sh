#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=facet_rec
#SBATCH --output=log/facet_recursion_%A_%a.out

# Row recursion v3 on the facet kernel (core/pynl/facet_recursion.py; notes docs/NOTES_2026-12-06.md): learned checks
# between neighbouring panels, joined along next by an exact AND, no averages and no pooling of any kind. Trained on
# I-RAVEN-X rows of 3, values 0-50, 6000 puzzles, lr 3e-3, the epoch picked on 6000-6299; the checkpoint is then scored
# on puzzles 6300-7299 of rows of 3, 4, 5, 7, 10, 15 and 20 at values 0-50, of rows of 3, 10 and 20 at 0-100, and of
# rows of 3 and 10 at 0-1000 (the template rebuilt for each value range; <run>/transfer_eval.json), the same files as
# row recursion v2. Task i is seed i.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
S=${SLURM_ARRAY_TASK_ID}
python3 core/pynl/facet_recursion.py --seed "$S" --save-dir "experiments/facet_recursion_n3_m50_s$S" --jvm-gb 80
