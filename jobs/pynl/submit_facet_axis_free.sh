#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=fa_free
#SBATCH --output=log/facet_axis_free_%A_%a.out

# The facet model with values as constants and plus, with no average over any group of columns (core/pynl/facet_axis_free.py;
# plan §4d, item 5): trained on I-RAVEN-X rows of 3, values 0-50, 6000 puzzles, the epoch picked on 6000-6299, then scored on
# puzzles 6300-7299 of rows of 3, 4, 5, 10 and 20. Task i is seed i.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
S=${SLURM_ARRAY_TASK_ID}
python3 core/pynl/facet_axis_free.py --seed "$S" --save-dir "experiments/facet_axis_free_n3_m50_s$S" --jvm-gb 80
