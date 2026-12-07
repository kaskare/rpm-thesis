#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --job-name=row_rec
#SBATCH --output=log/row_recursion_%A_%a.out

# Small to large by recursion (plan §4d, item 5; core/pynl/row_recursion.py): trained on I-RAVEN-X rows of 3, values 0-50,
# 6000 puzzles, the epoch picked on 6000-6299; the checkpoint is then scored on puzzles 6300-7299 of rows of 3, 4, 5, 10
# and 20. Task i is seed i. The data for rows of 3 and 4 at values 0-50: IBM's iravenx_task.py --n 3|4 --maxval 50 --nconf 0.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
S=${SLURM_ARRAY_TASK_ID}
python3 core/pynl/row_recursion.py --seed "$S" --save-dir "experiments/row_recursion_n3_m50_s$S" --jvm-gb 40
python3 core/pynl/row_recursion.py --eval "experiments/row_recursion_n3_m50_s$S" --trace 6300 6301 6302 6303 --jvm-gb 40 \
    --transfer data/iravenx/center_single_shuffle_n_3_maxval_50.json data/iravenx/center_single_shuffle_n_20_maxval_50.json
