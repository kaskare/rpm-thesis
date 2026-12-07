#!/bin/bash -l
#SBATCH --partition amdlong
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --array=0-2
#SBATCH --job-name=fd_free
#SBATCH --output=log/facet_digit_free_%A_%a.out

# The no-average facet model with values built from learned digit vectors by a recursion along the digits
# (core/pynl/facet_digit_free.py; docs/NOTES_2026-12-06.md): trained on I-RAVEN-X rows of 3, values 0-50, 6000 puzzles,
# the epoch picked on 6000-6299; then scored with no training on puzzles 6300-7299 of longer rows (4, 5, 10, 20 at 0-50)
# and larger values (rows of 3, 10, 20 at 0-100; rows of 3, 10 at 0-1000). Task i is seed i. Results in
# <run>/transfer_eval.json.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
D=data/iravenx/center_single_shuffle
python3 core/pynl/facet_digit_free.py --seed "${SLURM_ARRAY_TASK_ID}" --save-dir "experiments/facet_digit_free_n3_m50_s${SLURM_ARRAY_TASK_ID}" \
    --jvm-gb 80 --chunk 250 \
    --transfer ${D}_n_3_maxval_50.json ${D}_n_4_maxval_50.json ${D}_n_5_maxval_50.json ${D}_n_10_maxval_50.json \
               ${D}_n_20_maxval_50.json ${D}_n_3_maxval_100.json ${D}_n_10_maxval_100.json ${D}_n_20_maxval_100.json \
               ${D}_n_3_maxval_1000.json ${D}_n_10_maxval_1000.json
