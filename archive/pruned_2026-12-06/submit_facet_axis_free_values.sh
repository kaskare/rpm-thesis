#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --job-name=fa_free_val
#SBATCH --output=log/facet_axis_free_values_%A_%a.out

# Both ways at once (docs/NOTES_2026-12-06.md, "The goal"): the checkpoints of submit_facet_axis_free.sh (rows of 3,
# values 0-50) scored with no training on larger values, on short and long rows: puzzles 6300-7299 of rows of 3 at 0-100
# and 0-1000, rows of 10 at 0-100 and 0-1000, rows of 20 at 0-100. Task i is seed i. Results in
# <run>/transfer_eval.json (a rerun skips the files already scored). Submit after the training job:
#   sbatch --dependency=afterok:<training job> jobs/pynl/submit_facet_axis_free_values.sh

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH=$JAVA_HOME/bin:$PATH
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
D=data/iravenx/center_single_shuffle
python3 core/pynl/facet_axis_free.py --eval "experiments/facet_axis_free_n3_m50_s${SLURM_ARRAY_TASK_ID}" --jvm-gb 170 --chunk 100 \
    --transfer ${D}_n_3_maxval_100.json ${D}_n_3_maxval_1000.json ${D}_n_10_maxval_100.json ${D}_n_20_maxval_100.json \
               ${D}_n_10_maxval_1000.json
