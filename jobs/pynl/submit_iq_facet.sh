#!/bin/bash -l
#SBATCH --partition amdfast
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --job-name=iq_facet
#SBATCH --output=log/iq_facet_%A_%a.out

export JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH="${JAVA_HOME}/bin:${PATH}"
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

SEED=${SEED:-0}
case "${SLURM_ARRAY_TASK_ID}" in
  0)
    python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300 --train-epochs 150 --eval-every 10 \
        --jvm-gb 110 --seed "${SEED}" --save-dir "experiments/iq_facet_n300_s${SEED}"
    ;;
  1)
    python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 \
        --jvm-gb 150 --seed "${SEED}" --save-dir "experiments/iq_facet_n1000_s${SEED}"
    ;;
  2)
    python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 \
        --no-rows --jvm-gb 150 --seed "${SEED}" --save-dir "experiments/iq_facet_norows_n1000_s${SEED}"
    ;;
esac
