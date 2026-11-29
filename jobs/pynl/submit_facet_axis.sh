#!/bin/bash -l
#SBATCH --partition amdlong
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=facet_axis
#SBATCH --output=log/facet_axis_%x_%j.out

# The facet model with the values left unnamed, and plus (core/pynl/facet_axis.py; plan §4d, item 1), on I-RAVEN-X
# 3x10, values 0..50. The comparison: the facet model with column roles (39.6 +- 1.3 Arithmetic exact, 3 seeds) and
# named columns (20.7 +- 2.2). One run per job, chosen by RUN, with SEED (0, 1, 2) and LR (default 3e-4):
#   smoke    500 puzzles, 20 epochs, 300 unseen (the learning rate is picked on the selection puzzles)
#   plus     6000 puzzles, 60 epochs, about 20 h and 190 GB
#   noplus   the same without plus: prices the background relation
#   for S in 0 1 2; do for r in plus noplus; do sbatch -J fa_${r}_s$S --export=ALL,RUN=$r,SEED=$S jobs/pynl/submit_facet_axis.sh; done; done
# After training: the one test pass on puzzles 8000..9999 (test.json), as every other run (submit_test_pass.sh).

export JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH="${JAVA_HOME}/bin:${PATH}"
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

X=data/iravenx/center_single_shuffle_n_10_maxval_50.json
SEED=${SEED:-0}
LR=${LR:-3e-4}
case "${RUN}" in
  smoke)  ARGS="--n 500 --train-epochs 20 --n-val 300 --jvm-gb 40"; SAVE=experiments/facet_axis_smoke_lr${LR} ;;
  plus)   ARGS="--n 6000 --train-epochs 60 --jvm-gb 220"; SAVE=experiments/facet_axis_n10_m50_s${SEED} ;;
  noplus) ARGS="--n 6000 --train-epochs 60 --jvm-gb 220 --no-plus"; SAVE=experiments/facet_axis_n10_m50_noplus_s${SEED} ;;
  *) echo "set RUN to smoke, plus or noplus"; exit 1 ;;
esac
[ "${LR}" = 3e-4 ] || [ "${RUN}" = smoke ] || SAVE=${SAVE}_lr${LR}
echo "RUN=${RUN} SEED=${SEED} LR=${LR} -> ${SAVE}"
python3 core/pynl/facet_axis.py --iravenx ${X} ${ARGS} --lr ${LR} --seed ${SEED} --save-dir ${SAVE} || exit 1
[ "${RUN}" = smoke ] && exit 0
python3 core/pynl/facet_axis.py --iravenx ${X} --eval ${SAVE} --eval-start 8000 --n-val 2000 --jvm-gb 96
