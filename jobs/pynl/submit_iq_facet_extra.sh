#!/bin/bash -l
#SBATCH --partition amd
#SBATCH --cpus-per-task=16
#SBATCH --mem=280G
#SBATCH --time=24:00:00
#SBATCH --array=0-10
#SBATCH --job-name=iq_f_ext
#SBATCH --output=log/iq_facet_ext_%A_%a.out

export JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH="${JAVA_HOME}/bin:${PATH}"
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

# Completes 3-seed error bars for PyNeuraLogic Facet & Facet --no-rows at n=300 and n=1000,
# plus full n=3000 runs for both Facet and Facet --no-rows!
case "${SLURM_ARRAY_TASK_ID}" in
  0)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300  --train-epochs 150 --eval-every 10 --jvm-gb 110 --seed 1 --save-dir experiments/iq_facet_n300_s1 ;;
  1)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300  --train-epochs 150 --eval-every 10 --jvm-gb 110 --seed 2 --save-dir experiments/iq_facet_n300_s2 ;;
  2)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300  --train-epochs 150 --eval-every 10 --no-rows --jvm-gb 110 --seed 0 --save-dir experiments/iq_facet_norows_n300_s0 ;;
  3)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300  --train-epochs 150 --eval-every 10 --no-rows --jvm-gb 110 --seed 1 --save-dir experiments/iq_facet_norows_n300_s1 ;;
  4)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 300  --train-epochs 150 --eval-every 10 --no-rows --jvm-gb 110 --seed 2 --save-dir experiments/iq_facet_norows_n300_s2 ;;
  5)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 --jvm-gb 150 --seed 1 --save-dir experiments/iq_facet_n1000_s1 ;;
  6)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 --jvm-gb 150 --seed 2 --save-dir experiments/iq_facet_n1000_s2 ;;
  7)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 --no-rows --jvm-gb 150 --seed 1 --save-dir experiments/iq_facet_norows_n1000_s1 ;;
  8)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 100 --eval-every 10 --no-rows --jvm-gb 150 --seed 2 --save-dir experiments/iq_facet_norows_n1000_s2 ;;
  9)  python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 3000 --train-epochs 80  --eval-every 10 --jvm-gb 240 --seed 0 --save-dir experiments/iq_facet_n3000_s0 ;;
  10) python3 -u core/pynl/run_facet_npz.py --data iraven_iq --n 3000 --train-epochs 80  --eval-every 10 --no-rows --jvm-gb 240 --seed 0 --save-dir experiments/iq_facet_norows_n3000_s0 ;;
esac
