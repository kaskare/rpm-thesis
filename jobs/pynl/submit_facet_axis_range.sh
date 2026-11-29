#!/bin/bash -l
#SBATCH --partition amdfast
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=4:00:00
#SBATCH --job-name=fa_range
#SBATCH --output=log/fa_range_%x_%j.out

# Plan §4d, item 2: the facet model with values as constants, trained on values 0..50, scored on larger values without
# any training. CKPT is a copy of a finished run (template_best.bin, best.json) under
# experiments/facet_axis_transfer_ckpts/, M the value range (100 or 1000). Puzzles 6300..7299 of the M file; the
# predictions were written first (docs/ARITHMETIC.md, "Larger values: predictions"). Argmax per puzzle in
# CKPT/dump_m${M}.json. At 0..1000 with plus a puzzle takes some 285 MB, so CHUNK=250 grounds the puzzles in four
# processes, one after another (dump_m${M}_<first puzzle>.json each).
#   for c in noplus_s0 noplus_s1 noplus_s2 plus_s0 plus_s1 plus_s2; do sbatch -J $c --export=ALL,CKPT=$c,M=100 jobs/pynl/submit_facet_axis_range.sh; done
#   for c in noplus_s0 noplus_s1 noplus_s2; do sbatch -J $c --export=ALL,CKPT=$c,M=1000 jobs/pynl/submit_facet_axis_range.sh; done
#   for c in plus_s0 plus_s1 plus_s2; do sbatch -J $c -p amd -t 12:00:00 --mem=200G --export=ALL,CKPT=$c,M=1000,CHUNK=250,JVM=170 jobs/pynl/submit_facet_axis_range.sh; done

export JAVA_HOME=/mnt/appl/software/Java/21.0.8
export PATH="${JAVA_HOME}/bin:${PATH}"
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1
cd /home/kassyask/neuro-vector-symbolic-architectures-raven

DIR=experiments/facet_axis_transfer_ckpts/${CKPT}
N=${N:-1000}
CHUNK=${CHUNK:-$N}
echo "CKPT=${CKPT} M=${M} N=${N} CHUNK=${CHUNK}"
for ((S = 6300; S < 6300 + N; S += CHUNK)); do
    OUT=${DIR}/dump_m${M}.json
    [ ${CHUNK} -lt ${N} ] && OUT=${DIR}/dump_m${M}_${S}.json
    python3 core/pynl/facet_axis.py --iravenx data/iravenx/center_single_shuffle_n_10_maxval_${M}.json \
        --eval ${DIR} --eval-start ${S} --n-val ${CHUNK} --jvm-gb ${JVM:-110} --dump ${OUT} || exit 1
done
