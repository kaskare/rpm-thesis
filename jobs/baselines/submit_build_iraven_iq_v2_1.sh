#!/bin/bash
#SBATCH --job-name=build_iq_v2_1
#SBATCH --partition=amdfast
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH --time=00:40:00
#SBATCH --output=logs/build_iraven_iq_v2_1_%j.out
# I-RAVEN-IQ v2.1 (data_prep/generate_iraven_iq_v2_1.py): generate, render, audit. Writes iraven_iq_v2_1*, never v2's files.

set -euo pipefail
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1
N=iraven_iq_v2_1
conda activate pynl

echo "=== generate ==="
python3 data_prep/generate_iraven_iq_v2_1.py --write --workers 16

echo "=== render 160x160 and 80x80, with the probes beside it ==="
python3 data_prep/render_iraven_iq_v2.py --write --name $N --workers 10 & render=$!
( set +u; conda activate nvsa; OMP_NUM_THREADS=5 python analysis/iq_v2_shortcuts.py --name $N > logs/${N}_probes.out 2>&1 ) & probes=$!
wait $render
wait $probes; cat logs/${N}_probes.out

echo "=== audit, and the showcase ==="
python3 -u analysis/verify_iraven_iq_v2.py --name $N --showcase docs/figures/${N}_showcase.png
echo "=== DONE ==="
