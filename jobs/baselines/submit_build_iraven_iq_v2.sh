#!/bin/bash
#SBATCH --job-name=build_iq_v2
#SBATCH --partition=amdfast
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/build_iraven_iq_v2_%j.out

set -euo pipefail
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
mkdir -p logs docs/figures experiments/baselines/data

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate pynl
export PYTHONNOUSERSITE=1

echo "=== [1/3] Generating I-RAVEN-IQ-v2 symbolic datasets (42,400 puzzles) ==="
python3 data_prep/generate_iraven_iq_v2.py --write --workers 16

echo "=== [2/3] Rendering I-RAVEN-IQ-v2 160x160 & 80x80 images (678,400 panels) ==="
python3 data_prep/render_iraven_iq_v2.py --write --workers 16

echo "=== [3/3] Running full Blind Oracle, Transpose, Shortcut & Pixel Audit + Visual Showcase ==="
python3 analysis/verify_iraven_iq_v2.py --oracle-limit 8000 --showcase docs/figures/iraven_iq_v2_showcase.png

echo "=== DONE ==="
