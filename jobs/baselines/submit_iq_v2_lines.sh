#!/bin/bash
#SBATCH --job-name=iq_lines
#SBATCH --partition=gpufast,amdgpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:55:00
#SBATCH --array=0-7
#SBATCH --output=logs/iq_lines_%A_%a.out

# One rule, any line direction (docs/NOTES_2026-12-23.md): four versions, 1,000 puzzles per layout (tasks 0-3) and 3,000 (4-7).
# Every run resumes from its last evaluation, so submit the array again, or chain it, until all epochs are done:
#   J=$(sbatch --parsable jobs/baselines/submit_iq_v2_lines.sh); sbatch --dependency=afterany:$J --array=4-7 jobs/baselines/submit_iq_v2_lines.sh
# The test split is not touched. For the version chosen on the selection puzzles: sbatch --array=<task> --export=ALL,TEST=1 ...

cd /home/kassyask/neuro-vector-symbolic-architectures-raven
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
set -eo pipefail
ARCHS=(attr-silo-lines attr-silo-lines-x slot-facet-lines slot-facet-lines-x)
ARCH=${ARCHS[$((SLURM_ARRAY_TASK_ID % 4))]}
FINAL=--no-test; if [ -n "${TEST:-}" ]; then FINAL=; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "$SLURM_ARRAY_TASK_ID" -lt 4 ]; then
  python -u core/baselines/train_iq_v2.py --data iraven_iq_v2_1 --arch $ARCH --n-train 1000 --epochs 200 --eval-every 10 --seed 0 --threads 6 --resume $FINAL
else
  python -u core/baselines/train_iq_v2.py --data iraven_iq_v2_1 --arch $ARCH --epochs 180 --eval-every 5 --seed 0 --threads 6 --resume $FINAL
fi
