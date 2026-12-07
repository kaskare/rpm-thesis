#!/bin/bash -l
#SBATCH --partition amdgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --job-name=attr_gnn
#SBATCH --output=log/baseline_attr_%A_%a.out

# Plan models A and B (docs/THESIS_PLAN_symmetry.md §2; core/baselines/train_baseline.py): the facet model's
# attribute-level nodes on an all-to-all graph, with absolute labels (attr-abs, A: no puzzle symmetry) or
# relative labels (attr-rel, B: rows 1 <-> 2, components, size <-> colour and the middle columns built in).
# At the facet model's weight count, seed 0, with the object GNN's best regularized setting (notes §23.3):
# weight decay 0.5, cosine learning rate after 5 warm-up epochs, gradient norm clipped at 1; dropout 0 on
# I-RAVEN, 0.3 on I-RAVEN-X. Batch 32 on I-RAVEN (up to 292 attribute nodes), 64 on I-RAVEN-X 3x10 (120).
# Task i: dataset i / 2, architecture i % 2. EPOCHS overrides the default 300.
# SEED=k (default 0) for further seeds; the run directory ends in _s<k>. The seed runs of 2026-11-30 (plan §4d, item 3):
#   for S in 1 2; do sbatch -J attr_gnn_s$S --export=ALL,SEED=$S jobs/baselines/submit_attr_gnn.sh; done

DATASETS=(iraven iravenx_n10_m50)
ARCHS=(attr-abs attr-rel)
i=${SLURM_ARRAY_TASK_ID}
DATA=${DATASETS[$((i / 2))]}
ARCH=${ARCHS[$((i % 2))]}
if [ "$DATA" = iraven ]; then BATCH=32; DROP=0; else BATCH=64; DROP=0.3; fi

# SCHEDULE: cosine (default) or alternating, the old cosine's bug of 2026-11-02 to 11-23 (train_baseline.py docstring).
# This script's runs all predate the bug; their reruns with the fix (TAGSUFFIX=_cosfix, 2026-11-23) reproduce them.
# TAGSUFFIX is added to the run's tag.

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
nvidia-smi -L
python core/baselines/train_baseline.py --data "$DATA" --arch "$ARCH" --seed "${SEED:-0}" --epochs "${EPOCHS:-300}" --batch "$BATCH" \
    --schedule ${SCHEDULE:-cosine} --warmup 5 --clip 1 --wd 0.5 --dropout "$DROP" --tag "reg_do${DROP}_wd0.5${TAGSUFFIX}"
