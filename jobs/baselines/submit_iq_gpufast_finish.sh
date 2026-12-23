#!/bin/bash -l
#SBATCH --partition gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --job-name=iq_v100
#SBATCH --output=log/iq_v100_%A_%a.out

source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
nvidia-smi -L

run_one() {
  local ARCH=$1 NT=$2 SD=$3 EXTRA=$4
  echo ">>> GPU run: arch=${ARCH} n_train=${NT} seed=${SD} ${EXTRA}"
  python -u core/baselines/train_attention.py \
      --data iraven_iq --arch "${ARCH}" --n-train "${NT}" --seed "${SD}" ${EXTRA} \
      --epochs 200 --schedule cosine --warmup 5 --clip 1.0 --wd 0.5 --dropout 0.0 \
      --eval-every 25
}

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    run_one attr-rel 1000 0 ""
    run_one attr-rel 3000 0 ""
    run_one attr-abs 1000 0 ""
    run_one attr-abs 3000 0 ""
    ;;
  1)
    run_one facet-tf-pure 3000 0 ""
    run_one facet-tf-sym  3000 0 ""
    run_one facet-tf-grid 3000 0 ""
    run_one facet-tf-grid 3000 1 ""
    run_one facet-tf-grid 3000 2 ""
    ;;
  2)
    for NT in 300 1000 3000; do run_one facet-tf-abs "${NT}" 2 ""; done
    for NT in 300 1000 3000; do run_one facet-tf-sym "${NT}" 1 ""; done
    for NT in 300 1000 3000; do run_one facet-tf-sym "${NT}" 2 ""; done
    ;;
  3)
    for SD in 0 1 2; do run_one attr-rel 3000 "${SD}" "--train-dirs row"; done
    for SD in 0 1 2; do run_one attr-rel 3000 "${SD}" "--hold-dir col"; done
    ;;
  4)
    for SD in 0 1 2; do run_one attr-abs 3000 "${SD}" "--train-dirs row"; done
    for SD in 0 1 2; do run_one attr-abs 3000 "${SD}" "--hold-dir col"; done
    ;;
  5)
    for SD in 0 1 2; do run_one facet-tf-abs 3000 "${SD}" "--train-dirs row"; done
    for SD in 0 1 2; do run_one facet-tf-abs 3000 "${SD}" "--hold-dir col"; done
    ;;
  6)
    for SD in 0 1 2; do run_one facet-tf-sym 3000 "${SD}" "--train-dirs row"; done
    for SD in 0 1 2; do run_one facet-tf-sym 3000 "${SD}" "--hold-dir col"; done
    ;;
  7)
    for SD in 0 1 2; do run_one facet-tf-grid 3000 "${SD}" "--train-dirs row"; done
    for SD in 0 1 2; do run_one facet-tf-grid 3000 "${SD}" "--hold-dir col"; done
    ;;
esac
