#!/bin/bash
#SBATCH --job-name=iqv21_rules
#SBATCH --partition=amdfast
#SBATCH --cpus-per-task=30
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/iqv21_rule_solver_%j.out
# The fixed rule solver on I-RAVEN-IQ v2.1, end to end: each v2.1 recognizer reads the images, unseen and test, once each.
#   sbatch --dependency=afterok:<recognizer job> jobs/frontend/submit_iq_rule_solver.sh

set -eo pipefail
cd /home/kassyask/neuro-vector-symbolic-architectures-raven
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate nvsa
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=9
mkdir -p experiments/iq_v2_rules

python analysis/rule_solver_iq_v2_1.py --symbols --splits unseen test --out experiments/iq_v2_rules/symbols.json > /dev/null
pids=()
for n in 300 1000 3000; do
  out=experiments/iq_v2_rules/slot_vit_conv_n${n}_s0
  [ -e $out.json ] && { echo "$out.json exists, not scored again"; continue; }
  python analysis/rule_solver_iq_v2_1.py --recognizer experiments/iq_v2_rec/iraven_iq_v2_1_slot_vit_conv_n${n}_s0 \
    --splits unseen test --workers 8 --out $out.json > $out.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python - <<'PY'
import glob, json
for f in sorted(glob.glob("experiments/iq_v2_rules/*.json")):
    d = json.load(open(f))
    for s in ("unseen", "test"):
        r = d[s]
        print(f"{f.split('/')[-1][:-5]:24s} {s:6s} matched {r['matched']:6.2f} exact {r['exact']:6.2f} | without repair {r['matched_without_repair']:6.2f} | "
              f"panels right {r['panels_right']:6.2f} | no answer {r['no_answer']:5.2f} |", r["by_rule_type"])
PY
