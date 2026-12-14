#!/bin/bash
#SBATCH --partition=gpu_min8gb
#SBATCH --qos=gpu_min8gb
#SBATCH --job-name=test_nodules
#SBATCH --output=slurm_out/evaluate/slurm_%x.%j.out
#SBATCH --error=slurm_out/evaluate/slurm_%x.%j.err

set -euo pipefail

# Edit these values or pass the corresponding CLI options when launching.
DATA=(50)   # 50, 100, or both. The real_100 baseline is always included.
SPLIT=(R1S1 R1S2 R2S1 R2S2)   # Applied to 50/50 experiments only.
DATASET=(all)   # For example, land m2w_rlrn maisi_ct, or all.
RUNS_DIR=runs_lung+nodule
OUTPUT_FILE=test_evaluation_folds.xlsx
OVERWRITE=false


python -u test.py \
    --data "${DATA[@]}" \
    --split "${SPLIT[@]}" \
    --dataset "${DATASET[@]}" \
    --runs-dir "$RUNS_DIR" \
    --output-file "$OUTPUT_FILE" \
    --overwrite "$OVERWRITE" \
    "$@"
