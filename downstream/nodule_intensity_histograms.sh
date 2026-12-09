#!/bin/bash
#
#SBATCH --partition=gpu_min8gb     # GPU partition. Adjust to your cluster naming.
#SBATCH --qos=gpu_min8gb               # QoS level. Must usually match the partition.
#SBATCH --job-name=histograms   # Job name
#SBATCH --output=slurm_out/histogram/slurm_%x.%j.out
#SBATCH --error=slurm_out/histogram/slurm_%x.%j.err

set -euo pipefail

python -u nodule_intensity_histograms.py \
    --output "reports/nodule_intensity_histograms_${SLURM_JOB_ID:-local}.png" \
    "$@"
