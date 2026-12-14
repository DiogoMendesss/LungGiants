#!/bin/bash
#
#SBATCH --partition=gpu_min32gb       # GPU partition. Adjust to your cluster naming.
#SBATCH --qos=gpu_min32gb              # QoS level. Must usually match the partition.
#SBATCH --job-name=train_real_50_maisi_m2w_rlsn_50 # Job name
#SBATCH --output=slurm_out/train/slurm_%x.%j.out
#SBATCH --error=slurm_out/train/slurm_%x.%j.err

# Set this list for a 50/50 experiment. Empty runs the experiment once.
# Patient-conditioned, remaining folds: FOLDS=(R1S1 R2S1 R2S2)
# Independently generated, remaining folds: FOLDS=(R1S2 R2S1 R2S2)
FOLDS=(R1S2 R2S1 R2S2)

TRAIN_ARGS=(
    --experiment configs/experiments/real_50_maisi_m2w_rlsn_50.yaml
    --config configs/training.yaml
    --classes lung+nodule
    "$@"
)

if (( ${#FOLDS[@]} == 0 )); then
    exec python -u train.py "${TRAIN_ARGS[@]}"
fi

for fold in "${FOLDS[@]}"; do
    python -u train.py "${TRAIN_ARGS[@]}" --fold "$fold" || exit $?
done

