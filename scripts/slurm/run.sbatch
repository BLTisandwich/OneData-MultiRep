#!/bin/bash
# Optional Slurm wrapper around any script in scripts/ (the scripts themselves need no scheduler):
#   DATA_ROOT=/path sbatch scripts/slurm/run.sbatch scripts/limited_sweep.sh
#   DATA_ROOT=/path sbatch --time=16:00:00 scripts/slurm/run.sbatch scripts/standard_run.sh qa
# Add --partition / --account for your cluster on the sbatch command line. The environment is exported to the job.
#SBATCH --job-name=omnibench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=omnibench-%j.out
set -euo pipefail
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU(s): ${CUDA_VISIBLE_DEVICES:-none}, start $(date)"
bash "$@"
echo "done $(date)"
