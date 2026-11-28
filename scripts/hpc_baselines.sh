#!/bin/bash
#BSUB -J retrieval-baselines
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 04:00
#BSUB -o logs/baselines_%J.out
#BSUB -e logs/baselines_%J.err

set -e
cd "$HOME/02456-retrieval-project"
module load python3/3.12.16
source .venv/bin/activate
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u scripts/run_baselines.py \
    --dataset fiqa \
    --output-dir "out/baselines_${LSB_JOBID}"
