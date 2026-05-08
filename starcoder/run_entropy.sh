#!/bin/bash
#SBATCH --job-name=starcoder
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --account=mscitsuperpod
#SBATCH --output=entropy.log

source /home/sliufo/miniconda3/bin/activate
conda activate codet5

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /home/sliufo/nlp/starcoder
conda activate codet5

echo "Starting StarCoder entropy computation..."
echo "Time: $(date)"

python compute_entropy.py

echo "Done. Time: $(date)"
