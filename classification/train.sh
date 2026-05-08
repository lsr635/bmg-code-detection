#!/bin/bash
#SBATCH --job-name=classification
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --partition=normal
#SBATCH --account=mscitsuperpod
#SBATCH --output=classification.log

source /home/sliufo/miniconda3/bin/activate
conda activate codet5

cd /home/sliufo/nlp/classification 
python inference.py
