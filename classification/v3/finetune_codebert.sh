#!/bin/bash
#SBATCH --job-name=codebert_ft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --partition=normal
#SBATCH --account=mscitsuperpod
#SBATCH --output=finetune_codebert.log

source /home/sliufo/miniconda3/bin/activate
conda activate codet5

cd /home/sliufo/nlp/classification
python finetune_codebert.py
