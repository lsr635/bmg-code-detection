#!/bin/bash
#SBATCH --job-name=transpile
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --partition=normal
#SBATCH --account=mscitsuperpod
#SBATCH --output=transpile_augment.log

source /home/sliufo/miniconda3/bin/activate
conda activate codet5

cd /home/sliufo/nlp/classification

# 按测试集比例生成: C#=12K, JS=8K, Go=6K, C=5K, PHP=5K (共36K)
# 用 --scale 0.5 可以减半为 C#=6K, JS=4K, Go=3K, C=2.5K, PHP=2.5K
# 8小时内 1.5B 模型大约能翻译 ~5000-8000 条
python transpile_augment.py \
    --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --scale 0.5 \
    --ai_ratio 0.5
