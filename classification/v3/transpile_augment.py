"""
代码翻译数据增强：用 LLM 将 Python/C++/Java 代码翻译成测试集中的缺失语言
目标语言: C#, JavaScript, Go, C, PHP

标签处理策略:
  - AI 代码  (label=1): 翻译后仍为 AI 代码，标签不变
  - Human 代码(label=0): 翻译会引入 AI 痕迹，但原始代码的结构/逻辑/命名风格
    会被保留。用 label=0 + soft weight(训练时可降权)

用法:
  python transpile_augment.py                        # 默认参数
  python transpile_augment.py --samples_per_lang 500 # 每种目标语言 500 个样本
  python transpile_augment.py --model deepseek-ai/deepseek-coder-6.7b-instruct
"""

import argparse
import gc
import os
import random
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# 配置
# ============================================================
DEFAULT_CONFIG = {
    "model_name": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "train_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet",
    "val_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_validation_set.parquet",
    "output_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_transpiled_augment.parquet",
    # 目标语言及各自的样本数 (按测试集比例分配)
    "target_samples": {
        "C#":         12000,
        "JavaScript":  8000,
        "Go":          6000,
        "C":           5000,
        "PHP":         5000,
    },
    # 源代码从哪些语言采样 (训练集中有的语言)
    "source_languages": ["Python", "C++", "Java"],
    # 生成参数
    "max_new_tokens": 1024,
    "temperature": 0.3,       # 低温度保持翻译忠实
    "top_p": 0.9,
    "batch_size": 1,          # 逐条翻译，确保质量
    "seed": 42,
    # 标签平衡：每种目标语言中 AI:Human 的比例
    "ai_ratio": 0.5,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 构造翻译 prompt
# ============================================================
def build_translate_prompt(code: str, src_lang: str, tgt_lang: str) -> str:
    """构造代码翻译 prompt"""
    return (
        f"Translate the following {src_lang} code to {tgt_lang}. "
        f"Keep the same logic, variable names, and code style as much as possible. "
        f"Only output the translated {tgt_lang} code, nothing else.\n\n"
        f"```{src_lang.lower()}\n{code}\n```\n\n"
        f"```{tgt_lang.lower()}\n"
    )


def extract_code_from_response(response: str, tgt_lang: str) -> str:
    """从模型输出中提取代码"""
    # 去掉可能的代码块标记
    code = response.strip()

    # 如果有 ``` 结束标记，截取到那里
    if "```" in code:
        code = code.split("```")[0]

    # 去掉开头可能残留的语言标识
    first_line = code.split("\n")[0].strip().lower()
    lang_markers = [tgt_lang.lower(), "csharp", "c#", "javascript", "js",
                    "golang", "go", "php", "c"]
    if first_line in lang_markers:
        code = "\n".join(code.split("\n")[1:])

    return code.strip()


def truncate_source_code(code: str, max_lines: int = 60, max_chars: int = 2000) -> str:
    """截断过长的源代码，避免超出 context window"""
    lines = code.split("\n")
    if len(lines) > max_lines:
        lines = lines[:max_lines]
    code = "\n".join(lines)
    if len(code) > max_chars:
        code = code[:max_chars]
    return code


# ============================================================
# 主翻译流程
# ============================================================
def translate_batch(
    model, tokenizer, codes, src_langs, tgt_lang, device, config
):
    """翻译一批代码到目标语言"""
    results = []

    for code, src_lang in zip(codes, src_langs):
        # 截断过长代码
        code_trunc = truncate_source_code(code)

        prompt = build_translate_prompt(code_trunc, src_lang, tgt_lang)

        messages = [
            {"role": "system", "content": "You are an expert programmer. Translate code between programming languages accurately."},
            {"role": "user", "content": prompt},
        ]

        # 尝试用 chat template，否则直接拼接
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = f"System: You are an expert programmer.\nUser: {prompt}\nAssistant: "

        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=2048).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config["max_new_tokens"],
                temperature=config["temperature"],
                top_p=config["top_p"],
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # 只取新生成的 token
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated, skip_special_tokens=True)

        translated_code = extract_code_from_response(response, tgt_lang)

        # 质量检查：翻译结果不能太短也不能和原文一样
        if len(translated_code) < 20:
            continue
        if translated_code.strip() == code_trunc.strip():
            continue

        results.append(translated_code)

    return results


def sample_source_data(train_df, config):
    """从训练集中采样源代码用于翻译"""
    ai_ratio = config["ai_ratio"]
    sampled = []

    for tgt_lang, n_total in config["target_samples"].items():
        n_ai = int(n_total * ai_ratio)
        n_human = n_total - n_ai

        # 对每种目标语言，从所有源语言中均匀采样
        for label, n_need in [(1, n_ai), (0, n_human)]:
            pool = train_df[
                (train_df["label"] == label) &
                (train_df["language"].isin(config["source_languages"]))
            ]
            if len(pool) == 0:
                continue

            n_sample = min(n_need, len(pool))
            subset = pool.sample(n=n_sample, random_state=config["seed"] + hash(tgt_lang))

            for _, row in subset.iterrows():
                sampled.append({
                    "original_code": row["code"],
                    "original_language": row["language"],
                    "original_generator": row.get("generator", "unknown"),
                    "label": row["label"],
                    "target_language": tgt_lang,
                })

    return pd.DataFrame(sampled)


def main():
    parser = argparse.ArgumentParser(description="代码翻译数据增强")
    parser.add_argument("--model", type=str, default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--output", type=str, default=DEFAULT_CONFIG["output_path"])
    parser.add_argument("--ai_ratio", type=float, default=DEFAULT_CONFIG["ai_ratio"])
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Multiply all per-language sample counts by this factor")
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config["model_name"] = args.model
    config["output_path"] = args.output
    config["ai_ratio"] = args.ai_ratio
    # 按比例缩放各语言数量
    if args.scale != 1.0:
        config["target_samples"] = {
            lang: int(n * args.scale)
            for lang, n in config["target_samples"].items()
        }

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Device: {device}")
    print(f"  Model: {config['model_name']}")
    print(f"  Target samples: {config['target_samples']}")
    print(f"  Total to translate: {sum(config['target_samples'].values())}")
    print(f"  AI ratio: {config['ai_ratio']}")

    # ------ 加载训练数据 ------
    print("\nLoading training data...")
    train_df = pd.read_parquet(config["train_data_path"])
    if config.get("val_data_path") and os.path.exists(config["val_data_path"]):
        val_df = pd.read_parquet(config["val_data_path"])
        train_df = pd.concat([train_df, val_df], ignore_index=True)
    print(f"  Total samples: {len(train_df)}")
    print(f"  Languages: {train_df['language'].value_counts().to_dict()}")

    # ------ 采样待翻译的数据 ------
    print("\nSampling source data for translation...")
    tasks_df = sample_source_data(train_df, config)
    print(f"  Total translation tasks: {len(tasks_df)}")
    for tgt in config["target_samples"].keys():
        subset = tasks_df[tasks_df["target_language"] == tgt]
        n_ai = (subset["label"] == 1).sum()
        n_hu = (subset["label"] == 0).sum()
        print(f"    → {tgt}: {len(subset)} (AI={n_ai}, Human={n_hu})")

    # ------ 加载模型 ------
    print(f"\nLoading model: {config['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    print("  Model loaded.")

    # ------ 逐条翻译 ------
    print("\nStarting translation...")
    translated_records = []
    total = len(tasks_df)
    n_success = 0
    n_fail = 0

    for i, (_, row) in enumerate(tasks_df.iterrows()):
        if (i + 1) % 50 == 0 or i == 0:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"  [{ts}] Progress: {i + 1}/{total} "
                  f"(success={n_success}, fail={n_fail})")

        results = translate_batch(
            model, tokenizer,
            codes=[row["original_code"]],
            src_langs=[row["original_language"]],
            tgt_lang=row["target_language"],
            device=device,
            config=config,
        )

        if results:
            translated_records.append({
                "code": results[0],
                "label": row["label"],
                "language": row["target_language"],
                "generator": (row["original_generator"]
                              if row["label"] == 1 else "human"),
                "source_language": row["original_language"],
                "is_transpiled": True,
            })
            n_success += 1
        else:
            n_fail += 1

        # 定期释放 GPU 缓存
        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # ------ 保存结果 ------
    print(f"\n翻译完成: success={n_success}, fail={n_fail}")
    augmented_df = pd.DataFrame(translated_records)

    print(f"\n翻译后数据分布:")
    for lang in config["target_samples"].keys():
        subset = augmented_df[augmented_df["language"] == lang]
        if len(subset) > 0:
            n_ai = (subset["label"] == 1).sum()
            n_hu = (subset["label"] == 0).sum()
            print(f"  {lang}: {len(subset)} (AI={n_ai}, Human={n_hu})")

    os.makedirs(os.path.dirname(config["output_path"]), exist_ok=True)
    augmented_df.to_parquet(config["output_path"], index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Saved: {config['output_path']}")


if __name__ == "__main__":
    main()
