import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"


# ── 配置 ────────────────────────────────────────────────
MODEL_NAME = "bigcode/starcoder2-3b"
BATCH_SIZE = 8
MAX_LENGTH = 1024

INPUT_FILE = "/home/sliufo/nlp/classification/data/qwen_t0/test_set_qwen_generated_descriptions.parquet"
DESC_COL = "desc"
ID_COL = "index"

OUTPUT_DIR = "/home/sliufo/nlp/classification/data/starcoder"
FEATURE_NAMES = [
    "entropy_mean", "entropy_std", "entropy_max", "entropy_min",
    "entropy_median", "entropy_skewness", "entropy_kurtosis",
    "entropy_q25", "entropy_q75", "entropy_iqr",
]


# ── 辅助函数 ─────────────────────────────────────────────
def build_prompt(description: str, code: str) -> str:
    return f"# Task: {description}\n# Solution:\n{code}"


def compute_code_entropy(
    model, tokenizer, prompt_text: str, code_text: str, device, max_length: int
) -> np.ndarray:
    """计算代码部分每个 token 的条件熵。"""
    full_text = build_prompt(prompt_text, code_text)

    # tokenize prompt 部分，获取 prompt token 长度
    prompt_only = f"# Task: {prompt_text}\n# Solution:\n"
    prompt_ids = tokenizer.encode(prompt_only, add_special_tokens=False)
    prompt_len = len(prompt_ids)

    # tokenize 完整文本
    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    input_ids = inputs["input_ids"].to(device)
    seq_len = input_ids.shape[1]

    if seq_len <= prompt_len:
        return np.array([])

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits  # (1, seq_len, vocab_size)

    # logits[t] 预测的是 token[t+1]，所以对 code 部分:
    # 代码 token 从 prompt_len 开始，对应的 logits 从 prompt_len - 1
    code_logits = logits[0, prompt_len - 1 : seq_len - 1, :]  # (code_len, vocab)
    probs = F.softmax(code_logits.float(), dim=-1)
    log_probs = torch.log(probs + 1e-12)
    entropy = -torch.sum(probs * log_probs, dim=-1)  # (code_len,)

    return entropy.cpu().numpy()


def extract_entropy_features(entropy_seq: np.ndarray) -> dict:
    """从熵序列中提取 10 个统计特征。"""
    if len(entropy_seq) == 0:
        return {name: np.nan for name in FEATURE_NAMES}

    q25 = np.percentile(entropy_seq, 25)
    q75 = np.percentile(entropy_seq, 75)

    return {
        "entropy_mean": np.mean(entropy_seq),
        "entropy_std": np.std(entropy_seq),
        "entropy_max": np.max(entropy_seq),
        "entropy_min": np.min(entropy_seq),
        "entropy_median": np.median(entropy_seq),
        "entropy_skewness": stats.skew(entropy_seq),
        "entropy_kurtosis": stats.kurtosis(entropy_seq),
        "entropy_q25": q25,
        "entropy_q75": q75,
        "entropy_iqr": q75 - q25,
    }


def process_group(
    model, tokenizer, df: pd.DataFrame, desc_col: str, group_idx: int, device
) -> pd.DataFrame:
    """处理一组数据，返回包含 id + 熵特征的 DataFrame。"""
    results = []
    total = len(df)
    success_count = 0
    fail_count = 0

    for i, row in df.iterrows():
        sample_id = row[ID_COL]
        code = row["code"]
        description = row[desc_col]

        entropy_seq = compute_code_entropy(
            model, tokenizer, description, code, device, MAX_LENGTH
        )
        features = extract_entropy_features(entropy_seq)
        features[ID_COL] = sample_id
        results.append(features)
        success_count += 1

        if success_count % 500 == 0:
            print(f"[Group {group_idx}] Processed {success_count}/{total}")

    print(f"[Group {group_idx}] 完成: 成功 {success_count}")
    return pd.DataFrame(results)


def main():
    start_time = time.time()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 加载模型 ──
    print(f"加载模型 {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, attn_implementation="flash_attention_2", **model_kwargs
        )
        print("已启用 flash_attention_2")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
        print("使用默认 attention 实现")

    model.eval()
    device = next(model.parameters()).device

    # ── 处理 Group 1 (greedy, temperature=0) ──
    print(f"\n{'='*60}")
    print(f"处理: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)
    print(f"列名: {list(df.columns)}")

    required_cols = [ID_COL, "code", DESC_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"错误: 缺少列 {missing}，当前列名: {list(df.columns)}")
        raise SystemExit(1)

    result_df = process_group(model, tokenizer, df, DESC_COL, 1, device)

    n_valid = result_df[FEATURE_NAMES[0]].notna().sum()
    n_nan = result_df[FEATURE_NAMES[0]].isna().sum()

    out_path = os.path.join(OUTPUT_DIR, "entropy_features_test.parquet")
    result_df.to_parquet(out_path, index=False)
    print(f"已保存: {out_path}")

    elapsed = time.time() - start_time
    print(f"\n总耗时: {elapsed:.1f} 秒")
    print(f"处理统计: 成功 {n_valid}, 失败 {n_nan}")


if __name__ == "__main__":
    main()
