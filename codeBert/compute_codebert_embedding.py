import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


def load_data(path: str, n: int = 20000) -> list[str]:
    df = pd.read_parquet(path)
    df = df.head(n)

    code_col = None
    for col in ["code", "source_code", "snippet"]:
        if col in df.columns:
            code_col = col
            break

    if code_col is None:
        print(f"未找到代码列，当前列名: {list(df.columns)}")
        raise SystemExit(1)

    codes = df[code_col].tolist()
    return codes


def load_model(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    model = AutoModel.from_pretrained(
        "microsoft/codebert-base",
        torch_dtype=torch.float16,
    )
    model = model.to(device)
    model.eval()
    return tokenizer, model


def extract_batch(batch_codes: list[str], tokenizer, model, device: torch.device) -> np.ndarray:
    inputs = tokenizer(
        batch_codes,
        max_length=512,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embeddings = outputs.last_hidden_state[:, 0, :].float().cpu().numpy()
    return cls_embeddings


def main():
    start_time = time.time()

    data_path = "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet"
    output_dir = "/home/sliufo/nlp/classification/data/codebert"
    os.makedirs(output_dir, exist_ok=True)

    n_samples = 20000
    batch_size = 64

    # 加载数据
    print("Loading data...")
    codes = load_data(data_path, n_samples)
    actual_n = len(codes)
    print(f"Loaded {actual_n} samples")

    # 处理空样本
    is_empty = []
    for i in range(actual_n):
        if codes[i] is None or (isinstance(codes[i], float) and np.isnan(codes[i])) or str(codes[i]).strip() == "":
            codes[i] = "# empty"
            is_empty.append(True)
        else:
            codes[i] = str(codes[i])
            is_empty.append(False)

    # 加载模型
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    tokenizer, model = load_model(device)

    # 批量提取嵌入
    all_embeddings = np.zeros((actual_n, 768), dtype=np.float32)
    success_count = 0
    fail_count = 0

    for start in range(0, actual_n, batch_size):
        end = min(start + batch_size, actual_n)
        batch_codes = codes[start:end]

        try:
            batch_emb = extract_batch(batch_codes, tokenizer, model, device)
            all_embeddings[start:end] = batch_emb
            success_count += end - start
        except Exception as e:
            warnings.warn(f"Batch {start}-{end} failed: {e}")
            # 逐条重试
            for j in range(start, end):
                try:
                    single_emb = extract_batch([codes[j]], tokenizer, model, device)
                    all_embeddings[j] = single_emb[0]
                    success_count += 1
                except Exception as e2:
                    warnings.warn(f"Sample {j} failed: {e2}")
                    all_embeddings[j] = np.zeros(768, dtype=np.float32)
                    fail_count += 1

        if end % 1000 == 0 or end == actual_n:
            print(f"Processed {end}/{actual_n}")

    # 保存 parquet
    embedding_lists = [emb.tolist() for emb in all_embeddings]
    df_out = pd.DataFrame({
        "index": list(range(actual_n)),
        "embedding": embedding_lists,
    })
    parquet_path = os.path.join(output_dir, "test_set_codebert_embeddings.parquet")
    df_out.to_parquet(parquet_path, index=False)
    print(f"Saved parquet: {parquet_path}")

    # 保存 npy
    npy_path = os.path.join(output_dir, "test_set_codebert_embeddings.npy")
    np.save(npy_path, all_embeddings)
    print(f"Saved npy: {npy_path}")

    elapsed = time.time() - start_time
    print(f"\nDone! Total time: {elapsed:.1f}s")
    print(f"Success: {success_count}, Failed: {fail_count}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
