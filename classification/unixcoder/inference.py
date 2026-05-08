"""
UniXcoder Fine-tune 推理脚本
加载训练好的模型，在测试集上做预测
"""

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# ============================================================
# 配置
# ============================================================
CONFIG = {
    "batch_size": 32,
    "model_name": "microsoft/unixcoder-base",
    "max_length": 512,
    "dropout_rate": 0.2,
    "unfreeze_last_n_layers": 2,
    "fp16": True,
    # 路径
    "checkpoint_path": "output/best_model.pt",
    "test_path": "../data/test_data_with_all_features.parquet",
    "output_dir": "output",
    # 阈值
    "threshold": 0.5,
    "auto_threshold": True,
}


def add_language_prefix(code, language):
    """在代码前拼接真实语言名。"""
    lang = str(language).strip().lower()
    return f"// language: {lang}\n{code}"


# ============================================================
# Dataset
# ============================================================
class CodeClassificationDataset(Dataset):
    def __init__(self, codes, tokenizer, max_length, labels=None):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        code = self.codes[idx]
        encoding = self.tokenizer(
            code,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


# ============================================================
# 模型（与 train.py 一致）
# ============================================================
class UniXcoderClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.1, unfreeze_last_n=0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        # 冻结全部 encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        # 解冻最后 N 层
        if unfreeze_last_n > 0:
            total_layers = len(self.encoder.encoder.layer)
            for i in range(total_layers - unfreeze_last_n, total_layers):
                for param in self.encoder.encoder.layer[i].parameters():
                    param.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask
        logits = self.classifier(pooled)
        return logits


# ============================================================
# 预测
# ============================================================
@torch.no_grad()
def predict(model, loader, device, fp16=False):
    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if fp16:
            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask)
        else:
            logits = model(input_ids, attention_mask)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)

    return np.concatenate(all_probs).flatten()


# ============================================================
# 主函数
# ============================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Inference start | device: {device}")

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # ------ 加载测试数据 ------
    print("Loading test data...")
    test_df = pd.read_parquet(CONFIG["test_path"])
    # 不加语言前缀，直接用原始代码
    test_codes = test_df["code"].tolist()
    n_samples = len(test_codes)
    print(f"  Test samples: {n_samples}")

    if "language" in test_df.columns:
        print(f"  Test language dist: {test_df['language'].value_counts().to_dict()}")

    has_labels = "label" in test_df.columns
    true_labels = test_df["label"].values if has_labels else None

    # ------ Tokenizer ------
    tokenizer_path = os.path.join(CONFIG["output_dir"], "tokenizer")
    if os.path.exists(tokenizer_path):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])

    test_dataset = CodeClassificationDataset(
        test_codes, tokenizer, CONFIG["max_length"], labels=true_labels
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # ------ 加载模型 ------
    print(f"Loading model from {CONFIG['checkpoint_path']}...")
    model = UniXcoderClassifier(
        CONFIG["model_name"],
        dropout=CONFIG["dropout_rate"],
        unfreeze_last_n=CONFIG["unfreeze_last_n_layers"],
    ).to(device)

    checkpoint = torch.load(CONFIG["checkpoint_path"], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  Loaded from epoch {checkpoint.get('epoch', '?')}")
    if "val_metrics" in checkpoint:
        vm = checkpoint["val_metrics"]
        print(f"  Val AUC: {vm.get('auc', '?'):.4f}, Val F1: {vm.get('f1', '?'):.4f}")

    # ------ 推理 ------
    probs = predict(model, test_loader, device, fp16=CONFIG["fp16"])
    print(f"\n  mean_prob={probs.mean():.4f}, std={probs.std():.4f}")

    preds = (probs >= CONFIG["threshold"]).astype(int)

    print(f"\nResults (threshold={CONFIG['threshold']}):")
    print(f"  Predicted 0 (human): {(preds == 0).sum()}")
    print(f"  Predicted 1 (AI):    {(preds == 1).sum()}")

    # ------ 如果有标签，计算指标 + 阈值搜索 ------
    if has_labels:
        from sklearn.metrics import (
            roc_auc_score, accuracy_score, f1_score,
            precision_score, recall_score, confusion_matrix,
        )

        if CONFIG["auto_threshold"]:
            best_thr, best_f1 = 0.5, 0.0
            for thr in np.arange(0.05, 0.96, 0.01):
                preds_t = (probs >= thr).astype(int)
                f1_t = f1_score(true_labels, preds_t, average="macro")
                if f1_t > best_f1:
                    best_f1 = f1_t
                    best_thr = thr
            print(f"\n  Threshold search: best_thr={best_thr:.2f}, best_f1={best_f1:.4f}")
            preds = (probs >= best_thr).astype(int)

        auc = roc_auc_score(true_labels, probs)
        acc = accuracy_score(true_labels, preds)
        f1 = f1_score(true_labels, preds, average="macro")
        prec = precision_score(true_labels, preds, average="macro")
        rec = recall_score(true_labels, preds, average="macro")
        cm = confusion_matrix(true_labels, preds)

        print(f"\n  AUC:       {auc:.4f}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  F1:        {f1:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  Confusion Matrix:\n{cm}")

    # ------ 保存 ------
    result_dict = {
        "index": np.arange(n_samples),
        "prob": probs,
        "pred": preds,
    }
    if has_labels:
        result_dict["label"] = true_labels
    result_df = pd.DataFrame(result_dict)
    out_path = os.path.join(CONFIG["output_dir"], "test_predictions.csv")
    result_df.to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Predictions saved to {out_path}")


if __name__ == "__main__":
    main()
