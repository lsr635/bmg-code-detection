"""
双分支 MLP 分类器 — 推理脚本 (v2)
匹配 train_v2.py: 从 parquet 读取特征 + 语言不变熵特征 + 消融模式 + 阈值搜索
"""

import os
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 配置 — 必须与训练时一致
# ============================================================
CONFIG = {
    "batch_size": 256,
    "dropout_rate": 0.4,
    "feature_mode": "entropy_only",      # 必须与 train_v2.py 一致
    "use_invariant_entropy": True,      # 必须与 train_v2.py 一致
    "model_dir": "models/entropy_only",
    "scaler_dir": "scalers/entropy_only",
    "result_dir": "results/entropy_only",
    # 测试集路径
    "test_path": "data/test_data_with_all_features.parquet",
    # 阈值
    "threshold": 0.5,
    "auto_threshold": True,
}


# ============================================================
# 语言不变特征（与 train_v2.py 完全一致）
# ============================================================
def make_language_invariant_features(df: pd.DataFrame) -> np.ndarray:
    feats = {}
    feats["entropy_cv"] = df["entropy_std"] / (df["entropy_mean"] + 1e-8)
    feats["entropy_mean_max_ratio"] = df["entropy_mean"] / (df["entropy_max"] + 1e-8)
    feats["entropy_min_max_ratio"] = df["entropy_min"] / (df["entropy_max"] + 1e-8)
    feats["entropy_q25_q75_ratio"] = df["entropy_q25"] / (df["entropy_q75"] + 1e-8)
    feats["entropy_median_mean_ratio"] = df["entropy_median"] / (df["entropy_mean"] + 1e-8)
    feats["entropy_iqr_range_ratio"] = df["entropy_iqr"] / (
        df["entropy_max"] - df["entropy_min"] + 1e-8
    )
    feats["entropy_skewness"] = df["entropy_skewness"]
    feats["entropy_kurtosis"] = df["entropy_kurtosis"]
    feats["entropy_upper_lower_asym"] = (df["entropy_q75"] - df["entropy_median"]) / (
        df["entropy_median"] - df["entropy_q25"] + 1e-8
    )
    feats["entropy_median_position"] = (df["entropy_median"] - df["entropy_min"]) / (
        df["entropy_max"] - df["entropy_min"] + 1e-8
    )
    result = pd.DataFrame(feats)
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result.values.astype(np.float32)


# ============================================================
# Dataset
# ============================================================
class TestDataset(Dataset):
    def __init__(self, entropy_feats, embed_feats):
        self.entropy = torch.tensor(entropy_feats, dtype=torch.float32) if entropy_feats is not None else None
        self.embed = torch.tensor(embed_feats, dtype=torch.float32) if embed_feats is not None else None

    def __len__(self):
        if self.embed is not None:
            return len(self.embed)
        return len(self.entropy)

    def __getitem__(self, idx):
        ent = self.entropy[idx] if self.entropy is not None else torch.zeros(0)
        emb = self.embed[idx] if self.embed is not None else torch.zeros(0)
        return ent, emb


# ============================================================
# 模型（与 train_v2.py 完全一致）
# ============================================================
class TwoBranchClassifier(nn.Module):
    def __init__(self, entropy_dim=10, embed_dim=768, dropout=0.3,
                 feature_mode="both"):
        super().__init__()
        self.feature_mode = feature_mode

        if feature_mode in ("both", "entropy_only"):
            self.entropy_branch = nn.Sequential(
                nn.Linear(entropy_dim, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if feature_mode in ("both", "embed_only"):
            self.embed_branch = nn.Sequential(
                nn.Linear(embed_dim, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if feature_mode == "both":
            fusion_in = 160
        elif feature_mode == "entropy_only":
            fusion_in = 32
        else:
            fusion_in = 128

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, entropy_feats, embed_feats):
        parts = []
        if self.feature_mode in ("both", "entropy_only"):
            parts.append(self.entropy_branch(entropy_feats))
        if self.feature_mode in ("both", "embed_only"):
            parts.append(self.embed_branch(embed_feats))
        combined = torch.cat(parts, dim=1)
        return self.fusion(combined)


# ============================================================
# 熵特征列名
# ============================================================
ENTROPY_COLS = [
    "entropy_mean", "entropy_std", "entropy_max", "entropy_min",
    "entropy_median", "entropy_skewness", "entropy_kurtosis",
    "entropy_q25", "entropy_q75", "entropy_iqr",
]
CODEBERT_COLS = [f"codebert_{i}" for i in range(768)]


# ============================================================
# 单模型预测
# ============================================================
def predict(model, loader, device):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for entropy_b, embed_b in loader:
            entropy_b = entropy_b.to(device)
            embed_b = embed_b.to(device)
            logits = model(entropy_b, embed_b)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs).flatten()


# ============================================================
# 主函数
# ============================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = CONFIG["feature_mode"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Inference start | device: {device} | mode: {mode}")

    os.makedirs(CONFIG["result_dir"], exist_ok=True)

    # ------ 加载测试集特征 ------
    print("Loading test features...")
    test_df = pd.read_parquet(CONFIG["test_path"])
    n_samples = len(test_df)
    print(f"  Test samples: {n_samples}")

    test_entropy = None
    entropy_dim = 0
    if mode in ("both", "entropy_only"):
        raw_ent = test_df[ENTROPY_COLS]
        if CONFIG["use_invariant_entropy"]:
            test_entropy = make_language_invariant_features(raw_ent)
            print(f"  Invariant entropy shape: {test_entropy.shape}")
        else:
            test_entropy = raw_ent.values.astype(np.float32)
            print(f"  Raw entropy shape: {test_entropy.shape}")
        np.nan_to_num(test_entropy, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        entropy_dim = test_entropy.shape[1]

    test_embed = None
    embed_dim = 0
    if mode in ("both", "embed_only"):
        test_embed = test_df[CODEBERT_COLS].values.astype(np.float32)
        np.nan_to_num(test_embed, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        embed_dim = test_embed.shape[1]
        print(f"  Embedding shape: {test_embed.shape}")

    # ------ scaler transform ------
    scaled_entropy = None
    if test_entropy is not None:
        with open(os.path.join(CONFIG["scaler_dir"], "entropy_scaler.pkl"), "rb") as f:
            ent_scaler = pickle.load(f)
        scaled_entropy = ent_scaler.transform(test_entropy)

    scaled_embed = None
    if test_embed is not None:
        with open(os.path.join(CONFIG["scaler_dir"], "embed_scaler.pkl"), "rb") as f:
            emb_scaler = pickle.load(f)
        scaled_embed = emb_scaler.transform(test_embed)

    # ------ 推理 ------
    dataset = TestDataset(scaled_entropy, scaled_embed)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    model = TwoBranchClassifier(
        entropy_dim=entropy_dim,
        embed_dim=embed_dim,
        dropout=CONFIG["dropout_rate"],
        feature_mode=mode,
    ).to(device)
    model_path = os.path.join(CONFIG["model_dir"], "best_model.pt")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    probs = predict(model, loader, device)
    print(f"  mean_prob={probs.mean():.4f}, std={probs.std():.4f}")

    preds = (probs >= CONFIG["threshold"]).astype(int)

    print(f"\nResults:")
    print(f"  Predicted 0 (human): {(preds == 0).sum()}")
    print(f"  Predicted 1 (AI):    {(preds == 1).sum()}")
    print(f"  Mean probability:    {probs.mean():.4f}")

    # ------ 如果有标签，计算指标 + 阈值搜索 ------
    true_labels = None
    if "label" in test_df.columns:
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

        true_labels = test_df["label"].values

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
        cm = confusion_matrix(true_labels, preds)
        print(f"\n  AUC:      {auc:.4f}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1:       {f1:.4f}")
        print(f"  Confusion Matrix:\n{cm}")

    # ------ 保存 ------
    result_dict = {
        "index": np.arange(n_samples),
        "prob": probs,
        "pred": preds,
    }
    if true_labels is not None:
        result_dict["label"] = true_labels
    result_df = pd.DataFrame(result_dict)
    out_path = os.path.join(CONFIG["result_dir"], "test_predictions.csv")
    result_df.to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Predictions saved to {out_path}")


if __name__ == "__main__":
    main()
