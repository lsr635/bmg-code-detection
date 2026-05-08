"""
双分支 MLP 分类器 — 5折 Ensemble 推理脚本
加载 5 个折的模型和 scaler，对测试集做概率平均预测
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
# 配置
# ============================================================
CONFIG = {
    "batch_size": 256,
    "n_folds": 5,
    "dropout_rate": 0.3,
    "model_dir": "models",
    "scaler_dir": "scalers",
    "result_dir": "results",
    # === 测试集特征路径（需要提前提取好） ===
    "test_entropy_path": "data/starcoder/entropy_features_test.parquet",
    "test_embedding_path": "data/codebert/test_set_codebert_embeddings.npy",
    # === 测试集标签（如果有，用于评估；没有则设为 None） ===
    "test_label_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet",
    "threshold": 0.5,
}


# ============================================================
# Dataset（推理用，无标签）
# ============================================================
class TestDataset(Dataset):
    def __init__(self, entropy_feats, embed_feats):
        self.entropy = torch.tensor(entropy_feats, dtype=torch.float32)
        self.embed = torch.tensor(embed_feats, dtype=torch.float32)

    def __len__(self):
        return len(self.entropy)

    def __getitem__(self, idx):
        return self.entropy[idx], self.embed[idx]


# ============================================================
# 模型（与训练时完全一致）
# ============================================================
class TwoBranchClassifier(nn.Module):
    def __init__(self, entropy_dim=10, embed_dim=768, dropout=0.3):
        super().__init__()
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
        self.fusion = nn.Sequential(
            nn.Linear(160, 64),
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
        e = self.entropy_branch(entropy_feats)
        c = self.embed_branch(embed_feats)
        combined = torch.cat([e, c], dim=1)
        return self.fusion(combined)


# ============================================================
# 单模型预测
# ============================================================
def predict_one_fold(model, loader, device):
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
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Inference start | device: {device}")

    os.makedirs(CONFIG["result_dir"], exist_ok=True)

    # ------ 加载测试集特征 ------
    print("Loading test features...")
    ent_df = pd.read_parquet(CONFIG["test_entropy_path"])
    ent_df = ent_df.sort_values("index").reset_index(drop=True)
    entropy_cols = [c for c in ent_df.columns if c != "index"]
    test_entropy = ent_df[entropy_cols].values.astype(np.float32)

    test_embed = np.load(CONFIG["test_embedding_path"]).astype(np.float32)

    # NaN/Inf 处理
    for name, arr in [("entropy", test_entropy), ("embedding", test_embed)]:
        nan_cnt = np.isnan(arr).sum()
        inf_cnt = np.isinf(arr).sum()
        if nan_cnt > 0 or inf_cnt > 0:
            warnings.warn(f"Test {name} has {nan_cnt} NaN, {inf_cnt} Inf — filling with 0")
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    assert test_entropy.shape[0] == test_embed.shape[0], \
        f"Row mismatch: entropy={test_entropy.shape[0]}, embed={test_embed.shape[0]}"
    n_samples = test_entropy.shape[0]
    print(f"  Test samples: {n_samples}")
    print(f"  Entropy shape: {test_entropy.shape}")
    print(f"  Embedding shape: {test_embed.shape}")

    # ------ 5 折 Ensemble 预测 ------
    all_fold_probs = np.zeros((CONFIG["n_folds"], n_samples))

    for fold in range(CONFIG["n_folds"]):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"  [{ts}] Fold {fold + 1}/{CONFIG['n_folds']} predicting...")

        # 加载该折的 scaler
        with open(os.path.join(CONFIG["scaler_dir"], f"entropy_scaler_fold_{fold}.pkl"), "rb") as f:
            entropy_scaler = pickle.load(f)
        with open(os.path.join(CONFIG["scaler_dir"], f"embed_scaler_fold_{fold}.pkl"), "rb") as f:
            embed_scaler = pickle.load(f)

        # transform（用训练时 fit 的 scaler，不重新 fit）
        scaled_entropy = entropy_scaler.transform(test_entropy)
        scaled_embed = embed_scaler.transform(test_embed)

        # DataLoader
        dataset = TestDataset(scaled_entropy, scaled_embed)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

        # 加载模型
        model = TwoBranchClassifier(
            entropy_dim=scaled_entropy.shape[1],
            embed_dim=scaled_embed.shape[1],
            dropout=CONFIG["dropout_rate"],
        ).to(device)
        model_path = os.path.join(CONFIG["model_dir"], f"fold_{fold}_best.pt")
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

        # 预测
        fold_probs = predict_one_fold(model, loader, device)
        all_fold_probs[fold] = fold_probs
        print(f"    mean_prob={fold_probs.mean():.4f}, std={fold_probs.std():.4f}")

    # ------ 概率平均 ------
    ensemble_probs = all_fold_probs.mean(axis=0)
    ensemble_preds = (ensemble_probs >= CONFIG["threshold"]).astype(int)

    print(f"\nEnsemble results:")
    print(f"  Predicted 0 (human): {(ensemble_preds == 0).sum()}")
    print(f"  Predicted 1 (AI):    {(ensemble_preds == 1).sum()}")
    print(f"  Mean probability:    {ensemble_probs.mean():.4f}")

    # ------ 如果有标签，计算指标 ------
    if CONFIG["test_label_path"] and os.path.exists(CONFIG["test_label_path"]):
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
        label_df = pd.read_parquet(CONFIG["test_label_path"])
        if "label" in label_df.columns and len(label_df) == n_samples:
            true_labels = label_df["label"].values
            auc = roc_auc_score(true_labels, ensemble_probs)
            acc = accuracy_score(true_labels, ensemble_preds)
            f1 = f1_score(true_labels, ensemble_preds, average="macro")
            cm = confusion_matrix(true_labels, ensemble_preds)
            print(f"\n  AUC:      {auc:.4f}")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  F1:       {f1:.4f}")
            print(f"  Confusion Matrix:\n{cm}")
        else:
            print("  Label file found but row count mismatch or no 'label' column, skipping evaluation.")

    # ------ 保存结果 ------
    result_df = pd.DataFrame({
        "index": np.arange(n_samples),
        "prob": ensemble_probs,
        "pred": ensemble_preds,
    })
    out_path = os.path.join(CONFIG["result_dir"], "test_predictions.csv")
    result_df.to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Predictions saved to {out_path}")


if __name__ == "__main__":
    main()
