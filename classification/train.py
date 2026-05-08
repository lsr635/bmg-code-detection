"""
双分支 MLP 分类器 — 训练脚本
StarCoder 熵特征 + CodeBERT 嵌入特征 → AI/Human 分类
"""

import os
import json
import time
import random
import warnings
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)
from tqdm import tqdm

# ============================================================
# 超参数配置
# ============================================================
CONFIG = {
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 100,
    "early_stopping_patience": 15,
    "dropout_rate": 0.3,
    "scheduler_patience": 5,
    "scheduler_factor": 0.5,
    "scheduler_min_lr": 1e-6,
    "n_folds": 5,
    "random_seed": 42,
    "gradient_clip_max_norm": 1.0,
    # 数据路径
    "entropy_path": "data/starcoder/entropy_features_group_1.parquet",
    "embedding_path": "data/codebert/codebert_embeddings.npy",
    "label_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet",
    "num_samples": 20000,
    # 输出路径
    "model_dir": "models",
    "scaler_dir": "scalers",
    "result_dir": "results",
}


# ============================================================
# 固定随机种子
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Dataset
# ============================================================
class CodeDataset(Dataset):
    def __init__(self, entropy_feats, embed_feats, labels):
        self.entropy = torch.tensor(entropy_feats, dtype=torch.float32)
        self.embed = torch.tensor(embed_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.entropy[idx], self.embed[idx], self.labels[idx]


# ============================================================
# 模型
# ============================================================
class TwoBranchClassifier(nn.Module):
    def __init__(self, entropy_dim=10, embed_dim=768, dropout=0.3):
        super().__init__()
        # 熵特征分支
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
        # 嵌入特征分支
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
        # 融合分支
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
        out = self.fusion(combined)
        return out


# ============================================================
# 训练一个 epoch
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    n_samples = 0
    for entropy_b, embed_b, label_b in loader:
        entropy_b = entropy_b.to(device)
        embed_b = embed_b.to(device)
        label_b = label_b.to(device)

        optimizer.zero_grad()
        logits = model(entropy_b, embed_b)
        loss = criterion(logits, label_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG["gradient_clip_max_norm"])
        optimizer.step()

        total_loss += loss.item() * len(label_b)
        n_samples += len(label_b)

    return total_loss / n_samples


# ============================================================
# 评估
# ============================================================
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for entropy_b, embed_b, label_b in loader:
            entropy_b = entropy_b.to(device)
            embed_b = embed_b.to(device)
            label_b = label_b.to(device)

            logits = model(entropy_b, embed_b)
            loss = criterion(logits, label_b)
            probs = torch.sigmoid(logits)

            total_loss += loss.item() * len(label_b)
            n_samples += len(label_b)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(label_b.cpu().numpy())

    avg_loss = total_loss / n_samples
    all_probs = np.concatenate(all_probs).flatten()
    all_labels = np.concatenate(all_labels).flatten()
    preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": avg_loss,
        "auc": roc_auc_score(all_labels, all_probs),
        "accuracy": accuracy_score(all_labels, preds),
        "f1": f1_score(all_labels, preds, average="macro"),
        "precision": precision_score(all_labels, preds, average="macro"),
        "recall": recall_score(all_labels, preds, average="macro"),
    }
    return metrics, all_probs, all_labels


# ============================================================
# 加载数据
# ============================================================
def load_data():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Loading data...")

    # 熵特征
    ent_df = pd.read_parquet(CONFIG["entropy_path"])
    ent_df = ent_df.sort_values("index").reset_index(drop=True)
    entropy_cols = [c for c in ent_df.columns if c != "index"]
    entropy_feats = ent_df[entropy_cols].values.astype(np.float32)

    # NaN/Inf 检查
    nan_count = np.isnan(entropy_feats).sum()
    inf_count = np.isinf(entropy_feats).sum()
    if nan_count > 0 or inf_count > 0:
        warnings.warn(f"Entropy features contain {nan_count} NaN and {inf_count} Inf values, filling with 0")
        entropy_feats = np.nan_to_num(entropy_feats, nan=0.0, posinf=0.0, neginf=0.0)

    # CodeBERT 嵌入
    embed_feats = np.load(CONFIG["embedding_path"]).astype(np.float32)
    nan_count = np.isnan(embed_feats).sum()
    inf_count = np.isinf(embed_feats).sum()
    if nan_count > 0 or inf_count > 0:
        warnings.warn(f"Embedding features contain {nan_count} NaN and {inf_count} Inf values, filling with 0")
        embed_feats = np.nan_to_num(embed_feats, nan=0.0, posinf=0.0, neginf=0.0)

    # 标签 — 从 task_a_training_set_1.parquet 前 20000 条获取
    label_df = pd.read_parquet(CONFIG["label_path"])
    labels = label_df["label"].iloc[:CONFIG["num_samples"]].values.astype(np.float32)

    # Sanity check
    assert entropy_feats.shape[0] == embed_feats.shape[0] == len(labels), \
        f"Row mismatch: entropy={entropy_feats.shape[0]}, embed={embed_feats.shape[0]}, labels={len(labels)}"

    print(f"  Entropy features: {entropy_feats.shape}")
    print(f"  Embedding features: {embed_feats.shape}")
    print(f"  Labels: {labels.shape} | pos={int(labels.sum())}, neg={int(len(labels) - labels.sum())}")
    return entropy_feats, embed_feats, labels


# ============================================================
# 主函数
# ============================================================
def main():
    set_seed(CONFIG["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 创建输出目录
    for d in [CONFIG["model_dir"], CONFIG["scaler_dir"], CONFIG["result_dir"]]:
        os.makedirs(d, exist_ok=True)

    # 加载数据
    entropy_feats, embed_feats, labels = load_data()

    # 计算 pos_weight
    num_pos = labels.sum()
    num_neg = len(labels) - num_pos
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    print(f"pos_weight: {pos_weight.item():.4f}")

    # K-Fold
    skf = StratifiedKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["random_seed"])
    fold_metrics = []
    oof_probs = np.zeros(len(labels))
    oof_indices = np.zeros(len(labels), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(skf.split(entropy_feats, labels)):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'='*60}")
        print(f"[{ts}] Fold {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")

        # 分割数据
        train_entropy, val_entropy = entropy_feats[train_idx], entropy_feats[val_idx]
        train_embed, val_embed = embed_feats[train_idx], embed_feats[val_idx]
        train_labels, val_labels = labels[train_idx], labels[val_idx]

        # StandardScaler — 只在训练集上 fit
        entropy_scaler = StandardScaler()
        embed_scaler = StandardScaler()

        train_entropy = entropy_scaler.fit_transform(train_entropy)
        val_entropy = entropy_scaler.transform(val_entropy)

        train_embed = embed_scaler.fit_transform(train_embed)
        val_embed = embed_scaler.transform(val_embed)

        # 保存 scaler
        with open(os.path.join(CONFIG["scaler_dir"], f"entropy_scaler_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(entropy_scaler, f)
        with open(os.path.join(CONFIG["scaler_dir"], f"embed_scaler_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(embed_scaler, f)

        # DataLoader
        train_dataset = CodeDataset(train_entropy, train_embed, train_labels)
        val_dataset = CodeDataset(val_entropy, val_embed, val_labels)
        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

        # 模型 / 优化器 / 调度器
        model = TwoBranchClassifier(
            entropy_dim=train_entropy.shape[1],
            embed_dim=train_embed.shape[1],
            dropout=CONFIG["dropout_rate"],
        ).to(device)

        optimizer = AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", patience=CONFIG["scheduler_patience"],
            factor=CONFIG["scheduler_factor"], min_lr=CONFIG["scheduler_min_lr"],
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_val_auc = 0.0
        patience_counter = 0
        best_model_path = os.path.join(CONFIG["model_dir"], f"fold_{fold}_best.pt")

        # 训练循环
        for epoch in range(CONFIG["max_epochs"]):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics, val_probs, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_metrics["loss"])

            current_lr = optimizer.param_groups[0]["lr"]
            ts = datetime.now().strftime("%H:%M:%S")
            print(
                f"  [{ts}] Epoch {epoch+1:3d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_auc={val_metrics['auc']:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | "
                f"val_f1={val_metrics['f1']:.4f} | "
                f"lr={current_lr:.1e}"
            )

            # Early stopping (monitor: val_auc)
            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                torch.save(model.state_dict(), best_model_path)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["early_stopping_patience"]:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # 加载最优模型做最终评估
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        final_metrics, final_probs, final_labels = evaluate(model, val_loader, criterion, device)
        cm = confusion_matrix(final_labels.astype(int), (final_probs >= 0.5).astype(int))

        print(f"\n  Fold {fold+1} Best Results:")
        print(f"    AUC:       {final_metrics['auc']:.4f}")
        print(f"    Accuracy:  {final_metrics['accuracy']:.4f}")
        print(f"    F1:        {final_metrics['f1']:.4f}")
        print(f"    Precision: {final_metrics['precision']:.4f}")
        print(f"    Recall:    {final_metrics['recall']:.4f}")
        print(f"    Confusion Matrix:\n{cm}")

        fold_metrics.append(final_metrics)
        oof_probs[val_idx] = final_probs
        oof_indices[val_idx] = val_idx

    # ============================================================
    # 汇总结果
    # ============================================================
    print(f"\n{'='*60}")
    print("5-Fold Cross-Validation Summary")
    print(f"{'='*60}")
    for key in ["auc", "accuracy", "f1", "precision", "recall"]:
        vals = [m[key] for m in fold_metrics]
        print(f"  {key:>10s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # 保存 OOF predictions
    oof_df = pd.DataFrame({
        "index": np.arange(len(labels)),
        "label": labels.astype(int),
        "prob": oof_probs,
        "pred": (oof_probs >= 0.5).astype(int),
    })
    oof_df.to_csv(os.path.join(CONFIG["result_dir"], "oof_predictions.csv"), index=False)

    # 保存 metrics
    summary = {
        "folds": fold_metrics,
        "mean": {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]},
        "std": {k: float(np.std([m[k] for m in fold_metrics])) for k in fold_metrics[0]},
        "config": CONFIG,
    }
    with open(os.path.join(CONFIG["result_dir"], "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Results saved to {CONFIG['result_dir']}/")


if __name__ == "__main__":
    main()
