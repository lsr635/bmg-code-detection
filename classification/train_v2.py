"""
双分支 MLP 分类器 — 训练脚本 (v2)
支持:
  - 语言不变的相对熵特征 (Phase 1)
  - 消融实验: entropy_only / embed_only / both
  - 噪声增强提升泛化  - 独立训练/验证集 (无 k-fold)"""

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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)

# ============================================================
# 超参数配置
# ============================================================
CONFIG = {
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-3,
    "max_epochs": 100,
    "early_stopping_patience": 15,
    "dropout_rate": 0.4,
    "scheduler_patience": 5,
    "scheduler_factor": 0.5,
    "scheduler_min_lr": 1e-6,
    "random_seed": 42,
    "gradient_clip_max_norm": 1.0,
    # 特征模式: "both" | "entropy_only" | "embed_only"
    "feature_mode": "entropy_only",
    # 是否使用语言不变的相对熵特征（True=新特征，False=原始10维）
    "use_invariant_entropy": True,
    # 训练时嵌入噪声增强
    "noise_std": 0.05,
    # 数据路径
    "train_path": "data/data_with_all_features.parquet",
    "val_path": "data/val_data_with_all_features.parquet",
    # 输出路径
    "model_dir": "models/entropy_only",
    "scaler_dir": "scalers/entropy_only",
    "result_dir": "results/entropy_only",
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
# 语言不变特征变换 (Phase 1 核心)
# ============================================================
def make_language_invariant_features(df: pd.DataFrame) -> np.ndarray:
    """
    将原始 10 维熵统计量转换为语言不变的相对特征。
    输入 df 必须包含: entropy_mean, entropy_std, entropy_max, entropy_min,
                       entropy_median, entropy_skewness, entropy_kurtosis,
                       entropy_q25, entropy_q75, entropy_iqr
    输出: (n, 10) numpy array
    """
    feats = {}

    # 变异系数 — 衡量离散程度的归一化指标
    feats["entropy_cv"] = df["entropy_std"] / (df["entropy_mean"] + 1e-8)

    # 比值特征 — 消除绝对量纲
    feats["entropy_mean_max_ratio"] = df["entropy_mean"] / (df["entropy_max"] + 1e-8)
    feats["entropy_min_max_ratio"] = df["entropy_min"] / (df["entropy_max"] + 1e-8)
    feats["entropy_q25_q75_ratio"] = df["entropy_q25"] / (df["entropy_q75"] + 1e-8)
    feats["entropy_median_mean_ratio"] = df["entropy_median"] / (df["entropy_mean"] + 1e-8)
    feats["entropy_iqr_range_ratio"] = df["entropy_iqr"] / (
        df["entropy_max"] - df["entropy_min"] + 1e-8
    )

    # 形状特征（本身语言不变）
    feats["entropy_skewness"] = df["entropy_skewness"]
    feats["entropy_kurtosis"] = df["entropy_kurtosis"]

    # 不对称性
    feats["entropy_upper_lower_asym"] = (df["entropy_q75"] - df["entropy_median"]) / (
        df["entropy_median"] - df["entropy_q25"] + 1e-8
    )

    # 归一化位置
    feats["entropy_median_position"] = (df["entropy_median"] - df["entropy_min"]) / (
        df["entropy_max"] - df["entropy_min"] + 1e-8
    )

    result = pd.DataFrame(feats)
    # 处理 NaN / Inf
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result.values.astype(np.float32)


# ============================================================
# Dataset
# ============================================================
class CodeDataset(Dataset):
    def __init__(self, entropy_feats, embed_feats, labels,
                 noise_std=0.0, training=False):
        """
        entropy_feats: None 或 (n, d_ent) array
        embed_feats:   None 或 (n, d_emb) array
        """
        self.entropy = (
            torch.tensor(entropy_feats, dtype=torch.float32)
            if entropy_feats is not None else None
        )
        self.embed = (
            torch.tensor(embed_feats, dtype=torch.float32)
            if embed_feats is not None else None
        )
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        self.noise_std = noise_std
        self.training = training

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        ent = self.entropy[idx] if self.entropy is not None else torch.zeros(0)
        emb = self.embed[idx] if self.embed is not None else torch.zeros(0)
        if self.training and self.noise_std > 0:
            if self.embed is not None:
                emb = emb + torch.randn_like(emb) * self.noise_std
            if self.entropy is not None:
                ent = ent + torch.randn_like(ent) * self.noise_std
        return ent, emb, self.labels[idx]


# ============================================================
# 模型 — 支持三种特征模式
# ============================================================
class TwoBranchClassifier(nn.Module):
    def __init__(self, entropy_dim=10, embed_dim=768, dropout=0.3,
                 feature_mode="both"):
        super().__init__()
        self.feature_mode = feature_mode

        # 熵特征分支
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

        # 嵌入特征分支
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

        # 融合分支
        if feature_mode == "both":
            fusion_in = 160  # 32 + 128
        elif feature_mode == "entropy_only":
            fusion_in = 32
        else:  # embed_only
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
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=CONFIG["gradient_clip_max_norm"]
        )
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
# ============================================================
# 熵特征列名
# ============================================================
ENTROPY_COLS = [
    "entropy_mean", "entropy_std", "entropy_max", "entropy_min",
    "entropy_median", "entropy_skewness", "entropy_kurtosis",
    "entropy_q25", "entropy_q75", "entropy_iqr",
]
CODEBERT_COLS = [f"codebert_{i}" for i in range(768)]


def extract_features(df: pd.DataFrame, mode: str):
    """从 parquet DataFrame 中提取熵 / CodeBERT 特征和标签"""
    entropy_feats = None
    embed_feats = None

    if mode in ("both", "entropy_only"):
        raw_ent = df[ENTROPY_COLS]
        if CONFIG["use_invariant_entropy"]:
            entropy_feats = make_language_invariant_features(raw_ent)
        else:
            entropy_feats = raw_ent.values.astype(np.float32)
        # NaN/Inf 清理
        nan_count = np.isnan(entropy_feats).sum()
        inf_count = np.isinf(entropy_feats).sum()
        if nan_count > 0 or inf_count > 0:
            warnings.warn(
                f"Entropy features contain {nan_count} NaN and {inf_count} Inf, filling with 0"
            )
            entropy_feats = np.nan_to_num(entropy_feats, nan=0.0, posinf=0.0, neginf=0.0)

    if mode in ("both", "embed_only"):
        embed_feats = df[CODEBERT_COLS].values.astype(np.float32)
        nan_count = np.isnan(embed_feats).sum()
        inf_count = np.isinf(embed_feats).sum()
        if nan_count > 0 or inf_count > 0:
            warnings.warn(
                f"Embedding features: {nan_count} NaN, {inf_count} Inf, filling with 0"
            )
            embed_feats = np.nan_to_num(embed_feats, nan=0.0, posinf=0.0, neginf=0.0)

    labels = df["label"].values.astype(np.float32)
    return entropy_feats, embed_feats, labels


def load_data():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mode = CONFIG["feature_mode"]
    print(f"[{ts}] Loading data... (mode={mode})")

    train_df = pd.read_parquet(CONFIG["train_path"])
    val_df = pd.read_parquet(CONFIG["val_path"])
    print(f"  Train rows: {len(train_df)}, Val rows: {len(val_df)}")

    train_ent, train_emb, train_labels = extract_features(train_df, mode)
    val_ent, val_emb, val_labels = extract_features(val_df, mode)

    if train_ent is not None:
        print(f"  Entropy features: train {train_ent.shape}, val {val_ent.shape}")
    if train_emb is not None:
        print(f"  Embedding features: train {train_emb.shape}, val {val_emb.shape}")
    print(f"  Train labels: pos={int(train_labels.sum())}, neg={int(len(train_labels) - train_labels.sum())}")
    print(f"  Val labels:   pos={int(val_labels.sum())}, neg={int(len(val_labels) - val_labels.sum())}")

    return train_ent, train_emb, train_labels, val_ent, val_emb, val_labels


# ============================================================
# 主函数
# ============================================================
def main():
    set_seed(CONFIG["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = CONFIG["feature_mode"]
    print(f"Device: {device}")
    print(f"Feature mode: {mode}")
    print(f"Invariant entropy: {CONFIG['use_invariant_entropy']}")

    for d in [CONFIG["model_dir"], CONFIG["scaler_dir"], CONFIG["result_dir"]]:
        os.makedirs(d, exist_ok=True)

    train_ent, train_emb, train_labels, val_ent, val_emb, val_labels = load_data()

    # pos_weight
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    print(f"pos_weight: {pos_weight.item():.4f}")

    # --- 熵特征 scaler ---
    train_ent_scaled, val_ent_scaled = None, None
    entropy_dim = 0
    if train_ent is not None:
        ent_scaler = StandardScaler()
        train_ent_scaled = ent_scaler.fit_transform(train_ent)
        val_ent_scaled = ent_scaler.transform(val_ent)
        entropy_dim = train_ent_scaled.shape[1]
        with open(
            os.path.join(CONFIG["scaler_dir"], "entropy_scaler.pkl"), "wb"
        ) as f:
            pickle.dump(ent_scaler, f)

    # --- 嵌入特征 scaler ---
    train_emb_scaled, val_emb_scaled = None, None
    embed_dim = 0
    if train_emb is not None:
        emb_scaler = StandardScaler()
        train_emb_scaled = emb_scaler.fit_transform(train_emb)
        val_emb_scaled = emb_scaler.transform(val_emb)
        embed_dim = train_emb_scaled.shape[1]
        with open(
            os.path.join(CONFIG["scaler_dir"], "embed_scaler.pkl"), "wb"
        ) as f:
            pickle.dump(emb_scaler, f)

    # DataLoader
    train_dataset = CodeDataset(
        train_ent_scaled, train_emb_scaled, train_labels,
        noise_std=CONFIG["noise_std"], training=True,
    )
    val_dataset = CodeDataset(val_ent_scaled, val_emb_scaled, val_labels)
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0
    )

    # 模型
    model = TwoBranchClassifier(
        entropy_dim=entropy_dim,
        embed_dim=embed_dim,
        dropout=CONFIG["dropout_rate"],
        feature_mode=mode,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=CONFIG["scheduler_patience"],
        factor=CONFIG["scheduler_factor"],
        min_lr=CONFIG["scheduler_min_lr"],
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(CONFIG["model_dir"], "best_model.pt")

    for epoch in range(CONFIG["max_epochs"]):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, val_probs, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"  [{ts}] Epoch {epoch + 1:3d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"lr={current_lr:.1e}"
        )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["early_stopping_patience"]:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    # 最终评估
    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    final_metrics, final_probs, final_labels = evaluate(
        model, val_loader, criterion, device
    )
    cm = confusion_matrix(
        final_labels.astype(int), (final_probs >= 0.5).astype(int)
    )

    print(f"\n{'=' * 60}")
    print("Final Results on Validation Set")
    print(f"{'=' * 60}")
    print(f"  AUC:       {final_metrics['auc']:.4f}")
    print(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
    print(f"  F1:        {final_metrics['f1']:.4f}")
    print(f"  Precision: {final_metrics['precision']:.4f}")
    print(f"  Recall:    {final_metrics['recall']:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    # 保存预测结果
    val_pred_df = pd.DataFrame(
        {
            "index": np.arange(len(val_labels)),
            "label": val_labels.astype(int),
            "prob": final_probs,
            "pred": (final_probs >= 0.5).astype(int),
        }
    )
    val_pred_df.to_csv(
        os.path.join(CONFIG["result_dir"], "val_predictions_v2.csv"), index=False
    )

    summary = {
        "metrics": final_metrics,
        "config": CONFIG,
    }
    with open(os.path.join(CONFIG["result_dir"], "metrics_v2.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Results saved to {CONFIG['result_dir']}/")


if __name__ == "__main__":
    main()
