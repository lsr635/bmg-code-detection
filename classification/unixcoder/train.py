"""
UniXcoder Fine-tune 训练脚本
用于 AI 生成代码 vs 人类代码 二分类任务
使用 microsoft/unixcoder-base 的 [CLS] 表示 + 分类头
"""

import os
import json
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

# ============================================================
# 配置
# ============================================================
CONFIG = {
    # 模型
    "model_name": "microsoft/unixcoder-base",
    "max_length": 512,
    # 部分解冻：只解冻最后 N 层 transformer + 分类头
    "unfreeze_last_n_layers": 2,
    "batch_size": 16,
    "gradient_accumulation_steps": 2,   # 有效 batch_size = 32
    "backbone_lr": 5e-6,               # 解冻层的小学习率
    "classifier_lr": 1e-4,             # 分类头的学习率
    "weight_decay": 0.01,
    "max_epochs": 20,
    "warmup_ratio": 0.1,
    "early_stopping_patience": 5,
    "random_seed": 42,
    "fp16": True,
    "gradient_clip_max_norm": 1.0,
    "dropout_rate": 0.2,
    # 数据路径
    "train_path": "../data/data_with_all_features.parquet",
    "val_path": "../data/val_data_with_all_features.parquet",
    # 输出路径
    "output_dir": "output",
}


def add_language_prefix(code, language):
    """在代码前拼接真实语言名。让模型利用预训练中学到的语言知识。"""
    lang = str(language).strip().lower()
    return f"// language: {lang}\n{code}"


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
class CodeClassificationDataset(Dataset):
    def __init__(self, codes, labels, tokenizer, max_length):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        code = self.codes[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            code,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float32),
        }


# ============================================================
# 模型: UniXcoder + 分类头
# ============================================================
class UniXcoderClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.1, unfreeze_last_n=0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size  # 768

        # 先冻结全部 encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        # 解冻最后 N 层 transformer
        if unfreeze_last_n > 0:
            total_layers = len(self.encoder.encoder.layer)
            for i in range(total_layers - unfreeze_last_n, total_layers):
                for param in self.encoder.encoder.layer[i].parameters():
                    param.requires_grad = True
            print(f"  [Partial unfreeze] layers {total_layers - unfreeze_last_n}-{total_layers - 1} unfrozen")
        else:
            print("  [Encoder FROZEN] only classifier head is trainable")

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling: 平均所有非 padding token 的表示
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask
        logits = self.classifier(pooled)
        return logits


# ============================================================
# 训练一个 epoch
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, scheduler,
                    device, scaler, config):
    model.train()
    total_loss = 0.0
    n_samples = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device).unsqueeze(1)

        if config["fp16"] and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                loss = loss / config["gradient_accumulation_steps"]

            scaler.scale(loss).backward()

            if (step + 1) % config["gradient_accumulation_steps"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["gradient_clip_max_norm"]
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        else:
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss = loss / config["gradient_accumulation_steps"]
            loss.backward()

            if (step + 1) % config["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["gradient_clip_max_norm"]
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        total_loss += loss.item() * config["gradient_accumulation_steps"] * len(labels)
        n_samples += len(labels)

    return total_loss / n_samples


# ============================================================
# 评估
# ============================================================
@torch.no_grad()
def evaluate(model, loader, criterion, device, fp16=False):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_probs = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device).unsqueeze(1)

        if fp16:
            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
        else:
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits)
        total_loss += loss.item() * len(labels)
        n_samples += len(labels)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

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
# 主函数
# ============================================================
def main():
    set_seed(CONFIG["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # ------ 加载数据 ------
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Loading data...")

    full_train_df = pd.read_parquet(CONFIG["train_path"])
    orig_val_df = pd.read_parquet(CONFIG["val_path"])

    # ------ 把 C++ 从训练集拆出来做跨语言验证 ------
    full_train_df["lang_lower"] = full_train_df["language"].apply(lambda x: str(x).strip().lower())
    cpp_mask = full_train_df["lang_lower"] == "c++"
    cpp_df = full_train_df[cpp_mask].copy()
    train_df = full_train_df[~cpp_mask].copy()

    cross_val_df = cpp_df  # C++ ~971 samples
    print(f"  C++ held out for cross-lang val: {len(cpp_df)} samples")
    print(f"    C++ label dist: {cpp_df['label'].value_counts().to_dict()}")

    # 不加语言前缀，直接用原始代码
    train_codes = train_df["code"].tolist()
    train_labels = train_df["label"].values.astype(np.float32)

    main_val_codes = orig_val_df["code"].tolist()
    main_val_labels = orig_val_df["label"].values.astype(np.float32)

    cross_val_codes = cross_val_df["code"].tolist()
    cross_val_labels = cross_val_df["label"].values.astype(np.float32)

    # 统计
    print(f"  Train: {len(train_codes)} samples (pos={int(train_labels.sum())}, neg={int(len(train_labels) - train_labels.sum())})")
    print(f"  Train language dist: {train_df['lang_lower'].value_counts().to_dict()}")
    print(f"  Main Val:  {len(main_val_codes)} samples")
    print(f"  Cross Val (C++): {len(cross_val_codes)} samples")

    # ------ Tokenizer ------
    print(f"Loading tokenizer: {CONFIG['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])

    train_dataset = CodeClassificationDataset(
        train_codes, train_labels, tokenizer, CONFIG["max_length"]
    )
    main_val_dataset = CodeClassificationDataset(
        main_val_codes, main_val_labels, tokenizer, CONFIG["max_length"]
    )
    cross_val_dataset = CodeClassificationDataset(
        cross_val_codes, cross_val_labels, tokenizer, CONFIG["max_length"]
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    main_val_loader = DataLoader(
        main_val_dataset,
        batch_size=CONFIG["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    cross_val_loader = DataLoader(
        cross_val_dataset,
        batch_size=CONFIG["batch_size"] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # ------ 模型 ------
    print(f"Loading model: {CONFIG['model_name']}")
    model = UniXcoderClassifier(
        CONFIG["model_name"],
        dropout=CONFIG["dropout_rate"],
        unfreeze_last_n=CONFIG["unfreeze_last_n_layers"],
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # ------ 优化器（backbone 解冻层 + 分类头 不同学习率）------
    backbone_params = []
    classifier_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name:
            classifier_params.append(param)
        else:
            backbone_params.append(param)

    optimizer_groups = [
        {"params": classifier_params, "lr": CONFIG["classifier_lr"], "weight_decay": CONFIG["weight_decay"]},
    ]
    if backbone_params:
        optimizer_groups.insert(0, {
            "params": backbone_params, "lr": CONFIG["backbone_lr"], "weight_decay": CONFIG["weight_decay"],
        })
        print(f"  Backbone LR: {CONFIG['backbone_lr']}, Classifier LR: {CONFIG['classifier_lr']}")
    optimizer = AdamW(optimizer_groups)

    # ------ Scheduler ------
    total_steps = (
        len(train_loader) // CONFIG["gradient_accumulation_steps"] * CONFIG["max_epochs"]
    )
    warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ------ Loss (类别加权) ------
    num_pos = train_labels.sum()
    num_neg = len(train_labels) - num_pos
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"  pos_weight: {pos_weight.item():.4f}")

    # ------ AMP scaler ------
    scaler = None
    if CONFIG["fp16"] and torch.cuda.is_available():
        scaler = torch.amp.GradScaler("cuda")
        print("  Using FP16 mixed precision")

    # ------ 训练循环 ------
    best_val_auc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(CONFIG["output_dir"], "best_model.pt")

    print(f"\n{'=' * 60}")
    print(f"Training for max {CONFIG['max_epochs']} epochs")
    print(f"  Effective batch size: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
    print(f"  Total steps: {total_steps}, Warmup: {warmup_steps}")
    print(f"{'=' * 60}\n")

    for epoch in range(CONFIG["max_epochs"]):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] Epoch {epoch + 1}/{CONFIG['max_epochs']}")

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, scaler, CONFIG
        )

        # 主验证集指标（参考）
        main_val_metrics, _, _ = evaluate(
            model, main_val_loader, criterion, device, fp16=CONFIG["fp16"]
        )
        # 跨语言验证集指标（用于 early stopping）
        cross_val_metrics, _, _ = evaluate(
            model, cross_val_loader, criterion, device, fp16=CONFIG["fp16"]
        )

        current_lr = optimizer.param_groups[0]["lr"]
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"  [{ts}] train_loss={train_loss:.4f} | "
            f"main_val: auc={main_val_metrics['auc']:.4f} f1={main_val_metrics['f1']:.4f} | "
            f"cross_val(C++): auc={cross_val_metrics['auc']:.4f} f1={cross_val_metrics['f1']:.4f} | "
            f"lr={current_lr:.2e}"
        )

        # 用跨语言验证集的 AUC 做 early stopping
        if cross_val_metrics["auc"] > best_val_auc:
            best_val_auc = cross_val_metrics["auc"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": CONFIG,
                "epoch": epoch + 1,
                "main_val_metrics": main_val_metrics,
                "cross_val_metrics": cross_val_metrics,
            }, best_model_path)
            patience_counter = 0
            print(f"  ★ New best cross-lang AUC: {best_val_auc:.4f}, model saved")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["early_stopping_patience"]:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    # ------ 最终评估 ------
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    final_main, final_main_probs, final_main_labels = evaluate(
        model, main_val_loader, criterion, device, fp16=CONFIG["fp16"]
    )
    final_cross, final_cross_probs, final_cross_labels = evaluate(
        model, cross_val_loader, criterion, device, fp16=CONFIG["fp16"]
    )

    print(f"\n{'=' * 60}")
    print("Final Results (best model)")
    print(f"{'=' * 60}")
    print(f"  Main Val:")
    print(f"    AUC={final_main['auc']:.4f}  Acc={final_main['accuracy']:.4f}  F1={final_main['f1']:.4f}")
    cm_main = confusion_matrix(final_main_labels.astype(int), (final_main_probs >= 0.5).astype(int))
    print(f"    Confusion Matrix:\n{cm_main}")
    print(f"  Cross-lang Val (C++→unseen):")
    print(f"    AUC={final_cross['auc']:.4f}  Acc={final_cross['accuracy']:.4f}  F1={final_cross['f1']:.4f}")
    cm_cross = confusion_matrix(final_cross_labels.astype(int), (final_cross_probs >= 0.5).astype(int))
    print(f"    Confusion Matrix:\n{cm_cross}")

    # ------ 保存预测结果 ------
    val_pred_df = pd.DataFrame({
        "index": np.arange(len(main_val_labels)),
        "label": main_val_labels.astype(int),
        "prob": final_main_probs,
        "pred": (final_main_probs >= 0.5).astype(int),
    })
    val_pred_df.to_csv(
        os.path.join(CONFIG["output_dir"], "val_predictions.csv"), index=False
    )

    summary = {
        "main_val_metrics": final_main,
        "cross_val_metrics": final_cross,
        "config": CONFIG,
        "best_epoch": checkpoint["epoch"],
    }
    with open(os.path.join(CONFIG["output_dir"], "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # 同时保存 tokenizer 到输出目录方便推理
    tokenizer.save_pretrained(os.path.join(CONFIG["output_dir"], "tokenizer"))

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Results saved to {CONFIG['output_dir']}/")


if __name__ == "__main__":
    main()
