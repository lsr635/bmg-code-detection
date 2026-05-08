"""
Phase 2 v3: 微调 UnixCoder 用于 AI/Human 代码分类
改进: 语言无关预处理 + 增强数据增强 + 标签平滑 + Cosine退火
      + Temperature Scaling + OOF阈值搜索 + C++下采样 + 转译数据加载
"""

import os
import re
import random
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# 配置
# ============================================================
CONFIG = {
    "model_name": "microsoft/unixcoder-base",
    "max_length": 512,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "num_epochs": 5,
    "warmup_ratio": 0.1,
    "freeze_layers": 3,              # 冻结前 N 层 encoder（共12层），少冻结让更多层学习泛化特征
    "augment_prob": 0.6,             # 训练时数据增强概率（提高以增强泛化）
    "label_smoothing": 0.1,          # 标签平滑，降低过度自信
    "n_folds": 5,
    "seed": 42,
    "fp16": True,
    # 语言下采样
    "python_max_samples": 30000,
    "cpp_max_samples": 8000,         # C++ 下采样，防止 C++ 远超其它非 Python 语言
    # 转译增强数据（transpile_augment.py 生成）
    "transpiled_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_transpiled_augment.parquet",
    # 数据路径
    "train_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet",
    "val_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_validation_set.parquet",
    "test_data_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet",
    "num_samples": None,  # None = 使用全部数据
    # 输出路径
    "output_dir": "models/unixcoder_finetuned_v3",
    "result_dir": "results/unixcoder_v3",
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
# 语言无关的代码预处理（始终应用）
# ============================================================
# 匹配各语言的 import/include/using/require 等导入语句
_IMPORT_PATTERNS = re.compile(
    r'^\s*(?:'
    r'import\s|from\s\S+\s+import\s|'      # Python
    r'#include\s|'                           # C/C++
    r'using\s+(?:namespace\s+)?|'            # C#/C++
    r'require\s*[\(\']|'                     # JS/PHP/Ruby
    r'const\s+\w+\s*=\s*require\s*\(|'       # JS require
    r'package\s+\w|'                         # Java/Go
    r'import\s+\(|'                          # Go multi-import
    r'use\s+\w'                               # Rust/PHP
    r').*$', re.MULTILINE
)

# 语言特征性关键词 → 替换为通用 token，降低语言指纹
_LANG_KEYWORDS = re.compile(
    r'\b(?:'
    r'def |class |elif |lambda |yield |'
    r'public |private |protected |static |void |'
    r'func |interface |struct |'
    r'function |var |let |const |'
    r'namespace |virtual |override |'
    r'fn |impl |pub |mod |'
    r'package |throws |extends |implements'
    r')\b'
)


def normalize_code(code: str) -> str:
    """语言无关的代码标准化，始终应用于训练和推理"""
    # 1. 移除 import/include 行（强语言指纹）
    code = _IMPORT_PATTERNS.sub('', code)
    # 2. 压缩连续空行为单个
    code = re.sub(r'\n{3,}', '\n\n', code)
    return code.strip()


# ============================================================
# 数据增强（仅训练时随机应用）
# ============================================================
def augment_code(code: str) -> str:
    """对代码做数据增强，提升跨语言泛化"""

    def remove_comments(c):
        lines = c.split("\n")
        lines = [
            l for l in lines
            if not l.strip().startswith("#")
            and not l.strip().startswith("//")
            and not l.strip().startswith("/*")
            and not l.strip().startswith("*")
        ]
        return "\n".join(lines)

    def remove_blank_lines(c):
        lines = c.split("\n")
        lines = [l for l in lines if l.strip()]
        return "\n".join(lines)

    def random_crop(c):
        lines = c.split("\n")
        if len(lines) > 10:
            start = random.randint(0, len(lines) // 3)
            end = random.randint(2 * len(lines) // 3, len(lines))
            lines = lines[start:end]
        return "\n".join(lines)

    def mask_lang_keywords(c):
        """随机将语言关键词替换为 <KEYWORD>，迫使模型忽略语言语法"""
        def _replace(m):
            return '<KEYWORD> ' if random.random() < 0.5 else m.group(0)
        return _LANG_KEYWORDS.sub(_replace, c)

    def shuffle_top_level_blocks(c):
        """随机打乱顶层代码块，破坏语言特有的排布模式"""
        blocks = re.split(r'\n(?=\S)', c)
        if len(blocks) > 2:
            random.shuffle(blocks)
        return '\n'.join(blocks)

    augmentations = [
        remove_comments, remove_blank_lines, random_crop,
        mask_lang_keywords, shuffle_top_level_blocks,
    ]
    n_aug = random.randint(1, 3)
    chosen = random.sample(augmentations, min(n_aug, len(augmentations)))
    for aug in chosen:
        code = aug(code)
    return code


# ============================================================
# Dataset
# ============================================================
class CodeDataset(Dataset):
    def __init__(self, codes, labels, tokenizer, max_len, training=False,
                 augment_prob=0.0):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.training = training
        self.augment_prob = augment_prob

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        code = str(self.codes[idx]) if self.codes[idx] is not None else ""

        # 语言无关预处理（始终应用）
        code = normalize_code(code)

        # 训练时数据增强
        if self.training and random.random() < self.augment_prob:
            code = augment_code(code)

        encoding = self.tokenizer(
            code,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ============================================================
# 模型准备
# ============================================================
def prepare_model(model_name, freeze_layers, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    # 冻结 embedding 层
    for param in model.roberta.embeddings.parameters():
        param.requires_grad = False

    # 冻结前 N 层 encoder
    for layer in model.roberta.encoder.layer[:freeze_layers]:
        for param in layer.parameters():
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({trainable / total * 100:.1f}%)")

    model = model.to(device)
    return model


# ============================================================
# 训练一个 epoch
# ============================================================
def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, scaler):
    model.train()
    total_loss = 0.0
    n_samples = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item() * len(labels)
        n_samples += len(labels)

    return total_loss / n_samples


# ============================================================
# 评估
# ============================================================
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]  # AI 概率

            total_loss += loss.item() * len(labels)
            n_samples += len(labels)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / n_samples
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": avg_loss,
        "auc": roc_auc_score(all_labels, all_probs),
        "accuracy": accuracy_score(all_labels, preds),
        "f1": f1_score(all_labels, preds, average="macro"),
    }
    return metrics, all_probs, all_labels


# ============================================================
# 主函数
# ============================================================
def main():
    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    os.makedirs(CONFIG["result_dir"], exist_ok=True)

    # ------ 加载数据 ------
    print("Loading data...")
    train_df = pd.read_parquet(CONFIG["train_data_path"])
    # 合并 validation set 到训练集
    if CONFIG.get("val_data_path") and os.path.exists(CONFIG["val_data_path"]):
        val_extra = pd.read_parquet(CONFIG["val_data_path"])
        train_df = pd.concat([train_df, val_extra], ignore_index=True)
        print(f"  Merged validation set: +{len(val_extra)} → total {len(train_df)}")
    if CONFIG["num_samples"] is not None:
        train_df = train_df.head(CONFIG["num_samples"])
    train_df = train_df.reset_index(drop=True)

    # 语言下采样，平衡语言分布
    if "language" in train_df.columns:
        downsample_cfg = {
            "Python": CONFIG.get("python_max_samples"),
            "C++": CONFIG.get("cpp_max_samples"),
        }
        for lang, max_n in downsample_cfg.items():
            if max_n is None:
                continue
            lang_mask = train_df["language"] == lang
            lang_count = lang_mask.sum()
            if lang_count > max_n:
                drop_idx = train_df[lang_mask].sample(
                    n=lang_count - max_n, random_state=CONFIG["seed"]
                ).index
                train_df = train_df.drop(drop_idx)
                print(f"  {lang} downsampled: {lang_count} → {max_n}")
        train_df = train_df.sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
        print(f"  Language distribution after downsampling:")
        print(f"    {train_df['language'].value_counts().to_dict()}")

    # 加载转译增强数据（如果存在）
    transpiled_path = CONFIG.get("transpiled_data_path")
    if transpiled_path and os.path.exists(transpiled_path):
        transpiled_df = pd.read_parquet(transpiled_path)
        print(f"  Loading transpiled data: {len(transpiled_df)} samples")
        if "language" in transpiled_df.columns:
            print(f"    Languages: {transpiled_df['language'].value_counts().to_dict()}")
        # 只保留 code 和 label 列（与训练集对齐）
        common_cols = [c for c in ["code", "label", "language"] if c in transpiled_df.columns]
        transpiled_df = transpiled_df[common_cols]
        train_cols = [c for c in common_cols if c in train_df.columns]
        train_df = pd.concat([train_df[train_cols], transpiled_df[train_cols]], ignore_index=True)
        train_df = train_df.sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
        print(f"  Total after augmentation: {len(train_df)}")
    else:
        if transpiled_path:
            print(f"  [WARN] Transpiled data not found: {transpiled_path}")

    codes = train_df["code"].tolist()
    labels = train_df["label"].values

    print(f"  Samples: {len(codes)}")
    print(f"  AI={labels.sum()}, Human={len(labels) - labels.sum()}")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])

    # ------ 5 折交叉验证 ------
    skf = StratifiedKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_metrics = []
    oof_probs = np.zeros(len(labels))

    for fold, (train_idx, val_idx) in enumerate(skf.split(codes, labels)):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'=' * 60}")
        print(f"[{ts}] Fold {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'=' * 60}")

        train_codes = [codes[i] for i in train_idx]
        val_codes = [codes[i] for i in val_idx]
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]

        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")

        # 加权损失 + 标签平滑
        class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
        weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=CONFIG.get("label_smoothing", 0.0),
        )

        # Dataset & DataLoader
        train_dataset = CodeDataset(
            train_codes, train_labels, tokenizer, CONFIG["max_length"],
            training=True, augment_prob=CONFIG["augment_prob"],
        )
        val_dataset = CodeDataset(
            val_codes, val_labels, tokenizer, CONFIG["max_length"],
            training=False,
        )
        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"] * 2, shuffle=False, num_workers=0)

        # 模型
        model = prepare_model(CONFIG["model_name"], CONFIG["freeze_layers"], device)

        # 优化器 + 学习率调度（Warmup + Cosine Annealing）
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=CONFIG["learning_rate"],
            weight_decay=CONFIG["weight_decay"],
        )
        total_steps = len(train_loader) * CONFIG["num_epochs"]
        warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup_steps, eta_min=1e-7
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        # FP16
        amp_scaler = torch.cuda.amp.GradScaler() if CONFIG["fp16"] and device.type == "cuda" else None

        best_val_f1 = 0.0
        best_model_path = os.path.join(CONFIG["output_dir"], f"fold_{fold}_best.pt")

        for epoch in range(CONFIG["num_epochs"]):
            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, amp_scaler)
            val_metrics, val_probs, _ = evaluate_model(model, val_loader, criterion, device)

            ts = datetime.now().strftime("%H:%M:%S")
            print(
                f"  [{ts}] Epoch {epoch + 1}/{CONFIG['num_epochs']} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_auc={val_metrics['auc']:.4f} | "
                f"val_f1={val_metrics['f1']:.4f}"
            )

            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                torch.save(model.state_dict(), best_model_path)

        # 最终评估
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        final_metrics, final_probs, final_labels = evaluate_model(model, val_loader, criterion, device)

        cm = confusion_matrix(final_labels.astype(int), (final_probs >= 0.5).astype(int))
        print(f"\n  Fold {fold + 1} Best:")
        print(f"    AUC={final_metrics['auc']:.4f}  F1={final_metrics['f1']:.4f}  Acc={final_metrics['accuracy']:.4f}")
        print(f"    CM:\n{cm}")

        fold_metrics.append(final_metrics)
        oof_probs[val_idx] = final_probs

    # ------ 汇总 ------
    print(f"\n{'=' * 60}")
    print("5-Fold CV Summary (UnixCoder Fine-tuned v3)")
    print(f"{'=' * 60}")
    for key in ["auc", "f1", "accuracy"]:
        vals = [m[key] for m in fold_metrics]
        print(f"  {key:>10s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # ------ 用 OOF 预测做 temperature scaling ------
    # 学一个温度参数来校准概率，缓解过度自信
    temperature = nn.Parameter(torch.ones(1) * 1.5)
    temp_optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    oof_labels_tensor = torch.tensor(labels, dtype=torch.long)
    oof_logits_tensor = torch.log(torch.tensor(
        np.column_stack([1 - oof_probs, oof_probs]).clip(1e-7, 1 - 1e-7),
        dtype=torch.float32
    ))

    def _temp_eval():
        temp_optimizer.zero_grad()
        scaled = oof_logits_tensor / temperature
        loss = nn.CrossEntropyLoss()(scaled, oof_labels_tensor)
        loss.backward()
        return loss

    temp_optimizer.step(_temp_eval)
    learned_temp = temperature.item()
    print(f"\n  Learned temperature: {learned_temp:.4f}")

    # 用 OOF 搜索最佳阈值（而非在测试集上搜索）
    calibrated_oof = torch.softmax(
        oof_logits_tensor / learned_temp, dim=-1
    )[:, 1].numpy()
    best_oof_thr, best_oof_f1 = 0.5, 0.0
    for thr in np.arange(0.15, 0.85, 0.01):
        preds_t = (calibrated_oof >= thr).astype(int)
        f1_t = f1_score(labels, preds_t, average="macro")
        if f1_t > best_oof_f1:
            best_oof_f1 = f1_t
            best_oof_thr = thr
    print(f"  OOF best threshold: {best_oof_thr:.2f} (F1={best_oof_f1:.4f})")

    # ------ 测试集推理 ------
    print(f"\n{'=' * 60}")
    print("Test set inference (ensemble of 5 folds)")
    print(f"{'=' * 60}")

    test_df = pd.read_parquet(CONFIG["test_data_path"])
    test_codes = test_df["code"].tolist()
    test_labels_available = "label" in test_df.columns
    test_labels_arr = test_df["label"].values if test_labels_available else None

    test_dataset = CodeDataset(
        test_codes,
        test_labels_arr if test_labels_available else np.zeros(len(test_codes), dtype=int),
        tokenizer, CONFIG["max_length"], training=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"] * 2, shuffle=False, num_workers=0)

    all_test_probs = np.zeros((CONFIG["n_folds"], len(test_codes)))
    for fold in range(CONFIG["n_folds"]):
        model = prepare_model(CONFIG["model_name"], CONFIG["freeze_layers"], device)
        model_path = os.path.join(CONFIG["output_dir"], f"fold_{fold}_best.pt")
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        criterion_dummy = nn.CrossEntropyLoss()
        _, test_probs, _ = evaluate_model(model, test_loader, criterion_dummy, device)
        all_test_probs[fold] = test_probs
        print(f"  Fold {fold + 1}: mean_prob={test_probs.mean():.4f}")

    ensemble_probs_raw = all_test_probs.mean(axis=0)

    # 用 temperature scaling 校准测试集概率
    test_logits = np.log(np.column_stack(
        [1 - ensemble_probs_raw, ensemble_probs_raw]
    ).clip(1e-7, 1 - 1e-7))
    calibrated_test = torch.softmax(
        torch.tensor(test_logits, dtype=torch.float32) / learned_temp, dim=-1
    )[:, 1].numpy()

    # 使用 OOF 选出的阈值（不在测试集上搜索阈值，避免 data leakage）
    ensemble_preds = (calibrated_test >= best_oof_thr).astype(int)

    if test_labels_available:
        auc = roc_auc_score(test_labels_arr, calibrated_test)
        acc = accuracy_score(test_labels_arr, ensemble_preds)
        f1 = f1_score(test_labels_arr, ensemble_preds, average="macro")
        cm = confusion_matrix(test_labels_arr, ensemble_preds)

        print(f"\n  Threshold (from OOF): {best_oof_thr:.2f}")
        print(f"  Temperature: {learned_temp:.4f}")
        print(f"  AUC:      {auc:.4f}")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1:       {f1:.4f}")
        print(f"  Confusion Matrix:\n{cm}")

    # 保存
    result_df = pd.DataFrame({
        "index": np.arange(len(test_codes)),
        "prob_raw": ensemble_probs_raw,
        "prob_calibrated": calibrated_test,
        "pred": ensemble_preds,
    })
    out_path = os.path.join(CONFIG["result_dir"], "codebert_test_predictions.csv")
    result_df.to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Saved: {out_path}")


if __name__ == "__main__":
    main()
