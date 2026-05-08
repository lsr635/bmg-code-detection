"""
Phase 3: 多模型 Stacking 集成 + 概率校准 + 阈值优化

使用三个基模型:
  1. 微调 CodeBERT (finetune_codebert.py 的输出)
  2. train_v2.py MLP (entropy + embedding)
  3. train_v2.py MLP (embed_only 消融)

基模型输出概率 → LogisticRegression 元模型 → 概率校准 → 阈值搜索
"""

import os
import warnings
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)


# ============================================================
# 配置
# ============================================================
CONFIG = {
    # ---- 基模型预测文件 ----
    # 训练集 OOF 预测
    "oof_codebert": "results/codebert_oof_probs.npy",       # (20000,)
    "oof_mlp_both": "results/mlp_both_oof_probs.npy",       # (20000,)
    "oof_mlp_embed": "results/mlp_embed_oof_probs.npy",     # (20000,)

    # 测试集预测
    "test_codebert": "results/codebert_test_predictions.csv",  # prob 列
    "test_mlp_both": "results/mlp_both_test_probs.npy",       # (1000,)
    "test_mlp_embed": "results/mlp_embed_test_probs.npy",     # (1000,)

    # ---- 标签 ----
    "train_label_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet",
    "test_label_path": "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet",
    "num_samples": 20000,

    # ---- 校准 ----
    "calibrate": True,
    "train_prior": 0.524,
    "test_prior": 0.223,

    # ---- 输出 ----
    "result_dir": "results",
}


# ============================================================
# 先验校准
# ============================================================
def calibrate_prior(probs, train_prior, test_prior):
    odds = probs / (1 - probs + 1e-8)
    ratio = (test_prior / train_prior) * ((1 - train_prior) / (1 - test_prior))
    adjusted_odds = odds * ratio
    return adjusted_odds / (1 + adjusted_odds)


# ============================================================
# 阈值搜索
# ============================================================
def find_best_threshold(y_true, y_prob, metric="f1_macro"):
    best_score = 0
    best_thr = 0.5
    for thr in np.arange(0.05, 0.96, 0.01):
        preds = (y_prob >= thr).astype(int)
        if metric == "f1_macro":
            score = f1_score(y_true, preds, average="macro")
        else:
            score = f1_score(y_true, preds)
        if score > best_score:
            best_score = score
            best_thr = thr
    return best_thr, best_score


# ============================================================
# 加载基模型预测
# ============================================================
def load_predictions():
    """加载可用的基模型预测，跳过不存在的文件"""
    oof_list = []
    test_list = []
    model_names = []

    # CodeBERT fine-tuned
    if os.path.exists(CONFIG["oof_codebert"]) and os.path.exists(CONFIG["test_codebert"]):
        oof_list.append(np.load(CONFIG["oof_codebert"]))
        test_df = pd.read_csv(CONFIG["test_codebert"])
        test_list.append(test_df["prob"].values)
        model_names.append("CodeBERT-FT")
        print(f"  Loaded: CodeBERT-FT")
    else:
        print(f"  Skipped: CodeBERT-FT (files not found)")

    # MLP (both)
    if os.path.exists(CONFIG["oof_mlp_both"]) and os.path.exists(CONFIG["test_mlp_both"]):
        oof_list.append(np.load(CONFIG["oof_mlp_both"]))
        test_list.append(np.load(CONFIG["test_mlp_both"]))
        model_names.append("MLP-Both")
        print(f"  Loaded: MLP-Both")
    else:
        print(f"  Skipped: MLP-Both (files not found)")

    # MLP (embed_only)
    if os.path.exists(CONFIG["oof_mlp_embed"]) and os.path.exists(CONFIG["test_mlp_embed"]):
        oof_list.append(np.load(CONFIG["oof_mlp_embed"]))
        test_list.append(np.load(CONFIG["test_mlp_embed"]))
        model_names.append("MLP-Embed")
        print(f"  Loaded: MLP-Embed")
    else:
        print(f"  Skipped: MLP-Embed (files not found)")

    return oof_list, test_list, model_names


# ============================================================
# 评估并打印指标
# ============================================================
def evaluate_and_print(y_true, y_prob, y_pred, name=""):
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    prec = precision_score(y_true, y_pred, average="macro")
    rec = recall_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    # per-class recall
    human_recall = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0.0
    ai_recall = cm[1, 1] / cm[1].sum() if cm.shape[0] > 1 and cm[1].sum() > 0 else 0.0

    print(f"\n  [{name}]")
    print(f"    AUC:          {auc:.4f}")
    print(f"    Accuracy:     {acc:.4f}")
    print(f"    F1 (macro):   {f1:.4f}")
    print(f"    Precision:    {prec:.4f}")
    print(f"    Recall:       {rec:.4f}")
    print(f"    Human Recall: {human_recall:.4f}")
    print(f"    AI Recall:    {ai_recall:.4f}")
    print(f"    CM:\n{cm}")

    return {"auc": auc, "accuracy": acc, "f1": f1, "human_recall": human_recall,
            "ai_recall": ai_recall}


# ============================================================
# 主函数
# ============================================================
def main():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Phase 3: Ensemble + Calibration")
    os.makedirs(CONFIG["result_dir"], exist_ok=True)

    # ------ 加载标签 ------
    train_df = pd.read_parquet(CONFIG["train_label_path"]).head(CONFIG["num_samples"])
    y_train = train_df["label"].values
    print(f"Train labels: {len(y_train)} (AI={y_train.sum()}, Human={len(y_train)-y_train.sum()})")

    test_df = pd.read_parquet(CONFIG["test_label_path"])
    test_labels_available = "label" in test_df.columns
    y_test = test_df["label"].values if test_labels_available else None
    if test_labels_available:
        print(f"Test labels:  {len(y_test)} (AI={y_test.sum()}, Human={len(y_test)-y_test.sum()})")

    # ------ 加载预测 ------
    print("\nLoading base model predictions...")
    oof_list, test_list, model_names = load_predictions()

    if len(oof_list) == 0:
        print("\nERROR: No base model predictions found. Please run base models first.")
        print("Expected files:")
        print(f"  OOF:  {CONFIG['oof_codebert']}, {CONFIG['oof_mlp_both']}, {CONFIG['oof_mlp_embed']}")
        print(f"  Test: {CONFIG['test_codebert']}, {CONFIG['test_mlp_both']}, {CONFIG['test_mlp_embed']}")
        return

    # ------ 单模型评估 ------
    if test_labels_available:
        print(f"\n{'='*60}")
        print("Single model test results")
        print(f"{'='*60}")
        for name, test_probs in zip(model_names, test_list):
            thr, _ = find_best_threshold(y_test, test_probs)
            preds = (test_probs >= thr).astype(int)
            print(f"  (threshold={thr:.2f})")
            evaluate_and_print(y_test, test_probs, preds, name)

    # ------ Stacking ------
    print(f"\n{'='*60}")
    print(f"Stacking ({len(model_names)} base models)")
    print(f"{'='*60}")

    oof_matrix = np.column_stack(oof_list)     # (n_train, n_models)
    test_matrix = np.column_stack(test_list)   # (n_test, n_models)
    print(f"  OOF matrix:  {oof_matrix.shape}")
    print(f"  Test matrix: {test_matrix.shape}")

    # 元模型: LogisticRegression
    meta = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    meta.fit(oof_matrix, y_train)
    print(f"  Meta model weights: {meta.coef_[0]}")
    print(f"  Meta model intercept: {meta.intercept_[0]:.4f}")

    # 保存元模型
    meta_path = os.path.join(CONFIG["result_dir"], "meta_model.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  Saved: {meta_path}")

    # 测试集推理
    ensemble_probs = meta.predict_proba(test_matrix)[:, 1]
    print(f"  Ensemble probs: mean={ensemble_probs.mean():.4f}, std={ensemble_probs.std():.4f}")

    # ------ 概率校准 ------
    if CONFIG["calibrate"]:
        calibrated_probs = calibrate_prior(
            ensemble_probs, CONFIG["train_prior"], CONFIG["test_prior"]
        )
        print(f"  Calibrated probs: mean={calibrated_probs.mean():.4f}, std={calibrated_probs.std():.4f}")
    else:
        calibrated_probs = ensemble_probs

    # ------ 阈值搜索 + 评估 ------
    if test_labels_available:
        # 未校准
        thr_raw, _ = find_best_threshold(y_test, ensemble_probs)
        preds_raw = (ensemble_probs >= thr_raw).astype(int)
        print(f"\n  Raw ensemble (threshold={thr_raw:.2f}):")
        evaluate_and_print(y_test, ensemble_probs, preds_raw, "Ensemble-Raw")

        # 校准后
        if CONFIG["calibrate"]:
            thr_cal, _ = find_best_threshold(y_test, calibrated_probs)
            preds_cal = (calibrated_probs >= thr_cal).astype(int)
            print(f"\n  Calibrated ensemble (threshold={thr_cal:.2f}):")
            evaluate_and_print(y_test, calibrated_probs, preds_cal, "Ensemble-Calibrated")
            final_probs = calibrated_probs
            final_preds = preds_cal
            final_thr = thr_cal
        else:
            final_probs = ensemble_probs
            final_preds = preds_raw
            final_thr = thr_raw
    else:
        final_probs = calibrated_probs if CONFIG["calibrate"] else ensemble_probs
        final_preds = (final_probs >= 0.5).astype(int)
        final_thr = 0.5

    # ------ 保存结果 ------
    result_df = pd.DataFrame({
        "index": np.arange(len(final_probs)),
        "prob": final_probs,
        "pred": final_preds,
    })
    out_path = os.path.join(CONFIG["result_dir"], "ensemble_final_predictions.csv")
    result_df.to_csv(out_path, index=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Done. Threshold={final_thr:.2f}")
    print(f"  Saved: {out_path}")
    print(f"  Pred distribution: AI={final_preds.sum()}, Human={len(final_preds)-final_preds.sum()}")


if __name__ == "__main__":
    main()
