"""分析训练集和测试集的特征分布差异"""

import pickle
import numpy as np
import pandas as pd
from scipy import stats

# ── 训练集特征 ──
train_ent_df = pd.read_parquet("data/starcoder/entropy_features_group_1.parquet")
train_ent_df = train_ent_df.sort_values("index").reset_index(drop=True)
ent_cols = [c for c in train_ent_df.columns if c != "index"]
train_entropy = train_ent_df[ent_cols].values.astype(np.float32)
np.nan_to_num(train_entropy, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

train_embed = np.load("data/codebert/codebert_embeddings.npy").astype(np.float32)

# ── 测试集特征 ──
test_ent_df = pd.read_parquet("data/starcoder/entropy_features_test.parquet")
test_ent_df = test_ent_df.sort_values("index").reset_index(drop=True)
test_entropy = test_ent_df[ent_cols].values.astype(np.float32)
np.nan_to_num(test_entropy, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

test_embed = np.load("data/codebert/test_set_codebert_embeddings.npy").astype(np.float32)

# ── 训练集标签 ──
train_labels = pd.read_parquet(
    "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet"
).head(20000)["label"].values

# ── 测试集标签 ──
test_labels = pd.read_parquet(
    "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet"
)["label"].values

print("=" * 70)
print("标签分布")
print("=" * 70)
print(f"训练集: total={len(train_labels)}, AI={train_labels.sum()}, "
      f"Human={len(train_labels)-train_labels.sum()}, "
      f"AI比例={train_labels.mean():.3f}")
print(f"测试集: total={len(test_labels)}, AI={test_labels.sum()}, "
      f"Human={len(test_labels)-test_labels.sum()}, "
      f"AI比例={test_labels.mean():.3f}")

print("\n" + "=" * 70)
print("熵特征统计对比 (10个特征)")
print("=" * 70)
print(f"{'Feature':<20} {'Train Mean':>10} {'Test Mean':>10} {'Train Std':>10} {'Test Std':>10} {'KS stat':>8} {'p-value':>10}")
print("-" * 78)
for i, col in enumerate(ent_cols):
    tr = train_entropy[:, i]
    te = test_entropy[:, i]
    ks_stat, ks_p = stats.ks_2samp(tr, te)
    print(f"{col:<20} {tr.mean():>10.4f} {te.mean():>10.4f} {tr.std():>10.4f} {te.std():>10.4f} {ks_stat:>8.4f} {ks_p:>10.2e}")

print("\n" + "=" * 70)
print("按标签分组的熵特征 (entropy_mean)")
print("=" * 70)
# 训练集
tr_ai = train_entropy[train_labels == 1]
tr_hu = train_entropy[train_labels == 0]
te_ai = test_entropy[test_labels == 1]
te_hu = test_entropy[test_labels == 0]

# entropy_mean 是第一个特征
print(f"{'Group':<25} {'Mean':>10} {'Std':>10} {'Median':>10}")
print("-" * 55)
print(f"{'Train AI (label=1)':<25} {tr_ai[:,0].mean():>10.4f} {tr_ai[:,0].std():>10.4f} {np.median(tr_ai[:,0]):>10.4f}")
print(f"{'Train Human (label=0)':<25} {tr_hu[:,0].mean():>10.4f} {tr_hu[:,0].std():>10.4f} {np.median(tr_hu[:,0]):>10.4f}")
print(f"{'Test AI (label=1)':<25} {te_ai[:,0].mean():>10.4f} {te_ai[:,0].std():>10.4f} {np.median(te_ai[:,0]):>10.4f}")
print(f"{'Test Human (label=0)':<25} {te_hu[:,0].mean():>10.4f} {te_hu[:,0].std():>10.4f} {np.median(te_hu[:,0]):>10.4f}")

print("\n" + "=" * 70)
print("CodeBERT Embedding 统计对比")
print("=" * 70)
# 整体统计
tr_emb_mean = train_embed.mean(axis=1)
te_emb_mean = test_embed.mean(axis=1)
tr_emb_norm = np.linalg.norm(train_embed, axis=1)
te_emb_norm = np.linalg.norm(test_embed, axis=1)

print(f"{'Metric':<30} {'Train':>12} {'Test':>12}")
print("-" * 54)
print(f"{'Embed mean (per-sample avg)':<30} {tr_emb_mean.mean():>12.6f} {te_emb_mean.mean():>12.6f}")
print(f"{'Embed mean std':<30} {tr_emb_mean.std():>12.6f} {te_emb_mean.std():>12.6f}")
print(f"{'Embed L2 norm mean':<30} {tr_emb_norm.mean():>12.4f} {te_emb_norm.mean():>12.4f}")
print(f"{'Embed L2 norm std':<30} {tr_emb_norm.std():>12.4f} {te_emb_norm.std():>12.4f}")

ks_stat_emb, ks_p_emb = stats.ks_2samp(tr_emb_norm, te_emb_norm)
print(f"{'Embed norm KS test':<30} stat={ks_stat_emb:.4f}, p={ks_p_emb:.2e}")

# 按标签
tr_emb_norm_ai = np.linalg.norm(train_embed[train_labels == 1], axis=1)
tr_emb_norm_hu = np.linalg.norm(train_embed[train_labels == 0], axis=1)
te_emb_norm_ai = np.linalg.norm(test_embed[test_labels == 1], axis=1)
te_emb_norm_hu = np.linalg.norm(test_embed[test_labels == 0], axis=1)

print(f"\n{'Group':<25} {'Norm Mean':>12} {'Norm Std':>12}")
print("-" * 49)
print(f"{'Train AI':<25} {tr_emb_norm_ai.mean():>12.4f} {tr_emb_norm_ai.std():>12.4f}")
print(f"{'Train Human':<25} {tr_emb_norm_hu.mean():>12.4f} {tr_emb_norm_hu.std():>12.4f}")
print(f"{'Test AI':<25} {te_emb_norm_ai.mean():>12.4f} {te_emb_norm_ai.std():>12.4f}")
print(f"{'Test Human':<25} {te_emb_norm_hu.mean():>12.4f} {te_emb_norm_hu.std():>12.4f}")

# ── Scaler 分析: 用 fold 0 的 scaler 看 transform 后分布 ──
print("\n" + "=" * 70)
print("Scaler Transform 后的分布 (Fold 0)")
print("=" * 70)
with open("scalers/entropy_scaler_fold_0.pkl", "rb") as f:
    ent_scaler = pickle.load(f)
with open("scalers/embed_scaler_fold_0.pkl", "rb") as f:
    emb_scaler = pickle.load(f)

tr_ent_scaled = ent_scaler.transform(train_entropy)
te_ent_scaled = ent_scaler.transform(test_entropy)
tr_emb_scaled = emb_scaler.transform(train_embed)
te_emb_scaled = emb_scaler.transform(test_embed)

print(f"{'Metric':<35} {'Train':>12} {'Test':>12}")
print("-" * 59)
print(f"{'Scaled entropy mean(all feats)':<35} {tr_ent_scaled.mean():>12.4f} {te_ent_scaled.mean():>12.4f}")
print(f"{'Scaled entropy std(all feats)':<35} {tr_ent_scaled.std():>12.4f} {te_ent_scaled.std():>12.4f}")
print(f"{'Scaled embed mean(all feats)':<35} {tr_emb_scaled.mean():>12.4f} {te_emb_scaled.mean():>12.4f}")
print(f"{'Scaled embed std(all feats)':<35} {tr_emb_scaled.std():>12.4f} {te_emb_scaled.std():>12.4f}")

# ── 训练集 generator 分布 ──
print("\n" + "=" * 70)
print("Generator 分布")
print("=" * 70)
train_df = pd.read_parquet(
    "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_training_set_1.parquet"
).head(20000)
test_df = pd.read_parquet(
    "/home/sliufo/nlp/data/SemEval-2026-Task13/task_a/task_a_test_set_sample.parquet"
)

if "generator" in train_df.columns:
    print("\n训练集 generator:")
    print(train_df["generator"].value_counts().to_string())
if "generator" in test_df.columns:
    print("\n测试集 generator:")
    print(test_df["generator"].value_counts().to_string())

# 语言分布
if "language" in train_df.columns:
    print("\n训练集 language:")
    print(train_df["language"].value_counts().head(10).to_string())
if "language" in test_df.columns:
    print("\n测试集 language:")
    print(test_df["language"].value_counts().head(10).to_string())
