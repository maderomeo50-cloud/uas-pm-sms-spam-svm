import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

DATA_PATH = "data/uts_sms_spam_clean.csv"
TEXT_COL = "text"
TARGET_COL = "label_num"
TEST_SIZE = 0.20
RANDOM_STATE = 42

MODEL_UTAMA_NAMA = "LinearSVC"
MODEL_BANDING_NAMA = "Logistic Regression"

DIR_MODELS = "models"
DIR_OUTPUTS = "outputs"
os.makedirs(DIR_MODELS, exist_ok=True)
os.makedirs(DIR_OUTPUTS, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"File tidak ditemukan: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.dropna(subset=[TEXT_COL, TARGET_COL]).drop_duplicates(subset=[TEXT_COL, TARGET_COL]).copy()

X = df[TEXT_COL].astype(str)
y = df[TARGET_COL].astype(int).to_numpy()
class_names = ["ham", "spam"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

print(f"Total data bersih : {len(df)} baris")
print(f"Train / Test      : {len(X_train)} / {len(X_test)} baris")

pipe_utama = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
    ("model", LinearSVC(random_state=RANDOM_STATE)),
])

pipe_banding = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])

pipe_utama.fit(X_train, y_train)
pipe_banding.fit(X_train, y_train)

def evaluasi(pipe, X_eval, y_eval):
    pred = pipe.predict(X_eval)
    return {
        "y_pred": pred,
        "Accuracy": accuracy_score(y_eval, pred),
        "Precision": precision_score(y_eval, pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_eval, pred, pos_label=1, zero_division=0),
        "F1-Score": f1_score(y_eval, pred, pos_label=1, zero_division=0),
    }

res_utama = evaluasi(pipe_utama, X_test, y_test)
res_banding = evaluasi(pipe_banding, X_test, y_test)

ringkasan = pd.DataFrame([
    {
        "Model": nama,
        "Accuracy": f"{r['Accuracy']*100:.2f}%",
        "Precision": f"{r['Precision']*100:.2f}%",
        "Recall": f"{r['Recall']*100:.2f}%",
        "F1-Score (Spam)": f"{r['F1-Score']*100:.2f}%",
    }
    for nama, r in [(MODEL_UTAMA_NAMA, res_utama), (MODEL_BANDING_NAMA, res_banding)]
])
print("\n=== PERBANDINGAN MODEL (DATA UJI) ===")
print(ringkasan.to_string(index=False))
print("\n=== CLASSIFICATION REPORT: LinearSVC ===")
print(classification_report(y_test, res_utama["y_pred"], target_names=class_names, zero_division=0))

# Grafik 1: Perbandingan Metrik
metrik_keys = ["Accuracy", "Precision", "Recall", "F1-Score"]
x_pos = np.arange(len(metrik_keys))
w = 0.36
fig, ax = plt.subplots(figsize=(7.5, 4.6))
b1 = ax.bar(x_pos - w/2, [res_utama[k]*100 for k in metrik_keys], w, label=MODEL_UTAMA_NAMA)
b2 = ax.bar(x_pos + w/2, [res_banding[k]*100 for k in metrik_keys], w, label=MODEL_BANDING_NAMA)
ax.set_ylabel("Skor (%)")
ax.set_title("Perbandingan Performa LinearSVC vs Logistic Regression")
ax.set_xticks(x_pos)
ax.set_xticklabels(metrik_keys)
ax.set_ylim(0, 112)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
plt.savefig(os.path.join(DIR_OUTPUTS, "perbandingan_model.png"), dpi=300, bbox_inches="tight")
plt.close()

# Grafik 2: Confusion Matrix Model Utama
cm = confusion_matrix(y_test, res_utama["y_pred"])
fig, ax = plt.subplots(figsize=(6.0, 5.0))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred ham", "Pred spam"],
            yticklabels=["Aktual ham", "Aktual spam"], ax=ax)
ax.set_title("Confusion Matrix - LinearSVC")
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
plt.savefig(os.path.join(DIR_OUTPUTS, "confusion_matrix_utama.png"), dpi=300, bbox_inches="tight")
plt.close()

# Grafik 3: 10 Token/N-gram Paling Berpengaruh
vec = pipe_utama.named_steps["tfidf"]
clf = pipe_utama.named_steps["model"]
tokens = np.array(vec.get_feature_names_out())
weights = clf.coef_[0]
top_idx = np.argsort(np.abs(weights))[-10:]
top_idx = top_idx[np.argsort(weights[top_idx])]

fig, ax = plt.subplots(figsize=(8.0, 5.0))
colors = ["#2563EB" if v >= 0 else "#DC2626" for v in weights[top_idx]]
ax.barh(tokens[top_idx], weights[top_idx], color=colors)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel("Bobot LinearSVC (Biru: Spam | Merah: Ham)")
ax.set_title("10 Token Paling Berpengaruh - LinearSVC")
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.savefig(os.path.join(DIR_OUTPUTS, "fitur_utama.png"), dpi=300, bbox_inches="tight")
plt.close()

# 3 Contoh Prediksi Nyata (2 Benar, 1 Salah)
y_pred = res_utama["y_pred"]
idx_benar = np.where(y_pred == y_test)[0]
idx_salah = np.where(y_pred != y_test)[0]
sampel_pos = list(idx_benar[:2]) + list(idx_salah[:1])

print("\n=== 3 CONTOH PREDIKSI (DATA UJI) ===")
X_test_list = X_test.tolist()
for pos in sampel_pos:
    status = "BENAR" if y_pred[pos] == y_test[pos] else "SALAH"
    print(f"- [{status}] Aktual={class_names[y_test[pos]]} | Pred={class_names[y_pred[pos]]} | Teks={X_test_list[pos][:120]}")

artefak_path = os.path.join(DIR_MODELS, "pipeline_model_utama.joblib")
joblib.dump({
    "pipeline": pipe_utama,
    "model_name": MODEL_UTAMA_NAMA,
    "class_names": class_names,
    "random_state": RANDOM_STATE,
}, artefak_path)
print("\nArtefak tersimpan di:", artefak_path)