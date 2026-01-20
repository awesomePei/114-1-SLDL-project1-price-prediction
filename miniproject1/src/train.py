import pandas as pd
import numpy as np
import joblib
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVR
from sklearn.linear_model import SGDRegressor
from sklearn.feature_extraction.text import HashingVectorizer
import jieba
import time
from utils import smape

best_model_overall = None
best_model_name = None
best_model_smape = float("inf")

# ===== 1. Text Cleaning & Tokenization Helpers =====
def jieba_tokenizer(text):
    return jieba.lcut(text)

def clean_name(name):
    """Clean product name: keep only Chinese, English, and numbers."""
    name = str(name).lower()
    name = re.sub(r"[^0-9\u4e00-\u9fffA-Za-z]+", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


# ===== 2. Load & Prepare Training Data =====
df = pd.read_csv("train.csv")
df["name"] = df["name"].astype(str).apply(clean_name)
df["log_price"] = np.log1p(df["price"].astype(float))

X = df["name"]
y = df["log_price"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# ===== 3. Vectorizers (Character, Word, Subword) =====
char_vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(2, 4),
    min_df=5,
    max_features=100000,
    sublinear_tf=True,
    smooth_idf=True
)

word_vectorizer = TfidfVectorizer(
    tokenizer=jieba_tokenizer,
    ngram_range=(1, 2),
    min_df=3,
    max_features=100000,
    sublinear_tf=True,
    smooth_idf=True
)

subword_vectorizer = HashingVectorizer(
    analyzer='char',
    ngram_range=(3, 6),  # subword-like
    n_features=2**20,
    alternate_sign=False
)

vectorizer = FeatureUnion([
    ("char", char_vectorizer),
    ("word", word_vectorizer),
    ("subword", subword_vectorizer),
])

print("--- Starting Vectorizer fit_transform ---")
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)
print("--- Vectorizer Finished ---")

# ===== 4. Tune Ridge Alpha =====
alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
best_alpha = None
best_smape = float("inf")
best_model = None

print("\n--- Searching Best Alpha for Ridge ---")
for a in alphas:
    model = Ridge(alpha=a)
    model.fit(X_train_vec, y_train)

    # Validation
    y_val_pred_log = model.predict(X_val_vec)
    y_val_pred = np.expm1(y_val_pred_log)
    y_val_true = np.expm1(y_val)

    val_score = smape(y_val_true, y_val_pred)
    print(f"alpha={a} → SMAPE={val_score:.4f}")

    if val_score < best_smape:
        best_smape = val_score
        best_alpha = a
        best_model = model

print(f"\n✅ Best alpha: {best_alpha} (SMAPE={best_smape:.4f})")


# ===== # 5. Compare Multiple Models =====
candidates = {}

def evaluate_model(name, model):
    global best_model_overall, best_model_name, best_model_smape

    start = time.time()
    model.fit(X_train_vec, y_train)
    train_time = time.time() - start

    y_pred_log = model.predict(X_val_vec)
    y_pred = np.expm1(y_pred_log)
    y_true = np.expm1(y_val)
    score = smape(y_true, y_pred)

    candidates[name] = (score, train_time)
    print(f"{name:<30} SMAPE={score:.4f} | Train Time={train_time:.2f}s")

    if score < best_model_smape:
        best_model_smape = score
        best_model_name = name
        best_model_overall = model

print("\n--- Model Comparison ---")

# Baseline: Best Ridge
evaluate_model(f"Ridge (alpha={best_alpha})", best_model)

# Linear SVR variants
for eps in [0.0, 0.1, 0.2]:
    model = LinearSVR(C=1.0, epsilon=eps, loss="epsilon_insensitive", random_state=42)
    evaluate_model(f"LinearSVR(C=1.0, eps={eps})", model)

# SGD: fast SVR-like
model_sgd_svr = SGDRegressor(
    loss='epsilon_insensitive', 
    epsilon=0.1, 
    penalty='l2',
    alpha=0.0001, # Regularization strength
    random_state=42, 
    max_iter=1000
)
evaluate_model("SGDRegressor (SVR-like)", model_sgd_svr)

# SGD: fast Ridge-like
model_sgd_ridge = SGDRegressor(
    loss='squared_error', # Ridge's loss
    penalty='l2',
    alpha=0.1, # Corresponds to Ridge's alpha
    random_state=42, 
    max_iter=1000
)
evaluate_model("SGDRegressor (Ridge-like)", model_sgd_ridge)


print("\n=== Summary ===")
for k, (score, t) in candidates.items():
    print(f"{k:<35} SMAPE={score:.4f} | Train Time={t:.2f}s")

print(f"\n🏆 Best Overall Model: {best_model_name} (SMAPE={best_model_smape:.4f})")

# ===== # 6. Save Vectorizer & Best Model =====
# Save to the project-level `models` directory (one level up from `src`)
project_root = os.path.dirname(os.path.dirname(__file__))
models_dir = os.path.join(project_root, "models")
os.makedirs(models_dir, exist_ok=True)
joblib.dump(vectorizer, os.path.join(models_dir, "vectorizer.pkl"))
joblib.dump(best_model_overall, os.path.join(models_dir, "model.pkl")) 
print(f"✅ Saved vectorizer and best model: {best_model_name}")
