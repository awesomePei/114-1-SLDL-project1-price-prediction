import argparse
import pandas as pd
import numpy as np
import joblib
import os
import re
import jieba

# ===== Same function as train.py =====
def clean_name(name):
    name = str(name).lower()
    name = re.sub(r"[^0-9\u4e00-\u9fffA-Za-z]+", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()

def jieba_tokenizer(text):
    return jieba.lcut(text)

def main(test_path, output_path):

    # ===== Load test data =====
    df_test_raw = pd.read_csv(test_path)  # keep raw names for output
    df_test = df_test_raw.copy()

    # Clean names for input to model
    df_test["name"] = df_test["name"].astype(str).apply(clean_name)
    X_test = df_test["name"]

    # ===== Load trained artifacts =====
    project_root = os.path.dirname(os.path.dirname(__file__))
    vectorizer = joblib.load(os.path.join(project_root, "models", "vectorizer.pkl"))
    model = joblib.load(os.path.join(project_root, "models", "model.pkl"))

    # ===== Vectorize and predict =====
    X_test_vec = vectorizer.transform(X_test)
    y_pred_log = model.predict(X_test_vec)
    y_pred = np.maximum(np.expm1(y_pred_log), 0)  # non-negative

    # ===== Save with both name & price =====
    df_out = pd.DataFrame({
        "name": df_test_raw["name"],  # original uncleaned name
        "price": y_pred
    })

    df_out.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()
    main(args.test_path, args.output_path)
