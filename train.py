"""
CustomerGuard - model training.

Run:  python train.py

What it does
  1. Loads the IBM Telco Customer Churn CSV (downloads it if missing).
  2. Cleans the data and builds a preprocessing + model pipeline.
  3. Compares Logistic Regression, Decision Tree and Random Forest using
     5-fold cross-validation on the TRAINING split only (model selection).
  4. Picks the best model by cross-validated ROC-AUC, then evaluates it ONCE
     on the untouched 20% test set.
  5. Saves the model and a metrics file used by the dashboard.
"""
import json
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = "data/Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
MODEL_PATH = "models/churn_model.pkl"
METRICS_PATH = "models/metrics.json"


def load_data() -> pd.DataFrame:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("Dataset not found locally - downloading...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges has blank strings for brand-new customers (tenure = 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"])
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])


def main() -> None:
    df = clean_data(load_data())
    print(f"Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines, cv_scores = {}, {}
    print("\nModel selection (5-fold CV ROC-AUC on training data)")
    for name, model in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = float(scores.mean())
        pipelines[name] = pipe
        print(f"  {name:<20} {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\nBest model by CV ROC-AUC: {best_name}")

    # Fit every model on the training split and report test metrics for comparison.
    results = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "cv_roc_auc": cv_scores[name],
        }
        print(f"\nMODEL: {name}")
        for k, v in results[name].items():
            print(f"  {k:<10} {v:.4f}")

    best = pipelines[best_name]
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 120)

    print("\nComputing feature importance (permutation, test set)...")
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False))

    metrics = {
        "best_model": best_name,
        "results": results,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
        "importance": importance.head(12).to_dict(orient="records"),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate": float(y.mean()),
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump({"pipeline": best, "model_name": best_name, "feature_columns": list(X.columns)}, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved   -> {MODEL_PATH}")
    print(f"Metrics saved -> {METRICS_PATH}")
    print("Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
