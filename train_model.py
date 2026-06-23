"""
train_model.py
==============
Reproduces the Cab-Cancellation modelling pipeline and saves everything
the Streamlit app needs to serve live predictions.

Run:  python train_model.py

Outputs (into ./models):
    artifacts.pkl     imputation medians, zone risk map, zone centroids,
                      and the exact trained feature-column order
    best_model.pkl    the winning fitted classifier
    metrics.json      per-model scores, confusion matrices, feature
                      importances  (powers the dashboards in app.py)
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from imblearn.over_sampling import SMOTE

import preprocessing as pp

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "YourCabs.csv"
MODELS = HERE / "models"
MODELS.mkdir(exist_ok=True)

TARGET = "Car_Cancellation"
RANDOM_STATE = 42


def main() -> None:
    print("Loading data ...")
    df = pd.read_csv(DATA)
    y = df[TARGET].astype(int)
    print(f"  rows={len(df):,}  cancellation_rate={y.mean()*100:.2f}%")

    # --- honest split BEFORE any fitting (no leakage) -------------------
    raw_train, raw_test, y_train, y_test = train_test_split(
        df, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # --- learn statistics on training rows only ------------------------
    print("Fitting preprocessing artifacts on training split ...")
    art = pp.fit_artifacts(raw_train, target_col=TARGET)

    X_train = pp.transform(raw_train, art)
    art["feature_columns"] = list(X_train.columns)          # freeze column order
    X_train = X_train.reindex(columns=art["feature_columns"], fill_value=0)
    X_test = pp.transform(raw_test, art)
    print(f"  feature matrix: {X_train.shape[1]} columns")

    # --- balance the training data with SMOTE --------------------------
    print("Balancing training data with SMOTE ...")
    Xb, yb = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    print(f"  before: {np.bincount(y_train)}   after: {np.bincount(yb)}")

    # --- candidate models ----------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=None),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=18, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=200, random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(Xb, yb)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else pred
        cm = confusion_matrix(y_test, pred)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "confusion_matrix": cm.tolist(),
            "train_seconds": round(time.time() - t0, 1),
        }
        fitted[name] = model
        print(f"  {name:<20} acc={results[name]['accuracy']:.3f} "
              f"f1={results[name]['f1']:.3f} auc={results[name]['roc_auc']:.3f} "
              f"({results[name]['train_seconds']}s)")

    # --- pick the winner: F1 on the cancelled class, tie-break ROC-AUC --
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["roc_auc"]))
    best_model = fitted[best_name]
    print(f"\nBest model -> {best_name} "
          f"(F1={results[best_name]['f1']}, ROC-AUC={results[best_name]['roc_auc']})")

    # --- feature importances / coefficients for the best model ----------
    cols = art["feature_columns"]
    if hasattr(best_model, "feature_importances_"):
        imp = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        imp = np.abs(best_model.coef_).ravel()
    else:
        imp = np.zeros(len(cols))
    top = sorted(zip(cols, imp.tolist()), key=lambda x: x[1], reverse=True)[:15]

    # --- dataset snapshot for the dashboards ---------------------------
    fd = pd.to_datetime(df["from_date"], errors="coerce", dayfirst=True)
    snapshot = {
        "n_rows": int(len(df)),
        "n_cancelled": int(y.sum()),
        "cancellation_rate": round(float(y.mean()), 4),
        "date_min": str(fd.min().date()),
        "date_max": str(fd.max().date()),
        "n_pickup_zones": int(df["from_area_id"].nunique()),
        "rate_by_channel": {
            "Desktop / Other": round(float(df.loc[(df.online_booking == 0) & (df.mobile_site_booking == 0), TARGET].mean()), 4),
            "Online (website)": round(float(df.loc[df.online_booking == 1, TARGET].mean()), 4),
            "Mobile site": round(float(df.loc[df.mobile_site_booking == 1, TARGET].mean()), 4),
        },
        "rate_by_travel_type": {
            "Long distance": round(float(df.loc[df.travel_type_id == 1, TARGET].mean()), 4),
            "Point-to-point": round(float(df.loc[df.travel_type_id == 2, TARGET].mean()), 4),
            "Hourly rental": round(float(df.loc[df.travel_type_id == 3, TARGET].mean()), 4),
        },
    }

    metrics = {
        "best_model": best_name,
        "models": results,
        "feature_importance": [{"feature": f, "importance": round(v, 5)} for f, v in top],
        "snapshot": snapshot,
        "n_features": len(cols),
    }

    # --- persist everything --------------------------------------------
    joblib.dump(best_model, MODELS / "best_model.pkl")
    joblib.dump(art, MODELS / "artifacts.pkl")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\nSaved -> models/best_model.pkl, models/artifacts.pkl, models/metrics.json")
    for p in ["best_model.pkl", "artifacts.pkl", "metrics.json"]:
        size = (MODELS / p).stat().st_size / 1024
        print(f"   {p:<18} {size:8.1f} KB")


if __name__ == "__main__":
    main()
