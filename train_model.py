"""Train and save an AI model to detect computer touching from DATA/*.xlsx.

Usage:
    python train_model.py
    python train_model.py --drift-safe
    python train_model.py --data-dir DATA --out models/touch_detector_model.joblib
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    print(
        f"Missing ML dependency: {exc}\n"
        "Please install required packages first:\n"
        "    pip install scikit-learn joblib",
        file=sys.stderr,
    )
    sys.exit(1)


METADATA_AND_LEAKAGE_COLS = {
    "sample_idx",
    "timestamp_iso",
    "elapsed_sec",
    "dt_sec",
    "phase",
    "trial_id",
    "tested_sensor",
    "touch_location",
    "touch_position",
    "touch_pos_x",
    "touch_pos_y",
    "touch_type",
    "touch_contact_level",
    "label_is_touching",
    "active_temp_sensors",
}

# Features immune to slow absolute temperature drift across a long session
DRIFT_SAFE_SUFFIXES = (
    "_diff_1",
    "_roll5_std",
    "_roll10_slope_c_min",
    "_lag5s_delta",
    "_lag15s_delta",
)


def load_excel_datasets(data_dir: str) -> pd.DataFrame:
    """Load and concatenate ML_Dataset sheets from all .xlsx files in data_dir."""
    pattern = os.path.join(data_dir, "*.xlsx")
    files = sorted(f for f in glob.glob(pattern) if not os.path.basename(f).startswith("~$"))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in '{data_dir}'.")

    frames: List[pd.DataFrame] = []
    for path in files:
        df = pd.read_excel(path, sheet_name="ML_Dataset")
        df["__source_file"] = os.path.basename(path)
        frames.append(df)
        print(f"Loaded {len(df):4d} rows from {path}")

    combined = pd.concat(frames, ignore_index=True)
    return combined


def select_features(df: pd.DataFrame, drift_safe: bool = False) -> Tuple[List[str], List[str]]:
    """Select clean numeric input features, dropping metadata and static columns."""
    candidate_cols = [
        c
        for c in df.columns
        if c not in METADATA_AND_LEAKAGE_COLS and c != "__source_file"
    ]

    kept: List[str] = []
    dropped_static: List[str] = []

    for col in candidate_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if df[col].nunique(dropna=True) <= 1 or float(df[col].std(ddof=0)) < 1e-9:
            dropped_static.append(col)
            continue

        if drift_safe:
            is_cpu = col.startswith("cpu_load_")
            is_delta_slope = col.endswith(DRIFT_SAFE_SUFFIXES)
            is_spread = col == "all_temps_spread_c"
            if not (is_cpu or is_delta_slope or is_spread):
                continue

        kept.append(col)

    return kept, dropped_static


def build_time_groups(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Create contiguous episode/time groups so adjacent rows never leak across CV folds."""
    # Group each session into ~n_splits*2 contiguous chunks aligned on non-touch boundaries
    groups = np.zeros(len(df), dtype=int)
    group_id = 0
    chunk_size = max(30, len(df) // (n_splits * 3))

    prev_file = None
    in_chunk = 0
    for i in range(len(df)):
        cur_file = df.loc[i, "__source_file"]
        cur_label = int(df.loc[i, "label_is_touching"])
        if prev_file is not None and cur_file != prev_file:
            group_id += 1
            in_chunk = 0
        elif in_chunk >= chunk_size and cur_label == 0:
            # Split only while not actively touching so whole trials stay together
            group_id += 1
            in_chunk = 0

        groups[i] = group_id
        prev_file = cur_file
        in_chunk += 1

    return groups


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Define candidate classifiers suited for tabular thermal time-series."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }


def evaluate_models_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Tuple[str, Any, Dict[str, Dict[str, float]], np.ndarray]:
    """Evaluate candidate models using GroupKFold and return the best one."""
    unique_groups = len(np.unique(groups))
    actual_splits = min(n_splits, unique_groups)
    if actual_splits < 2:
        raise ValueError("Need at least 2 time groups to run GroupKFold cross-validation.")

    gkf = GroupKFold(n_splits=actual_splits)
    models = get_candidate_models()
    results: Dict[str, Dict[str, float]] = {}
    oof_preds: Dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)
        valid_mask = np.zeros(len(y), dtype=bool)

        for train_idx, val_idx in gkf.split(X, y, groups):
            # Guard against degenerate single-class fold
            if len(np.unique(y[train_idx])) < 2:
                continue
            model = clone(estimator)
            model.fit(X.iloc[train_idx], y[train_idx])
            oof_pred[val_idx] = model.predict(X.iloc[val_idx])
            if hasattr(model, "predict_proba"):
                oof_prob[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
            else:
                oof_prob[val_idx] = oof_pred[val_idx]
            valid_mask[val_idx] = True

        acc = accuracy_score(y[valid_mask], oof_pred[valid_mask])
        f1 = f1_score(y[valid_mask], oof_pred[valid_mask], zero_division=0)
        try:
            auc = roc_auc_score(y[valid_mask], oof_prob[valid_mask])
        except ValueError:
            auc = float("nan")

        results[name] = {"accuracy": float(acc), "f1": float(f1), "roc_auc": float(auc)}
        oof_preds[name] = oof_pred

    best_name = max(results, key=lambda k: (results[k]["f1"], results[k]["accuracy"]))
    return best_name, models[best_name], results, oof_preds[best_name]


def predict_touch(model_path: str, sample_features: Dict[str, float]) -> Tuple[int, float]:
    """Helper to load saved model artifact and predict on a single feature dict."""
    artifact = joblib.load(model_path)
    feature_cols: List[str] = artifact["feature_columns"]
    model = artifact["model"]
    row = pd.DataFrame([{col: float(sample_features.get(col, 0.0)) for col in feature_cols}])
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0, 1]) if hasattr(model, "predict_proba") else float(pred)
    return pred, prob


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save touch-detection AI model from DATA/*.xlsx")
    parser.add_argument("--data-dir", default="DATA", help="Folder containing exported .xlsx files (default: DATA)")
    parser.add_argument(
        "--out",
        default=os.path.join("models", "touch_detector_model.joblib"),
        help="Output path for saved model bundle",
    )
    parser.add_argument(
        "--drift-safe",
        action="store_true",
        help="Use only short-term delta/slope/std/CPU features (ignores absolute temperature drift)",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of GroupKFold CV splits (default: 5)")
    args = parser.parse_args()

    df = load_excel_datasets(args.data_dir)
    if "label_is_touching" not in df.columns:
        raise ValueError("Missing 'label_is_touching' column in ML_Dataset.")

    feature_cols, dropped_static = select_features(df, drift_safe=args.drift_safe)
    if not feature_cols:
        raise ValueError("No valid non-static numeric features found.")

    X = df[feature_cols].fillna(0.0)
    y = df["label_is_touching"].astype(int).to_numpy()
    groups = build_time_groups(df, n_splits=args.splits)

    print(f"\nDataset: {len(df)} rows | Touching (1): {int(y.sum())} | Not Touching (0): {int((y == 0).sum())}")
    print(f"Dropped static columns ({len(dropped_static)}): {dropped_static}")
    print(f"Training features ({len(feature_cols)}), drift_safe={args.drift_safe}")

    best_name, best_estimator, cv_results, best_oof_pred = evaluate_models_cv(
        X, y, groups, n_splits=args.splits
    )

    print("\n--- GroupKFold Cross-Validation Results ---")
    for name, metrics in cv_results.items():
        print(
            f"{name:22s} | Accuracy: {metrics['accuracy']:.4f} "
            f"| F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    print(f"\nSelected best model: {best_name}")
    print("\nOut-of-fold Confusion Matrix (rows=true [0,1], cols=pred [0,1]):")
    print(confusion_matrix(y, best_oof_pred))
    print("\nClassification Report:")
    print(classification_report(y, best_oof_pred, target_names=["no_touch (0)", "touching (1)"], zero_division=0))

    # Fit final model on all available rows
    final_model = clone(best_estimator)
    final_model.fit(X, y)

    if hasattr(final_model, "feature_importances_"):
        importances = pd.Series(final_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        print("Top 12 Most Important Features:")
        for fname, imp in importances.head(12).items():
            print(f"  {fname:42s} {imp:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    artifact = {
        "model": final_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "dropped_static_columns": dropped_static,
        "drift_safe": args.drift_safe,
        "cv_metrics": cv_results[best_name],
        "n_rows": int(len(df)),
        "class_counts": {"no_touch": int((y == 0).sum()), "touching": int(y.sum())},
    }
    joblib.dump(artifact, args.out)

    meta_path = os.path.splitext(args.out)[0] + "_info.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in artifact.items() if k != "model"}, f, indent=2)

    print(f"\nSaved trained model to: {args.out}")
    print(f"Saved model metadata to: {meta_path}")


if __name__ == "__main__":
    main()
