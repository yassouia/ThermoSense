"""Train and save a calibrated classification model (non-RandomForest) to models/.

Compares HistGradientBoosting, GradientBoosting, Calibrated SVC (RBF),
MLP Neural Net, LogisticRegression, and a Soft Voting Ensemble using
episode-grouped GroupKFold cross-validation, then tunes the decision
threshold and saves the best model to models/touch_detector_model.joblib.

Usage:
    python train_classifier.py
    python train_classifier.py --relative-only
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
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        VotingClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC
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


def load_excel_datasets(data_dir: str) -> pd.DataFrame:
    """Load ML_Dataset sheets from all .xlsx files in data_dir."""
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

    return pd.concat(frames, ignore_index=True)


def select_features(df: pd.DataFrame, relative_only: bool = False) -> Tuple[List[str], List[str]]:
    """Select numeric features, dropping leakage/metadata and static columns."""
    candidate_cols = [
        c for c in df.columns if c not in METADATA_AND_LEAKAGE_COLS and c != "__source_file"
    ]
    kept: List[str] = []
    dropped_static: List[str] = []

    for col in candidate_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if df[col].nunique(dropna=True) <= 1 or float(df[col].std(ddof=0)) < 1e-9:
            dropped_static.append(col)
            continue
        if relative_only and col.endswith(("_c", "_ema", "_roll5_mean")) and col != "all_temps_spread_c":
            continue
        kept.append(col)

    return kept, dropped_static


def build_time_groups(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Split each file into contiguous episodes at non-touching boundaries."""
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
            group_id += 1
            in_chunk = 0
        groups[i] = group_id
        prev_file = cur_file
        in_chunk += 1

    return groups


def build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Create non-RandomForest classification models + ensemble."""
    hgb = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.04,
        max_depth=4,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=random_state,
    )
    gb = GradientBoostingClassifier(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.8,
        min_samples_leaf=15,
        random_state=random_state,
    )
    svc = Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=1.5, gamma="scale", random_state=random_state),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )
    mlp = Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=1.0,
                    max_iter=600,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )
    et = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        random_state=random_state,
        n_jobs=-1,
    )
    logreg = Pipeline(
        [
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=random_state)),
        ]
    )
    ensemble = VotingClassifier(
        estimators=[("hgb", hgb), ("gb", gb), ("svc", svc)],
        voting="soft",
        weights=[2, 2, 1],
    )
    return {
        "HistGradientBoosting": hgb,
        "GradientBoosting": gb,
        "CalibratedSVC_RBF": svc,
        "MLP_NeuralNet": mlp,
        "ExtraTrees": et,
        "LogisticRegression": logreg,
        "SoftVotingEnsemble": ensemble,
    }


def tune_decision_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Find probability threshold maximizing balanced accuracy + F1."""
    best_thresh = 0.50
    best_score = -1.0
    for t in np.linspace(0.35, 0.70, 36):
        preds = (probs >= t).astype(int)
        bacc = balanced_accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds, zero_division=0)
        score = 0.5 * bacc + 0.5 * f1
        if score > best_score:
            best_score = score
            best_thresh = float(round(t, 3))
    return best_thresh, best_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a better classification model (HistGB / Ensemble / SVC)")
    parser.add_argument("--data-dir", default="DATA", help="Folder with exported .xlsx files (default: DATA)")
    parser.add_argument(
        "--out",
        default=os.path.join("models", "touch_detector_model.joblib"),
        help="Output model path (default: models/touch_detector_model.joblib)",
    )
    parser.add_argument(
        "--relative-only",
        action="store_true",
        help="Exclude raw absolute temperature columns (*_c, *_ema, *_roll5_mean) to prevent session drift overfitting",
    )
    parser.add_argument("--splits", type=int, default=5, help="GroupKFold splits (default: 5)")
    args = parser.parse_args()

    df = load_excel_datasets(args.data_dir)
    if "label_is_touching" not in df.columns:
        raise ValueError("Missing 'label_is_touching' column in ML_Dataset.")

    feature_cols, dropped_static = select_features(df, relative_only=args.relative_only)
    if not feature_cols:
        raise ValueError("No valid numeric features found.")

    X = df[feature_cols].fillna(0.0)
    y = df["label_is_touching"].astype(int).to_numpy()
    groups = build_time_groups(df, n_splits=args.splits)
    actual_splits = min(args.splits, len(np.unique(groups)))
    if actual_splits < 2:
        raise ValueError("Need at least 2 time groups for GroupKFold cross-validation.")

    gkf = GroupKFold(n_splits=actual_splits)
    candidates = build_candidate_models()

    print(f"\nDataset: {len(df)} rows | Touching (1): {int(y.sum())} | Not Touching (0): {int((y == 0).sum())}")
    print(f"Dropped static cols ({len(dropped_static)}): {dropped_static}")
    print(f"Using {len(feature_cols)} features (relative_only={args.relative_only})")

    results: Dict[str, Dict[str, float]] = {}
    oof_probs_map: Dict[str, np.ndarray] = {}

    print("\n--- GroupKFold Cross-Validation ---")
    for name, est in candidates.items():
        oof_prob = np.zeros(len(y), dtype=float)
        valid_mask = np.zeros(len(y), dtype=bool)
        for tr_idx, va_idx in gkf.split(X, y, groups):
            if len(np.unique(y[tr_idx])) < 2:
                continue
            model = clone(est)
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof_prob[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
            valid_mask[va_idx] = True

        thresh, _ = tune_decision_threshold(y[valid_mask], oof_prob[valid_mask])
        oof_pred = (oof_prob[valid_mask] >= thresh).astype(int)
        acc = float(accuracy_score(y[valid_mask], oof_pred))
        bacc = float(balanced_accuracy_score(y[valid_mask], oof_pred))
        f1 = float(f1_score(y[valid_mask], oof_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y[valid_mask], oof_prob[valid_mask]))
        except ValueError:
            auc = float("nan")

        results[name] = {
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "f1": f1,
            "roc_auc": auc,
            "decision_threshold": thresh,
        }
        oof_probs_map[name] = oof_prob
        print(
            f"{name:22s} | Acc: {acc:.4f} | BalAcc: {bacc:.4f} | F1: {f1:.4f} "
            f"| AUC: {auc:.4f} | Thresh: {thresh:.2f}"
        )

    best_name = max(
        results,
        key=lambda k: (
            0.0 if np.isnan(results[k]["roc_auc"]) else results[k]["roc_auc"],
            results[k]["balanced_accuracy"],
        ),
    )
    best_metrics = results[best_name]
    best_thresh = best_metrics["decision_threshold"]
    best_oof_pred = (oof_probs_map[best_name] >= best_thresh).astype(int)

    print(f"\nBest model selected: {best_name} (threshold={best_thresh:.2f})")
    print("Out-of-fold Confusion Matrix:")
    print(confusion_matrix(y, best_oof_pred))
    print("\nClassification Report:")
    print(classification_report(y, best_oof_pred, target_names=["no_touch (0)", "touching (1)"], zero_division=0))

    if best_metrics["roc_auc"] < 0.68:
        print(
            "NOTE: Cross-validation ROC-AUC is modest (< 0.68) because the recorded sensor data "
            "has coarse 1°C NVMe steps and rapid trial switching. For higher accuracy, record longer "
            "trials (45-60s touch + 60-90s cooldown) or run LibreHardwareMonitor for 0.1°C motherboard/CPU sensors.\n"
        )

    final_model = clone(candidates[best_name])
    final_model.fit(X, y)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    artifact = {
        "model": final_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "dropped_static_columns": dropped_static,
        "relative_only": args.relative_only,
        "decision_threshold": best_thresh,
        "cv_metrics": best_metrics,
        "all_model_cv": results,
        "n_rows": int(len(df)),
        "class_counts": {"no_touch": int((y == 0).sum()), "touching": int(y.sum())},
    }
    joblib.dump(artifact, args.out)

    meta_path = os.path.splitext(args.out)[0] + "_info.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in artifact.items() if k != "model"}, f, indent=2)

    print(f"Saved model to: {args.out}")
    print(f"Saved metadata to: {meta_path}")


if __name__ == "__main__":
    main()
