"""Train and compare energy expenditure regressors with subject-grouped CV.

Models compared (using GroupKFold by subject_id on the training subjects only):
  1. Mean baseline  (DummyRegressor, strategy="mean")
  2. Ridge          (StandardScaler + Ridge)
  3. Random Forest  (RandomForestRegressor)

The winning model is selected strictly by GroupKFold CV MAE (never by the test set),
refit on all training subjects, evaluated on the 7 held-out test subjects from
data/test_subjects.csv, and saved via joblib along with the feature column list.

Outputs:
    models/regressor.joblib  Saved dict with fitted model, feature_columns, and metrics.
    outputs/regression.csv   Test-set predictions (subject_id, window_start, actual, predicted).

Usage:
    python src/predict.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = Path("data/features.csv")
TEST_SUBJECTS_PATH = Path("data/test_subjects.csv")
MODEL_OUT_PATH = Path("models/regressor.joblib")
PREDICTIONS_OUT_PATH = Path("outputs/regression.csv")

N_SPLITS = 5
RANDOM_STATE = 42


def build_models() -> dict[str, object]:
    """Return fresh, unfitted candidate models."""
    return {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_group_cv(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> dict[str, float]:
    """Run GroupKFold CV grouped by subject_id and return MAE and R² statistics."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.empty_like(y, dtype=np.float64)
    fold_maes: list[float] = []
    fold_r2s: list[float] = []

    for train_idx, val_idx in gkf.split(X, y, groups):
        estimator = build_models()[model_name]
        estimator.fit(X.iloc[train_idx], y[train_idx])
        preds = estimator.predict(X.iloc[val_idx])
        oof_pred[val_idx] = preds
        fold_maes.append(float(mean_absolute_error(y[val_idx], preds)))
        fold_r2s.append(float(r2_score(y[val_idx], preds)))

    return {
        "cv_oof_mae": float(mean_absolute_error(y, oof_pred)),
        "cv_oof_r2": float(r2_score(y, oof_pred)),
        "cv_fold_mae_mean": float(np.mean(fold_maes)),
        "cv_fold_mae_std": float(np.std(fold_maes)),
        "cv_fold_r2_mean": float(np.mean(fold_r2s)),
        "cv_fold_r2_std": float(np.std(fold_r2s)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SeniorCare Member 1 regressors")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--test-subjects", type=Path, default=TEST_SUBJECTS_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_OUT_PATH)
    parser.add_argument("--pred-out", type=Path, default=PREDICTIONS_OUT_PATH)
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    test_subjects = pd.read_csv(args.test_subjects)["subject_id"].astype(str).tolist()
    test_set = set(test_subjects)

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if not feature_cols:
        raise ValueError("No feature columns prefixed with 'f_' found in features file.")

    # Strict subject-level split (no subject appears in both train and test)
    is_test = df["subject_id"].astype(str).isin(test_set)
    train_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)

    train_subjects = sorted(train_df["subject_id"].unique().tolist())
    print(f"Train: {len(train_subjects)} subjects, {len(train_df)} windows")
    print(f"Test:  {len(test_subjects)} subjects, {len(test_df)} windows ({test_subjects})")
    print(f"Features: {len(feature_cols)} ankle+wrist accelerometer features")

    X_train = train_df[feature_cols]
    y_train = train_df["energy_target"].to_numpy(dtype=np.float64)
    groups_train = train_df["subject_id"].astype(str).to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["energy_target"].to_numpy(dtype=np.float64)

    n_splits = min(N_SPLITS, len(train_subjects))
    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}

    print(f"\n=== GroupKFold ({n_splits} folds by subject_id) on Training Set ===")
    print(f"{'Model':<16} {'CV OOF MAE':>11} {'CV OOF R²':>10} {'Fold MAE (mean±std)':>22} {'Fold R² (mean±std)':>22}")
    for name in ("mean_baseline", "ridge", "random_forest"):
        cv_m = evaluate_group_cv(name, X_train, y_train, groups_train, n_splits)
        cv_results[name] = cv_m
        print(
            f"{name:<16} {cv_m['cv_oof_mae']:11.4f} {cv_m['cv_oof_r2']:10.4f} "
            f"{cv_m['cv_fold_mae_mean']:9.4f} ± {cv_m['cv_fold_mae_std']:.4f}   "
            f"{cv_m['cv_fold_r2_mean']:9.4f} ± {cv_m['cv_fold_r2_std']:.4f}"
        )

    # Select best model strictly by GroupKFold CV OOF MAE (lowest wins)
    best_name = min(cv_results, key=lambda k: cv_results[k]["cv_oof_mae"])

    print("\n=== Held-Out Test Set (7 unseen subjects, energy_target in kcal/min) ===")
    print(f"{'Model':<16} {'Test MAE':>10} {'Test R²':>10}")
    for name in ("mean_baseline", "ridge", "random_forest"):
        est = build_models()[name]
        est.fit(X_train, y_train)
        fitted_models[name] = est
        preds = est.predict(X_test)
        test_m = {
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_r2": float(r2_score(y_test, preds)),
        }
        test_results[name] = test_m
        marker = "  <-- selected by CV" if name == best_name else ""
        print(f"{name:<16} {test_m['test_mae']:10.4f} {test_m['test_r2']:10.4f}{marker}")

    # Save winning model bundle (includes feature column list)
    best_model = fitted_models[best_name]
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "target_column": "energy_target",
        "target_unit": "kcal/min",
        "window_seconds": 5,
        "smoothing_window_seconds": 30,
        "sampling_rate_hz": 85.714,
        "n_splits": n_splits,
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "cv_metrics": cv_results,
        "test_metrics": test_results,
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)

    # Save test predictions for selected model
    best_preds = best_model.predict(X_test)
    out_pred_df = pd.DataFrame({
        "subject_id": test_df["subject_id"].values,
        "window_start": test_df["window_start"].values,
        "actual": y_test,
        "predicted": best_preds,
    })
    args.pred_out.parent.mkdir(parents=True, exist_ok=True)
    out_pred_df.to_csv(args.pred_out, index=False)

    print(f"\nSaved best model ({best_name}) -> {args.model_out}")
    print(f"Saved test predictions ({len(out_pred_df)} rows) -> {args.pred_out}")

    # Per-subject test error summary for transparency
    out_pred_df["abs_err"] = np.abs(out_pred_df["actual"] - out_pred_df["predicted"])
    print("\nPer-subject test MAE (kcal/min):")
    per_subj = out_pred_df.groupby("subject_id").agg(
        windows=("actual", "size"),
        actual_mean=("actual", "mean"),
        pred_mean=("predicted", "mean"),
        mae=("abs_err", "mean"),
    )
    print(per_subj.round(3).to_string())


if __name__ == "__main__":
    main()
