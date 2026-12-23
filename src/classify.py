"""Member 2: Activity group classification with subject-grouped CV.

Uses the exact shared dataset (data/features.csv) and exact held-out split
(data/test_subjects.csv) created by Member 1. Never uses energy_target as an input.

Activities are grouped into 6 plain, caregiver-meaningful everyday categories
(excluding syncJumping, a ~20s study synchronization marker with only 78 windows):
  - lying      : lyingDownLeft, lyingDownRight
  - sitting    : sittingChair, sittingSofa, sittingCouch
  - standing   : standing
  - household  : dishwashing, stakingShelves, vacuumCleaning
  - walking    : walkingSlow, walkingNormal, walkingFast
  - exercise   : cycling, step, walkingStairsUp

Models compared with 5-fold GroupKFold by subject_id on training subjects ONLY:
  1. majority_baseline  (DummyClassifier, strategy="most_frequent")
  2. logreg             (StandardScaler + LogisticRegression, class_weight="balanced")
  3. random_forest      (RandomForestClassifier, class_weight="balanced")
  4. hist_gb            (HistGradientBoostingClassifier, sample_weight="balanced")

Best model is selected strictly by GroupKFold CV OOF Macro F1 (never by the test set),
refit on all 24 training subjects, evaluated on the 7 held-out test subjects, and saved.

Outputs:
  models/classifier.joblib     Saved dict with model, labels, metrics, confusion matrix.
  outputs/classification.csv   Test predictions & class probabilities per 5s window.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

FEATURES_PATH = Path("data/features.csv")
TEST_SUBJECTS_PATH = Path("data/test_subjects.csv")
MODEL_OUT_PATH = Path("models/classifier.joblib")
PREDICTIONS_OUT_PATH = Path("outputs/classification.csv")

N_SPLITS = 5
RANDOM_STATE = 42

ACTIVITY_TO_GROUP: dict[str, str] = {
    "lyingDownLeft": "lying",
    "lyingDownRight": "lying",
    "sittingChair": "sitting",
    "sittingSofa": "sitting",
    "sittingCouch": "sitting",
    "standing": "standing",
    "dishwashing": "household",
    "stakingShelves": "household",  # exact dataset spelling
    "vacuumCleaning": "household",
    "walkingSlow": "walking",
    "walkingNormal": "walking",
    "walkingFast": "walking",
    "cycling": "exercise",
    "step": "exercise",
    "walkingStairsUp": "exercise",
}

EXCLUDED_ACTIVITIES = ["syncJumping"]
CLASS_ORDER = ["lying", "sitting", "standing", "household", "walking", "exercise"]


def build_models() -> dict[str, object]:
    """Return fresh, unfitted candidate classifiers."""
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gb": HistGradientBoostingClassifier(
            max_iter=220,
            max_depth=8,
            learning_rate=0.07,
            random_state=RANDOM_STATE,
        ),
    }


def _fit_model(model_name: str, estimator: object, X: pd.DataFrame, y: np.ndarray) -> object:
    """Fit model, using balanced sample weights for HistGradientBoosting."""
    if model_name == "hist_gb":
        sw = compute_sample_weight(class_weight="balanced", y=y)
        estimator.fit(X, y, sample_weight=sw)
    else:
        estimator.fit(X, y)
    return estimator


def evaluate_group_cv(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> dict[str, float]:
    """Run GroupKFold CV grouped by subject_id and return Macro F1 and Accuracy."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.empty_like(y, dtype=object)
    fold_f1s: list[float] = []
    fold_accs: list[float] = []

    for train_idx, val_idx in gkf.split(X, y, groups):
        est = build_models()[model_name]
        _fit_model(model_name, est, X.iloc[train_idx], y[train_idx])
        preds = est.predict(X.iloc[val_idx])
        oof_pred[val_idx] = preds
        fold_f1s.append(float(f1_score(y[val_idx], preds, labels=CLASS_ORDER, average="macro", zero_division=0)))
        fold_accs.append(float(accuracy_score(y[val_idx], preds)))

    return {
        "cv_oof_macro_f1": float(f1_score(y, oof_pred, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "cv_oof_accuracy": float(accuracy_score(y, oof_pred)),
        "cv_fold_f1_mean": float(np.mean(fold_f1s)),
        "cv_fold_f1_std": float(np.std(fold_f1s)),
        "cv_fold_acc_mean": float(np.mean(fold_accs)),
        "cv_fold_acc_std": float(np.std(fold_accs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SeniorCare Member 2 activity classifier")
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
        raise ValueError("No feature columns prefixed with 'f_' found.")
    leaked = [c for c in feature_cols if "energy" in c.lower() or "target" in c.lower() or "activity" in c.lower()]
    if leaked:
        raise ValueError(f"Refusing leaked feature columns: {leaked}")

    # Exclude study sync marker and map 15 everyday activities to 6 plain groups
    df["subject_id"] = df["subject_id"].astype(str)
    excluded_rows = int(df["activity"].isin(EXCLUDED_ACTIVITIES).sum())
    work_df = df[~df["activity"].isin(EXCLUDED_ACTIVITIES)].copy()
    unmapped = sorted(set(work_df["activity"].unique()) - set(ACTIVITY_TO_GROUP.keys()))
    if unmapped:
        raise ValueError(f"Unmapped activities found in features.csv: {unmapped}")
    work_df["activity_group"] = work_df["activity"].map(ACTIVITY_TO_GROUP)

    is_test = work_df["subject_id"].isin(test_set)
    train_df = work_df.loc[~is_test].reset_index(drop=True)
    test_df = work_df.loc[is_test].reset_index(drop=True)

    train_subjects = sorted(train_df["subject_id"].unique().tolist())
    print(f"Excluded {excluded_rows} syncJumping windows (study marker).")
    print(f"Train: {len(train_subjects)} subjects, {len(train_df)} windows")
    print(f"Test:  {len(test_subjects)} subjects, {len(test_df)} windows ({test_subjects})")
    print(f"Features: {len(feature_cols)} ankle+wrist accelerometer features (no energy/HR leakage)")
    print(f"Classes ({len(CLASS_ORDER)}): {CLASS_ORDER}")

    X_train = train_df[feature_cols]
    y_train = train_df["activity_group"].to_numpy(dtype=object)
    groups_train = train_df["subject_id"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["activity_group"].to_numpy(dtype=object)

    n_splits = min(N_SPLITS, len(train_subjects))
    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}

    model_names = ("majority_baseline", "logreg", "random_forest", "hist_gb")
    print(f"\n=== GroupKFold ({n_splits} folds by subject_id) on Training Set ===")
    print(f"{'Model':<18} {'CV Macro F1':>12} {'CV Acc':>9} {'Fold F1 (mean±std)':>22}")
    for name in model_names:
        cv_m = evaluate_group_cv(name, X_train, y_train, groups_train, n_splits)
        cv_results[name] = cv_m
        print(
            f"{name:<18} {cv_m['cv_oof_macro_f1']:12.4f} {cv_m['cv_oof_accuracy']:9.4f} "
            f"{cv_m['cv_fold_f1_mean']:9.4f} ± {cv_m['cv_fold_f1_std']:.4f}"
        )

    # Select best model strictly by CV OOF Macro F1 (highest wins)
    best_name = max(cv_results, key=lambda k: cv_results[k]["cv_oof_macro_f1"])

    print("\n=== Held-Out Test Set (7 unseen subjects) ===")
    print(f"{'Model':<18} {'Test Macro F1':>14} {'Test Acc':>10} {'Weighted F1':>12}")
    for name in model_names:
        est = _fit_model(name, build_models()[name], X_train, y_train)
        fitted_models[name] = est
        preds = est.predict(X_test)
        test_m = {
            "test_macro_f1": float(f1_score(y_test, preds, labels=CLASS_ORDER, average="macro", zero_division=0)),
            "test_weighted_f1": float(f1_score(y_test, preds, labels=CLASS_ORDER, average="weighted", zero_division=0)),
            "test_accuracy": float(accuracy_score(y_test, preds)),
        }
        test_results[name] = test_m
        marker = "  <-- selected by CV" if name == best_name else ""
        print(
            f"{name:<18} {test_m['test_macro_f1']:14.4f} {test_m['test_accuracy']:10.4f} "
            f"{test_m['test_weighted_f1']:12.4f}{marker}"
        )

    best_model = fitted_models[best_name]
    best_preds = best_model.predict(X_test)
    best_proba = best_model.predict_proba(X_test)
    proba_classes = list(best_model.classes_)

    cm = confusion_matrix(y_test, best_preds, labels=CLASS_ORDER)
    report = classification_report(
        y_test, best_preds, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )

    print(f"\nPer-class test report ({best_name}):")
    print(classification_report(y_test, best_preds, labels=CLASS_ORDER, zero_division=0))

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "class_names": CLASS_ORDER,
        "model_classes": proba_classes,
        "activity_to_group": ACTIVITY_TO_GROUP,
        "excluded_activities": EXCLUDED_ACTIVITIES,
        "window_seconds": 5,
        "n_splits": n_splits,
        "seed": RANDOM_STATE,
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "cv_metrics": cv_results,
        "test_metrics": test_results,
        "confusion_matrix": cm.tolist(),
        "per_class_report": report,
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)

    # Save test predictions CSV with probabilities
    out_df = pd.DataFrame({
        "subject_id": test_df["subject_id"].values,
        "window_start": test_df["window_start"].values,
        "activity": test_df["activity"].values,
        "true_group": y_test,
        "predicted_group": best_preds,
        "correct": (y_test == best_preds).astype(int),
        "confidence": np.max(best_proba, axis=1),
    })
    for cls_name in CLASS_ORDER:
        idx = proba_classes.index(cls_name)
        out_df[f"prob_{cls_name}"] = best_proba[:, idx]

    args.pred_out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.pred_out, index=False)

    print(f"Saved best classifier ({best_name}) -> {args.model_out}")
    print(f"Saved test predictions ({len(out_df)} rows) -> {args.pred_out}")

    # Per-subject test accuracy summary
    per_subj = out_df.groupby("subject_id").agg(
        windows=("correct", "size"),
        accuracy=("correct", "mean"),
        avg_confidence=("confidence", "mean"),
    )
    print("\nPer-subject test accuracy:")
    print(per_subj.round(3).to_string())


if __name__ == "__main__":
    main()
