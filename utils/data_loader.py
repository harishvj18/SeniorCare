"""Safe, cached data and model loaders with clear missing-file and schema errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATHS = {
    "features": PROJECT_ROOT / "data" / "features.csv",
    "test_subjects": PROJECT_ROOT / "data" / "test_subjects.csv",
    "demographics": PROJECT_ROOT / "data" / "GOTOV_DataSummary.csv",
    # Member 1: Energy expenditure regression
    "regressor": PROJECT_ROOT / "models" / "regressor.joblib",
    "regression_preds": PROJECT_ROOT / "outputs" / "regression.csv",
    # Member 2: Activity group classification
    "classifier": PROJECT_ROOT / "models" / "classifier.joblib",
    "classification_preds": PROJECT_ROOT / "outputs" / "classification.csv",
    # Member 3: Unsupervised activity clustering
    "clusterer": PROJECT_ROOT / "models" / "clusterer.joblib",
    "cluster_assignments": PROJECT_ROOT / "outputs" / "clusters.csv",
}

REQUIRED_FEATURES_COLS = {"subject_id", "window_start", "activity", "energy_target"}
REQUIRED_TEST_COLS = {"subject_id"}
REQUIRED_REGRESSION_COLS = {"subject_id", "window_start", "actual", "predicted"}
REQUIRED_BUNDLE_KEYS = {"model", "model_name", "feature_columns", "cv_metrics", "test_metrics"}

REQUIRED_CLF_COLS = {"subject_id", "window_start", "true_group", "predicted_group", "correct", "confidence"}
REQUIRED_CLF_KEYS = {"model", "model_name", "feature_columns", "class_names", "cv_metrics", "test_metrics", "confusion_matrix"}

REQUIRED_CLUSTER_COLS = {"subject_id", "window_start", "split", "cluster_id", "cluster_label", "pc1", "pc2"}
REQUIRED_CLUSTER_KEYS = {"scaler", "pca", "kmeans", "feature_columns", "best_k", "k_scores", "cluster_labels", "cluster_profiles"}


@dataclass
class RepoStatus:
    """Tracks which real repository artifacts are present, valid, or missing."""

    features_ok: bool = False
    test_subjects_ok: bool = False
    regression_ok: bool = False
    regressor_ok: bool = False
    demographics_ok: bool = False
    classifier_ok: bool = False
    classification_ok: bool = False
    clusterer_ok: bool = False
    clusters_ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def check_repo_files() -> dict[str, dict[str, Any]]:
    """Return existence and size metadata for every expected repo file."""
    specs = [
        ("features", True, "Shared 5-second window features & study activity labels"),
        ("test_subjects", True, "List of 7 held-out test participants"),
        ("regressor", True, "Member 1 saved energy expenditure model bundle (read-only)"),
        ("regression_preds", True, "Member 1 held-out test energy predictions"),
        ("classifier", False, "Member 2 saved activity group classifier bundle (read-only)"),
        ("classification_preds", False, "Member 2 held-out test activity predictions"),
        ("clusterer", False, "Member 3 saved PCA + K-Means clustering bundle (read-only)"),
        ("cluster_assignments", False, "Member 3 cluster assignments + 2D PCA coords"),
        ("demographics", False, "Optional GOTOV participant age/sex/weight summary"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for key, required, desc in specs:
        p = PATHS[key]
        out[key] = {
            "path": p,
            "rel_path": _rel(p),
            "required": required,
            "exists": p.is_file(),
            "size_bytes": p.stat().st_size if p.is_file() else 0,
            "description": desc,
        }
    return out


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_resource(show_spinner=False)
def load_joblib_cached(path_str: str) -> dict[str, Any]:
    return joblib.load(path_str)


def load_all_data() -> dict[str, Any]:
    """Load all real project artifacts safely without crashing on missing files."""
    status = RepoStatus()
    features_df: pd.DataFrame | None = None
    test_subjects: list[str] = []
    regression_df: pd.DataFrame | None = None
    merged_test_df: pd.DataFrame | None = None
    bundle: dict[str, Any] | None = None
    clf_bundle: dict[str, Any] | None = None
    clf_preds_df: pd.DataFrame | None = None
    cluster_bundle: dict[str, Any] | None = None
    clusters_df: pd.DataFrame | None = None
    demographics_df: pd.DataFrame | None = None

    # 1. data/features.csv
    p_feat = PATHS["features"]
    if not p_feat.is_file():
        status.errors.append(
            f"Missing required file `{_rel(p_feat)}`. "
            "Generate it with: `python src/preprocess.py --raw-dir \"path/to/GOTOV_dataset\"`."
        )
    else:
        try:
            df = load_csv_cached(str(p_feat)).copy()
            missing_cols = sorted(REQUIRED_FEATURES_COLS - set(df.columns))
            f_cols = [c for c in df.columns if c.startswith("f_")]
            if missing_cols:
                status.errors.append(
                    f"`{_rel(p_feat)}` is missing expected columns: {', '.join(missing_cols)}."
                )
            elif not f_cols:
                status.errors.append(f"`{_rel(p_feat)}` has no `f_` sensor feature columns.")
            else:
                df["subject_id"] = df["subject_id"].astype(str)
                features_df = df
                status.features_ok = True
        except Exception as exc:
            status.errors.append(f"Could not read `{_rel(p_feat)}`: {exc}")

    # 2. data/test_subjects.csv
    p_test = PATHS["test_subjects"]
    if not p_test.is_file():
        status.errors.append(
            f"Missing required file `{_rel(p_test)}`. "
            "Generate it with: `python src/preprocess.py --raw-dir \"path/to/GOTOV_dataset\"`."
        )
    else:
        try:
            tdf = load_csv_cached(str(p_test))
            if not REQUIRED_TEST_COLS.issubset(tdf.columns):
                missing_cols = sorted(REQUIRED_TEST_COLS - set(tdf.columns))
                status.errors.append(f"`{_rel(p_test)}` is missing columns: {', '.join(missing_cols)}.")
            else:
                test_subjects = tdf["subject_id"].astype(str).tolist()
                if not test_subjects:
                    status.errors.append(f"`{_rel(p_test)}` contains zero subject IDs.")
                else:
                    status.test_subjects_ok = True
        except Exception as exc:
            status.errors.append(f"Could not read `{_rel(p_test)}`: {exc}")

    # 3. outputs/regression.csv (Member 1)
    p_reg = PATHS["regression_preds"]
    if not p_reg.is_file():
        status.errors.append(
            f"Missing required file `{_rel(p_reg)}`. Generate it with: `python src/predict.py`."
        )
    else:
        try:
            df = load_csv_cached(str(p_reg)).copy()
            missing_cols = sorted(REQUIRED_REGRESSION_COLS - set(df.columns))
            if missing_cols:
                status.errors.append(f"`{_rel(p_reg)}` is missing expected columns: {', '.join(missing_cols)}.")
            else:
                df["subject_id"] = df["subject_id"].astype(str)
                regression_df = df
                status.regression_ok = True
        except Exception as exc:
            status.errors.append(f"Could not read `{_rel(p_reg)}`: {exc}")

    # 4. models/regressor.joblib (Member 1, read-only)
    p_mod = PATHS["regressor"]
    if not p_mod.is_file():
        status.errors.append(
            f"Missing required file `{_rel(p_mod)}`. Generate it with: `python src/predict.py`."
        )
    else:
        try:
            obj = load_joblib_cached(str(p_mod))
            if not isinstance(obj, dict):
                status.errors.append(f"`{_rel(p_mod)}` has unexpected format ({type(obj).__name__}); expected dict bundle.")
            else:
                missing_keys = sorted(REQUIRED_BUNDLE_KEYS - set(obj.keys()))
                if missing_keys:
                    status.errors.append(f"`{_rel(p_mod)}` is missing expected bundle keys: {', '.join(missing_keys)}.")
                else:
                    bundle = obj
                    status.regressor_ok = True
        except Exception as exc:
            status.errors.append(f"Could not load `{_rel(p_mod)}` (check scikit-learn/joblib version): {exc}")

    # 5. Member 2: models/classifier.joblib (read-only, graceful fallback)
    p_clf = PATHS["classifier"]
    if p_clf.is_file():
        try:
            obj = load_joblib_cached(str(p_clf))
            if isinstance(obj, dict) and REQUIRED_CLF_KEYS.issubset(obj.keys()):
                clf_bundle = obj
                status.classifier_ok = True
            else:
                status.warnings.append(f"`{_rel(p_clf)}` is missing expected keys; classifier disabled.")
        except Exception as exc:
            status.warnings.append(f"Could not load `{_rel(p_clf)}`: {exc}")
    else:
        status.warnings.append(
            f"`{_rel(p_clf)}` not found. Generate it with: `python src/classify.py`."
        )

    # 6. Member 2: outputs/classification.csv
    p_clfp = PATHS["classification_preds"]
    if p_clfp.is_file():
        try:
            cdf = load_csv_cached(str(p_clfp)).copy()
            if REQUIRED_CLF_COLS.issubset(cdf.columns):
                cdf["subject_id"] = cdf["subject_id"].astype(str)
                clf_preds_df = cdf
                status.classification_ok = True
            else:
                missing_cols = sorted(REQUIRED_CLF_COLS - set(cdf.columns))
                status.warnings.append(f"`{_rel(p_clfp)}` missing columns: {missing_cols}.")
        except Exception as exc:
            status.warnings.append(f"Could not read `{_rel(p_clfp)}`: {exc}")
    else:
        status.warnings.append(
            f"`{_rel(p_clfp)}` not found. Generate it with: `python src/classify.py`."
        )

    # 7. Member 3: models/clusterer.joblib (read-only, graceful fallback)
    p_clu = PATHS["clusterer"]
    if p_clu.is_file():
        try:
            obj = load_joblib_cached(str(p_clu))
            if isinstance(obj, dict) and REQUIRED_CLUSTER_KEYS.issubset(obj.keys()):
                cluster_bundle = obj
                status.clusterer_ok = True
            else:
                status.warnings.append(f"`{_rel(p_clu)}` is missing expected keys; cluster model disabled.")
        except Exception as exc:
            status.warnings.append(f"Could not load `{_rel(p_clu)}`: {exc}")
    else:
        status.warnings.append(
            f"`{_rel(p_clu)}` not found. Generate it with: `python src/cluster.py`."
        )

    # 8. Member 3: outputs/clusters.csv
    p_clup = PATHS["cluster_assignments"]
    if p_clup.is_file():
        try:
            kdf = load_csv_cached(str(p_clup)).copy()
            if REQUIRED_CLUSTER_COLS.issubset(kdf.columns):
                kdf["subject_id"] = kdf["subject_id"].astype(str)
                clusters_df = kdf
                status.clusters_ok = True
            else:
                missing_cols = sorted(REQUIRED_CLUSTER_COLS - set(kdf.columns))
                status.warnings.append(f"`{_rel(p_clup)}` missing columns: {missing_cols}.")
        except Exception as exc:
            status.warnings.append(f"Could not read `{_rel(p_clup)}`: {exc}")
    else:
        status.warnings.append(
            f"`{_rel(p_clup)}` not found. Generate it with: `python src/cluster.py`."
        )

    # 9. Optional GOTOV_DataSummary.csv
    p_demo = PATHS["demographics"]
    if p_demo.is_file():
        try:
            ddf = load_csv_cached(str(p_demo)).copy()
            if "ID" in ddf.columns:
                ddf["ID"] = ddf["ID"].astype(str)
                demographics_df = ddf
                status.demographics_ok = True
            else:
                status.warnings.append(f"`{_rel(p_demo)}` missing `ID` column — demographics skipped.")
        except Exception as exc:
            status.warnings.append(f"Could not read optional `{_rel(p_demo)}`: {exc}")

    # 10. Merge held-out test predictions across Members 1, 2, and 3
    if status.features_ok and status.regression_ok and features_df is not None and regression_df is not None:
        merged = regression_df.merge(
            features_df[["subject_id", "window_start", "activity", "energy_target"]],
            on=["subject_id", "window_start"],
            how="left",
        )
        if status.classification_ok and clf_preds_df is not None:
            merged = merged.merge(
                clf_preds_df[["subject_id", "window_start", "true_group", "predicted_group", "correct", "confidence"]],
                on=["subject_id", "window_start"],
                how="left",
            )
        if status.clusters_ok and clusters_df is not None:
            merged = merged.merge(
                clusters_df[["subject_id", "window_start", "cluster_id", "cluster_label", "pc1", "pc2", "dist_to_center"]],
                on=["subject_id", "window_start"],
                how="left",
            )
        merged["error"] = merged["predicted"] - merged["actual"]
        merged["abs_error"] = merged["error"].abs()
        merged["window_sec"] = (merged["window_start"] - merged.groupby("subject_id")["window_start"].transform("min")) / 1000.0
        merged = merged.sort_values(["subject_id", "window_start"]).reset_index(drop=True)
        merged["record_min"] = merged.groupby("subject_id").cumcount() * 5.0 / 60.0
        dt_ms = merged.groupby("subject_id")["window_start"].diff().fillna(5000.0)
        merged["segment_break"] = dt_ms > 10000.0
        merged["segment_id"] = merged.groupby("subject_id")["segment_break"].cumsum() + 1
        merged_test_df = merged

    return {
        "status": status,
        "features": features_df,
        "test_subjects": test_subjects,
        "regression": regression_df,
        "merged_test": merged_test_df,
        "bundle": bundle,
        "clf_bundle": clf_bundle,
        "clf_preds": clf_preds_df,
        "cluster_bundle": cluster_bundle,
        "clusters": clusters_df,
        "demographics": demographics_df,
        "file_check": check_repo_files(),
    }


def show_missing_required_box(errors: list[str]) -> None:
    """Render clear, high-contrast missing-file error box with recovery steps."""
    items_html = "".join(f"<li>{e}</li>" for e in errors)
    st.markdown(
        f"""
        <div class="sc-banner sc-banner-alert" role="alert">
            <span class="sc-tag sc-tag-review">[!] MISSING OR INVALID FILE</span>
            <h3 style="margin-top:0.4rem;">Required project data could not be loaded</h3>
            <p>Please check the files below before viewing this page:</p>
            <ul>{items_html}</ul>
            <p style="margin-bottom:0;">
                <strong>How to fix:</strong> Run Streamlit from the
                <code>SeniorCare_GOTOV</code> folder containing <code>data/</code>,
                <code>models/</code>, and <code>outputs/</code>. See <code>README.md</code>
                for setup commands.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_subject_demo(demographics_df: pd.DataFrame | None, subject_id: str) -> dict[str, Any] | None:
    """Look up real demographic row for a subject from GOTOV_DataSummary.csv if present."""
    if demographics_df is None or "ID" not in demographics_df.columns:
        return None
    match = demographics_df[demographics_df["ID"].astype(str) == str(subject_id)]
    if match.empty:
        return None
    return match.iloc[0].to_dict()
