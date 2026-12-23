"""Member 3: Unsupervised activity clustering (StandardScaler -> PCA -> K-Means).

Fits strictly on the 24 training subjects' 32 ankle+wrist accelerometer features
(NO activity labels and NO energy_target are ever used during fitting).

Selects k in 2..8 by training-set Silhouette Score, evaluates generalization on the
7 held-out test subjects (data/test_subjects.csv), and names each cluster post-hoc
using plain-English summaries of the activities and average energy inside it.

Outputs:
  models/clusterer.joblib   Saved dict with scaler, pca, kmeans, k_scores, profiles.
  outputs/clusters.csv      Cluster assignments + 2D PCA coordinates for all windows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = Path("data/features.csv")
TEST_SUBJECTS_PATH = Path("data/test_subjects.csv")
MODEL_OUT_PATH = Path("models/clusterer.joblib")
ASSIGNMENTS_OUT_PATH = Path("outputs/clusters.csv")

RANDOM_STATE = 42
K_RANGE = list(range(2, 9))
PCA_VARIANCE_TARGET = 0.90
SILHOUETTE_SAMPLE_SIZE = 4000

ACTIVITY_TO_GROUP: dict[str, str] = {
    "lyingDownLeft": "lying",
    "lyingDownRight": "lying",
    "sittingChair": "sitting",
    "sittingSofa": "sitting",
    "sittingCouch": "sitting",
    "standing": "standing",
    "dishwashing": "household",
    "stakingShelves": "household",
    "vacuumCleaning": "household",
    "walkingSlow": "walking",
    "walkingNormal": "walking",
    "walkingFast": "walking",
    "cycling": "exercise",
    "step": "exercise",
    "walkingStairsUp": "exercise",
    "syncJumping": "sync marker",
}


def _describe_energy(mean_kcal: float) -> str:
    if mean_kcal < 2.2:
        return "very light"
    if mean_kcal < 3.8:
        return "light"
    if mean_kcal < 6.0:
        return "moderate"
    return "higher effort"


def _make_cluster_name(cid: int, train_sub: pd.DataFrame) -> tuple[str, dict[str, object]]:
    """Build an honest post-hoc plain-English label from training windows ONLY."""
    grp_counts = train_sub["activity"].map(lambda a: ACTIVITY_TO_GROUP.get(str(a), "other")).value_counts()
    top_groups = grp_counts.head(2)
    top_pct_1 = float(top_groups.iloc[0] / len(train_sub) * 100.0)
    top_name_1 = str(top_groups.index[0])

    top_acts = train_sub["activity"].value_counts().head(3)
    top_acts_list = [f"{k} ({v / len(train_sub) * 100:.0f}%)" for k, v in top_acts.items()]
    mean_energy = float(train_sub["energy_target"].mean())
    effort_word = _describe_energy(mean_energy)

    if len(top_groups) >= 2 and float(top_groups.iloc[1] / len(train_sub) * 100.0) >= 20.0:
        label = f"Cluster {cid}: Mostly {top_name_1} & {top_groups.index[1]} ({effort_word})"
    else:
        label = f"Cluster {cid}: Mostly {top_name_1} ({effort_word})"

    profile = {
        "cluster_id": int(cid),
        "label": label,
        "dominant_group": top_name_1,
        "dominant_group_pct": round(top_pct_1, 1),
        "train_windows": int(len(train_sub)),
        "mean_energy_kcal_min": round(mean_energy, 2),
        "top_activities": top_acts_list,
        "mean_wrist_mag_std": round(float(train_sub["f_wrist_mag_std"].mean()), 3),
        "mean_ankle_mag_std": round(float(train_sub["f_ankle_mag_std"].mean()), 3),
    }
    return label, profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit SeniorCare Member 3 activity clustering pipeline")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--test-subjects", type=Path, default=TEST_SUBJECTS_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_OUT_PATH)
    parser.add_argument("--out-csv", type=Path, default=ASSIGNMENTS_OUT_PATH)
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    df["subject_id"] = df["subject_id"].astype(str)
    test_subjects = pd.read_csv(args.test_subjects)["subject_id"].astype(str).tolist()
    test_set = set(test_subjects)

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if not feature_cols:
        raise ValueError("No feature columns prefixed with 'f_' found.")

    is_test = df["subject_id"].isin(test_set)
    train_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)
    train_subjects = sorted(train_df["subject_id"].unique().tolist())

    print(f"Train: {len(train_subjects)} subjects, {len(train_df)} windows")
    print(f"Test:  {len(test_subjects)} subjects, {len(test_df)} windows")
    print(f"Features: {len(feature_cols)} unsupervised ankle+wrist features (no labels/energy used in fit)")

    # Fit StandardScaler + PCA strictly on training subjects
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[feature_cols])
    pca = PCA(n_components=PCA_VARIANCE_TARGET, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)

    X_test_scaled = scaler.transform(test_df[feature_cols])
    X_test_pca = pca.transform(X_test_scaled)

    cum_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA retained {pca.n_components_} components explaining {cum_var * 100:.1f}% of variance.")

    # Select k in 2..8 by training Silhouette Score
    k_scores: dict[int, float] = {}
    models_by_k: dict[int, KMeans] = {}
    sample_n = min(SILHOUETTE_SAMPLE_SIZE, len(X_train_pca))

    print("\n=== K-Means Selection (Training Set Silhouette Score) ===")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels_tr = km.fit_predict(X_train_pca)
        sil = float(silhouette_score(X_train_pca, labels_tr, sample_size=sample_n, random_state=RANDOM_STATE))
        k_scores[k] = sil
        models_by_k[k] = km
        print(f"  k = {k}: train silhouette = {sil:.4f}")

    best_k = max(k_scores, key=lambda k: k_scores[k])
    best_km = models_by_k[best_k]
    print(f"Selected k = {best_k} (highest training silhouette: {k_scores[best_k]:.4f})")

    # Compute cluster assignments & distances to center for train and test
    tr_labels = best_km.predict(X_train_pca)
    te_labels = best_km.predict(X_test_pca)
    test_sil = float(silhouette_score(X_test_pca, te_labels))
    print(f"Held-out test silhouette (k = {best_k}): {test_sil:.4f}")

    tr_dists = np.linalg.norm(X_train_pca - best_km.cluster_centers_[tr_labels], axis=1)
    te_dists = np.linalg.norm(X_test_pca - best_km.cluster_centers_[te_labels], axis=1)

    # Order clusters consistently from lowest to highest training mean energy (readable for caregivers!)
    energy_order = (
        pd.DataFrame({"cid": tr_labels, "energy": train_df["energy_target"].values})
        .groupby("cid")["energy"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(energy_order)}
    tr_labels_ord = np.array([remap[int(c)] for c in tr_labels], dtype=int)
    te_labels_ord = np.array([remap[int(c)] for c in te_labels], dtype=int)

    # Post-hoc plain-English names & profiles (computed on training windows ONLY)
    cluster_labels_map: dict[int, str] = {}
    cluster_profiles: list[dict[str, object]] = []
    print("\n=== Post-Hoc Cluster Profiles (Training Windows) ===")
    for cid in range(best_k):
        sub_tr = train_df.loc[tr_labels_ord == cid]
        lbl, prof = _make_cluster_name(cid, sub_tr)
        cluster_labels_map[cid] = lbl
        cluster_profiles.append(prof)
        print(f"  {lbl} | n={prof['train_windows']} | avg={prof['mean_energy_kcal_min']} kcal/min | top={prof['top_activities']}")

    # Save full assignments CSV (both train & test tagged clearly)
    tr_out = pd.DataFrame({
        "subject_id": train_df["subject_id"].values,
        "window_start": train_df["window_start"].values,
        "split": "train",
        "activity": train_df["activity"].values,
        "cluster_id": tr_labels_ord,
        "cluster_label": [cluster_labels_map[int(c)] for c in tr_labels_ord],
        "pc1": X_train_pca[:, 0],
        "pc2": X_train_pca[:, 1],
        "dist_to_center": tr_dists,
    })
    te_out = pd.DataFrame({
        "subject_id": test_df["subject_id"].values,
        "window_start": test_df["window_start"].values,
        "split": "test",
        "activity": test_df["activity"].values,
        "cluster_id": te_labels_ord,
        "cluster_label": [cluster_labels_map[int(c)] for c in te_labels_ord],
        "pc1": X_test_pca[:, 0],
        "pc2": X_test_pca[:, 1],
        "dist_to_center": te_dists,
    })
    all_out = pd.concat([tr_out, te_out], ignore_index=True).sort_values(["subject_id", "window_start"])

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    all_out.to_csv(args.out_csv, index=False)

    bundle = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": best_km,
        "cluster_remap": remap,
        "feature_columns": feature_cols,
        "best_k": int(best_k),
        "k_scores": {int(k): float(v) for k, v in k_scores.items()},
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "pca_total_variance": cum_var,
        "cluster_labels": cluster_labels_map,
        "cluster_profiles": cluster_profiles,
        "train_silhouette": float(k_scores[best_k]),
        "test_silhouette": float(test_sil),
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "seed": RANDOM_STATE,
        "note": "Clusters fit strictly on training-subject motion features only (no labels or energy used).",
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)

    print(f"\nSaved clustering pipeline -> {args.model_out}")
    print(f"Saved cluster assignments ({len(all_out)} rows) -> {args.out_csv}")


if __name__ == "__main__":
    main()
