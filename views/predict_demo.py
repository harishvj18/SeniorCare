"""Try It page: give real, custom, or CSV inputs -> live outputs from M1, M2, and M3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

from utils.data_loader import show_missing_required_box
from utils.styles import (
    PALETTE,
    friendly_activity,
    friendly_class_group,
    friendly_feature_name,
    render_page_footer,
    style_plotly,
)


def _effort_band(kcal_per_min: float) -> tuple[str, str, str]:
    if kcal_per_min < 2.2:
        return ("[1/4] VERY LIGHT (REST)", "Similar to lying down or sitting quietly.", "sc-tag-ok")
    if kcal_per_min < 3.8:
        return ("[2/4] LIGHT EFFORT", "Similar to standing, washing dishes, or gentle household tasks.", "sc-tag-ok")
    if kcal_per_min < 6.0:
        return ("[3/4] MODERATE EFFORT", "Similar to vacuuming or walking at a slow to normal pace.", "sc-tag-sim")
    return ("[4/4] HIGHER EFFORT", "Similar to brisk walking or cycling.", "sc-tag-review")


def _predict_all_three(
    X: pd.DataFrame,
    reg_bundle: dict[str, Any],
    clf_bundle: dict[str, Any] | None,
    clu_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run read-only inference across Member 1 (energy), Member 2 (activity), Member 3 (cluster)."""
    reg_cols = list(reg_bundle["feature_columns"])
    energy_preds = reg_bundle["model"].predict(X[reg_cols])
    out: dict[str, Any] = {"energy": energy_preds}

    if clf_bundle is not None:
        clf_cols = list(clf_bundle["feature_columns"])
        clf_model = clf_bundle["model"]
        clf_preds = clf_model.predict(X[clf_cols])
        clf_proba = clf_model.predict_proba(X[clf_cols])
        out["clf_pred"] = clf_preds
        out["clf_conf"] = np.max(clf_proba, axis=1)
        out["clf_proba"] = clf_proba
        out["clf_classes"] = list(clf_model.classes_)

    if clu_bundle is not None:
        clu_cols = list(clu_bundle["feature_columns"])
        X_scaled = clu_bundle["scaler"].transform(X[clu_cols])
        X_pca = clu_bundle["pca"].transform(X_scaled)
        raw_cid = clu_bundle["kmeans"].predict(X_pca)
        remap = clu_bundle.get("cluster_remap", {})
        ord_cid = np.array([int(remap.get(int(c), int(c))) for c in raw_cid], dtype=int)
        centers = clu_bundle["kmeans"].cluster_centers_
        dists = np.linalg.norm(X_pca - centers[raw_cid], axis=1)
        labels_map = clu_bundle["cluster_labels"]
        out["cluster_id"] = ord_cid
        out["cluster_label"] = np.array([labels_map.get(int(c), f"Cluster {int(c)}") for c in ord_cid], dtype=object)
        out["cluster_dist"] = dists
        out["pc1"] = X_pca[:, 0]
        out["pc2"] = X_pca[:, 1]

    return out


def _render_three_outputs(
    preds: dict[str, Any],
    subtitle: str,
    actual_kcal: float | None = None,
    true_act_raw: str | None = None,
    baseline_kcal: float | None = None,
) -> None:
    pred_kcal = float(preds["energy"][0])
    band_label, band_desc, tag_cls = _effort_band(pred_kcal)

    c1, c2, c3 = st.columns(3)
    with c1:
        extra_m1 = (
            f"Measured: <strong>{actual_kcal:.2f} kcal/min</strong> (gap {pred_kcal - actual_kcal:+.2f})"
            if actual_kcal is not None
            else (
                f"vs preset: <strong>{pred_kcal - baseline_kcal:+.2f} kcal/min</strong>"
                if baseline_kcal is not None
                else f"30-min est: <strong>{pred_kcal * 30:.0f} kcal</strong>"
            )
        )
        st.markdown(
            f"""
            <div class="sc-card">
                <span class="sc-tag {tag_cls}">M1 • ENERGY</span>
                <h3>{pred_kcal:.2f} kcal/min</h3>
                <p style="font-size:0.95rem; margin-bottom:0.25rem;"><strong>{band_label}</strong><br>{band_desc}</p>
                <p style="font-size:0.9rem; color:#334155; margin-bottom:0;">{extra_m1}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        if "clf_pred" in preds:
            pg = str(preds["clf_pred"][0])
            conf = float(preds["clf_conf"][0]) * 100.0
            truth_txt = f"Study label: <code>{true_act_raw}</code>" if true_act_raw else "From saved classifier"
            st.markdown(
                f"""
                <div class="sc-card">
                    <span class="sc-tag sc-tag-ok">M2 • ACTIVITY GROUP</span>
                    <h3>{friendly_class_group(pg)}</h3>
                    <p style="font-size:0.95rem; margin-bottom:0.25rem;">Confidence: <strong>{conf:.0f}%</strong></p>
                    <p style="font-size:0.9rem; color:#334155; margin-bottom:0;">{truth_txt}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sc-card">
                    <span class="sc-tag sc-tag-missing">M2 • UNAVAILABLE</span>
                    <p style="margin-bottom:0;">Run <code>python src/classify.py</code>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c3:
        if "cluster_id" in preds:
            cid = int(preds["cluster_id"][0])
            clbl = str(preds["cluster_label"][0])
            dist = float(preds["cluster_dist"][0])
            st.markdown(
                f"""
                <div class="sc-card">
                    <span class="sc-tag sc-tag-sim">M3 • CLUSTER</span>
                    <h3>Cluster {cid}</h3>
                    <p style="font-size:0.95rem; margin-bottom:0.25rem;">{clbl}</p>
                    <p style="font-size:0.9rem; color:#334155; margin-bottom:0;">Distance to center: <strong>{dist:.2f}</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sc-card">
                    <span class="sc-tag sc-tag-missing">M3 • UNAVAILABLE</span>
                    <p style="margin-bottom:0;">Run <code>python src/cluster.py</code>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(f"Live read-only inference across all loaded models for: **{subtitle}**.")

    # Classifier probability bar chart
    if "clf_proba" in preds:
        prob_df = pd.DataFrame({
            "group": [friendly_class_group(c) for c in preds["clf_classes"]],
            "prob": preds["clf_proba"][0] * 100.0,
        }).sort_values("prob", ascending=True)
        fig_p = go.Figure(
            go.Bar(
                y=prob_df["group"],
                x=prob_df["prob"],
                orientation="h",
                marker=dict(color=PALETTE["teal"], line=dict(color=PALETTE["navy"], width=1.1)),
                text=[f"{v:.1f}%" for v in prob_df["prob"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
            )
        )
        fig_p.update_layout(
            title="Member 2 activity probabilities (%)",
            xaxis_title="Model confidence (%)",
            yaxis_title="",
        )
        fig_p.update_xaxes(range=[0, 118])
        style_plotly(fig_p, height=290, legend_horizontal=False)
        st.plotly_chart(fig_p, width="stretch")


def _apply_scale(
    base_row: dict[str, float],
    ankle_var_scale: float,
    wrist_var_scale: float,
    ankle_mag_shift: float,
    wrist_mag_shift: float,
    feature_cols: list[str],
) -> dict[str, float]:
    out = {c: float(base_row[c]) for c in feature_cols}
    for c in feature_cols:
        if c.startswith("f_ankle_"):
            if c.endswith("_std"):
                out[c] = max(0.0, out[c] * ankle_var_scale)
            elif c.endswith("_mag_mean"):
                out[c] = max(0.1, out[c] + ankle_mag_shift)
            elif c.endswith("_mag_max"):
                out[c] = max(out.get("f_ankle_mag_mean", 0.1), out[c] + ankle_mag_shift * 1.5)
        elif c.startswith("f_wrist_"):
            if c.endswith("_std"):
                out[c] = max(0.0, out[c] * wrist_var_scale)
            elif c.endswith("_mag_mean"):
                out[c] = max(0.1, out[c] + wrist_mag_shift)
            elif c.endswith("_mag_max"):
                out[c] = max(out.get("f_wrist_mag_mean", 0.1), out[c] + wrist_mag_shift * 1.5)
    return out


def render(ctx: dict[str, Any]) -> None:
    st.title("Try It — Live Input & All 3 Outputs")
    st.markdown(
        "Give a single input or upload a CSV file to get **live outputs from all three models**: "
        "**Member 1** (energy kcal/min), **Member 2** (activity group + confidence), and "
        "**Member 3** (unsupervised cluster)."
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    reg_bundle = ctx["bundle"]
    clf_bundle = ctx.get("clf_bundle")
    clu_bundle = ctx.get("cluster_bundle")
    feature_cols: list[str] = list(reg_bundle["feature_columns"])
    features_df: pd.DataFrame = ctx["features"].copy()
    test_subjects: list[str] = ctx["test_subjects"]
    test_feat = features_df[features_df["subject_id"].isin(test_subjects)].copy()

    tab_real, tab_custom, tab_csv = st.tabs([
        "1. Real test window",
        "2. Custom sliders (what-if)",
        "3. Upload CSV (batch)",
    ])

    # TAB 1: Real test window
    with tab_real:
        c1, c2 = st.columns(2)
        with c1:
            sel_subj = st.selectbox("Held-out participant", options=test_subjects, key="try_subj")
        subj_df = test_feat[test_feat["subject_id"] == sel_subj].copy()
        avail_acts = sorted(subj_df["activity"].unique().tolist())
        with c2:
            sel_act = st.selectbox(
                "Activity performed (recorded study label)",
                options=avail_acts,
                format_func=friendly_activity,
                key="try_act",
            )
        act_df = subj_df[subj_df["activity"] == sel_act].sort_values("window_start").reset_index(drop=True)
        win_idx = (
            st.slider(f"Select 5-second window (1 to {len(act_df)})", 1, len(act_df), 1, key="try_win_idx") - 1
            if len(act_df) > 1
            else 0
        )
        chosen = act_df.iloc[win_idx]
        X_one = pd.DataFrame([[float(chosen[c]) for c in feature_cols]], columns=feature_cols)
        preds = _predict_all_three(X_one, reg_bundle, clf_bundle, clu_bundle)

        _render_three_outputs(
            preds=preds,
            subtitle=f"{sel_subj} • {friendly_activity(sel_act)} • window {win_idx + 1} of {len(act_df)}",
            actual_kcal=float(chosen["energy_target"]),
            true_act_raw=str(sel_act),
        )

        with st.expander("See the 32 real sensor inputs sent to all 3 models"):
            in_tbl = pd.DataFrame({
                "Plain name": [friendly_feature_name(c) for c in feature_cols],
                "Column name": feature_cols,
                "Input value (g)": [round(float(chosen[c]), 4) for c in feature_cols],
            })
            st.dataframe(in_tbl, width="stretch", hide_index=True)

    # TAB 2: Custom sliders
    with tab_custom:
        st.markdown("Start from a real median activity profile, then adjust ankle/wrist movement.")
        preset_options = [
            a for a in [
                "sittingChair", "standing", "dishwashing", "stakingShelves",
                "vacuumCleaning", "walkingSlow", "walkingNormal", "walkingFast", "cycling",
            ]
            if a in features_df["activity"].unique()
        ]
        sel_preset = st.selectbox(
            "Starting activity preset",
            options=preset_options,
            format_func=friendly_activity,
            index=preset_options.index("walkingNormal") if "walkingNormal" in preset_options else 0,
            key="custom_preset",
        )
        preset_df = features_df[features_df["activity"] == sel_preset]
        base_vals = {c: float(preset_df[c].median()) for c in feature_cols}
        base_X = pd.DataFrame([[base_vals[c] for c in feature_cols]], columns=feature_cols)
        base_kcal = float(reg_bundle["model"].predict(base_X)[0])

        s1, s2 = st.columns(2)
        with s1:
            ankle_var = st.slider("Ankle movement variability (× preset)", 0.1, 2.5, 1.0, 0.1, key="ankle_var")
            ankle_mag = st.slider("Ankle extra peak force (g)", -0.30, 0.80, 0.00, 0.05, key="ankle_mag")
        with s2:
            wrist_var = st.slider("Wrist movement variability (× preset)", 0.1, 2.5, 1.0, 0.1, key="wrist_var")
            wrist_mag = st.slider("Wrist extra peak force (g)", -0.30, 0.80, 0.00, 0.05, key="wrist_mag")

        custom_vals = _apply_scale(base_vals, ankle_var, wrist_var, ankle_mag, wrist_mag, feature_cols)
        with st.expander("Advanced: edit exact values for any of the 32 `f_` sensor features"):
            adv_cols = st.columns(2)
            for idx, col_name in enumerate(feature_cols):
                with adv_cols[idx % 2]:
                    custom_vals[col_name] = st.number_input(
                        col_name, value=round(float(custom_vals[col_name]), 4), format="%.4f", key=f"adv_{sel_preset}_{col_name}"
                    )

        X_custom = pd.DataFrame([[float(custom_vals[c]) for c in feature_cols]], columns=feature_cols)
        preds_c = _predict_all_three(X_custom, reg_bundle, clf_bundle, clu_bundle)

        st.markdown(
            """
            <div class="sc-banner sc-banner-warn">
                <span class="sc-tag sc-tag-sim">[i] WHAT-IF SIMULATION</span>
                Slider inputs are illustrative tests, not real recordings.
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_three_outputs(
            preds=preds_c,
            subtitle=f"Custom input starting from {friendly_activity(sel_preset)}",
            baseline_kcal=base_kcal,
        )

    # TAB 3: Batch CSV upload
    with tab_csv:
        st.markdown(
            "Upload any CSV with the **32 `f_` sensor columns** to get predictions from "
            "**Member 1, Member 2, and Member 3** for every row."
        )
        sample_rows = [gdf.head(2) for _, gdf in test_feat.groupby("activity")]
        sample_df = pd.concat(sample_rows, ignore_index=True)
        template_cols = [c for c in ["subject_id", "window_start", "activity", "energy_target"] + feature_cols if c in sample_df.columns]
        st.download_button(
            label=f"Download sample input CSV ({len(sample_df)} real test windows)",
            data=sample_df[template_cols].to_csv(index=False).encode("utf-8"),
            file_name="seniorcare_sample_input.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload your input CSV file", type=["csv"])
        if uploaded is None:
            st.info("Download the sample CSV above and upload it here to run all 3 models on a batch.")
        else:
            try:
                up_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"[!] Could not read the CSV file: {exc}")
                up_df = None

            if up_df is not None:
                missing_feats = [c for c in feature_cols if c not in up_df.columns]
                if missing_feats:
                    st.error(
                        f"[!] Missing {len(missing_feats)} required feature column(s): "
                        f"{', '.join(missing_feats[:12])}{' ...' if len(missing_feats) > 12 else ''}"
                    )
                elif len(up_df) == 0:
                    st.error("[!] Uploaded CSV has zero rows.")
                else:
                    X_raw = up_df[feature_cols].apply(pd.to_numeric, errors="coerce")
                    valid_mask = X_raw.notna().all(axis=1)
                    if valid_mask.sum() == 0:
                        st.error("[!] No rows contain valid numeric values for all 32 features.")
                    else:
                        if (~valid_mask).sum() > 0:
                            st.warning(f"Skipped {int((~valid_mask).sum())} row(s) with blank or non-numeric values.")
                        res_df = up_df.loc[valid_mask].copy().reset_index(drop=True)
                        X_valid = X_raw.loc[valid_mask].reset_index(drop=True)
                        batch_preds = _predict_all_three(X_valid, reg_bundle, clf_bundle, clu_bundle)

                        res_df["m1_pred_kcal_min"] = batch_preds["energy"]
                        res_df["m1_effort_level"] = [_effort_band(float(p))[0] for p in batch_preds["energy"]]
                        if "clf_pred" in batch_preds:
                            res_df["m2_pred_activity_group"] = batch_preds["clf_pred"]
                            res_df["m2_confidence"] = batch_preds["clf_conf"]
                        if "cluster_id" in batch_preds:
                            res_df["m3_cluster_id"] = batch_preds["cluster_id"]
                            res_df["m3_cluster_label"] = batch_preds["cluster_label"]

                        b1, b2, b3, b4 = st.columns(4)
                        b1.metric("Rows predicted", f"{len(res_df):,}", "all 3 models")
                        b2.metric("Avg energy (M1)", f"{batch_preds['energy'].mean():.2f}", "kcal/min")
                        if "energy_target" in res_df.columns and pd.to_numeric(res_df["energy_target"], errors="coerce").notna().all():
                            yt = pd.to_numeric(res_df["energy_target"]).to_numpy(dtype=float)
                            b3.metric("Energy MAE", f"±{mean_absolute_error(yt, batch_preds['energy']):.2f}", f"R² = {r2_score(yt, batch_preds['energy']):.2f}" if len(yt) > 1 else "")
                        else:
                            b3.metric("Energy range", f"{batch_preds['energy'].min():.1f}–{batch_preds['energy'].max():.1f}", "kcal/min")
                        if "activity" in res_df.columns and clf_bundle is not None and "clf_pred" in batch_preds:
                            amap = clf_bundle.get("activity_to_group", {})
                            true_g = res_df["activity"].map(amap)
                            valid_g = true_g.notna()
                            if valid_g.any():
                                acc = accuracy_score(true_g[valid_g], res_df.loc[valid_g, "m2_pred_activity_group"])
                                b4.metric("M2 accuracy", f"{acc * 100:.1f}%", f"{int(valid_g.sum())} labeled rows")
                            else:
                                b4.metric("M2 top class", str(pd.Series(batch_preds["clf_pred"]).mode().iloc[0]), "")
                        else:
                            b4.metric("M3 clusters", f"{len(set(batch_preds['cluster_id']))}" if "cluster_id" in batch_preds else "—", "present in batch")

                        show_cols = [
                            c for c in [
                                "subject_id", "activity", "energy_target",
                                "m1_pred_kcal_min", "m2_pred_activity_group", "m2_confidence",
                                "m3_cluster_id", "m3_cluster_label",
                            ]
                            if c in res_df.columns
                        ]
                        st.dataframe(res_df[show_cols].round(3), width="stretch", hide_index=True)
                        st.download_button(
                            label="Download all 3 model predictions (CSV)",
                            data=res_df.to_csv(index=False).encode("utf-8"),
                            file_name="seniorcare_all_models_output.csv",
                            mime="text/csv",
                        )

    render_page_footer()
