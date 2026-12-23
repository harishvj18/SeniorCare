"""Model results page: real CV & held-out test metrics for Members 1, 2, and 3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score

from utils.data_loader import get_subject_demo, show_missing_required_box
from utils.styles import (
    PALETTE,
    cluster_style,
    friendly_activity,
    friendly_class_group,
    friendly_feature_name,
    render_page_footer,
    style_plotly,
)

M1_DISPLAY = {
    "mean_baseline": "Mean baseline\n(Dummy)",
    "ridge": "Ridge\n(Linear)",
    "random_forest": "Random Forest\n(Selected)",
}
M2_DISPLAY = {
    "majority_baseline": "Majority\n(Dummy)",
    "logreg": "Logistic Reg.\n(Linear)",
    "random_forest": "Random Forest\n(Selected)",
    "hist_gb": "Hist Grad.\nBoosting",
}


def render(ctx: dict[str, Any]) -> None:
    st.title("Model Results — All 3 Models")
    st.markdown(
        "Read-only results loaded directly from `models/regressor.joblib` (**Member 1**), "
        "`models/classifier.joblib` (**Member 2**), and `models/clusterer.joblib` (**Member 3**). "
        "All three share the exact same **24 train / 7 unseen test** participant split."
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    tab_m1, tab_m2, tab_m3 = st.tabs([
        "Member 1: Energy (Regression)",
        "Member 2: Activity (Classification)",
        "Member 3: Profiles (Clustering)",
    ])

    # ==================================================================
    # MEMBER 1: ENERGY EXPENDITURE REGRESSION
    # ==================================================================
    with tab_m1:
        bundle = ctx["bundle"]
        merged = ctx["merged_test"].copy()
        demo_df = ctx["demographics"]
        best_name = str(bundle["model_name"])
        cv_m1 = bundle["cv_metrics"]
        te_m1 = bundle["test_metrics"]
        stored_mae = float(te_m1[best_name]["test_mae"])
        stored_r2 = float(te_m1[best_name]["test_r2"])
        recalc_mae = float(mean_absolute_error(merged["actual"], merged["predicted"]))
        recalc_r2 = float(r2_score(merged["actual"], merged["predicted"]))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected model", "Random Forest" if best_name == "random_forest" else best_name, "5-fold GroupKFold CV")
        c2.metric("CV OOF MAE", f"{cv_m1[best_name]['cv_oof_mae']:.2f}", "kcal/min (lower better)")
        c3.metric("Test MAE", f"{stored_mae:.2f}", "kcal/min (7 unseen)")
        c4.metric("Test R²", f"{stored_r2:.2f}", "1.00 = exact")

        if abs(recalc_mae - stored_mae) < 1e-4 and abs(recalc_r2 - stored_r2) < 1e-4:
            st.success("[✓] Verified: `outputs/regression.csv` matches `models/regressor.joblib` exactly.")

        order_1 = [k for k in ("mean_baseline", "ridge", "random_forest") if k in cv_m1]
        st.dataframe(
            pd.DataFrame([
                {
                    "Model": k + (" ★ selected" if k == best_name else ""),
                    "CV OOF MAE": round(cv_m1[k]["cv_oof_mae"], 4),
                    "CV Fold MAE (±std)": f"{cv_m1[k]['cv_fold_mae_mean']:.3f} ± {cv_m1[k]['cv_fold_mae_std']:.3f}",
                    "CV OOF R²": round(cv_m1[k]["cv_oof_r2"], 4),
                    "Test MAE (kcal/min)": round(te_m1[k]["test_mae"], 4),
                    "Test R²": round(te_m1[k]["test_r2"], 4),
                }
                for k in order_1
            ]),
            width="stretch", hide_index=True,
        )

        col1, col2 = st.columns(2)
        labels1 = [M1_DISPLAY.get(k, k) for k in order_1]
        with col1:
            fig_mae = go.Figure()
            fig_mae.add_trace(go.Bar(
                x=labels1, y=[cv_m1[k]["cv_oof_mae"] for k in order_1],
                name="CV OOF MAE", marker=dict(color=PALETTE["brand"], line=dict(color=PALETTE["navy"], width=1.2)),
                error_y=dict(type="data", array=[cv_m1[k]["cv_fold_mae_std"] for k in order_1], visible=True, color=PALETTE["navy"]),
                text=[f"{cv_m1[k]['cv_oof_mae']:.2f}" for k in order_1], textposition="outside",
            ))
            fig_mae.add_trace(go.Bar(
                x=labels1, y=[te_m1[k]["test_mae"] for k in order_1],
                name="Test MAE", marker=dict(color=PALETTE["amber"], pattern=dict(shape="/", solidity=0.35), line=dict(color=PALETTE["navy"], width=1.2)),
                text=[f"{te_m1[k]['test_mae']:.2f}" for k in order_1], textposition="outside",
            ))
            fig_mae.update_layout(title="Error — MAE (lower is better)", yaxis_title="kcal/min", barmode="group")
            fig_mae.update_yaxes(range=[0, 2.75])
            style_plotly(fig_mae, height=390, legend_horizontal=True)
            st.plotly_chart(fig_mae, width="stretch")

        with col2:
            fig_r2 = go.Figure()
            fig_r2.add_hline(y=0, line_color=PALETTE["navy"], line_width=1.4)
            fig_r2.add_trace(go.Bar(
                x=labels1, y=[cv_m1[k]["cv_oof_r2"] for k in order_1],
                name="CV OOF R²", marker=dict(color=PALETTE["teal"], line=dict(color=PALETTE["navy"], width=1.2)),
                error_y=dict(type="data", array=[cv_m1[k]["cv_fold_r2_std"] for k in order_1], visible=True, color=PALETTE["navy"]),
                text=[f"{cv_m1[k]['cv_oof_r2']:.2f}" for k in order_1], textposition="outside",
            ))
            fig_r2.add_trace(go.Bar(
                x=labels1, y=[te_m1[k]["test_r2"] for k in order_1],
                name="Test R²", marker=dict(color=PALETTE["purple"], pattern=dict(shape="\\", solidity=0.35), line=dict(color=PALETTE["navy"], width=1.2)),
                text=[f"{te_m1[k]['test_r2']:.2f}" for k in order_1], textposition="outside",
            ))
            fig_r2.update_layout(title="Fit — R² (higher is better)", yaxis_title="R² score", barmode="group")
            fig_r2.update_yaxes(range=[-0.16, 0.96])
            style_plotly(fig_r2, height=390, legend_horizontal=True)
            st.plotly_chart(fig_r2, width="stretch")

        st.markdown("### Top 10 sensor signals used by Random Forest (M1)")
        if hasattr(bundle["model"], "feature_importances_"):
            imp_df = pd.DataFrame({
                "feature": bundle["feature_columns"],
                "friendly": [friendly_feature_name(c) for c in bundle["feature_columns"]],
                "importance": bundle["model"].feature_importances_,
            }).sort_values("importance", ascending=False).head(10).sort_values("importance", ascending=True)
            fig_imp = go.Figure(go.Bar(
                y=imp_df["friendly"], x=imp_df["importance"] * 100, orientation="h",
                marker=dict(color=PALETTE["purple"], line=dict(color=PALETTE["navy"], width=1)),
                text=[f"{v*100:.1f}%" for v in imp_df["importance"]], textposition="outside",
            ))
            fig_imp.update_layout(title="Feature importance (%)", xaxis_title="Relative share (%)", yaxis_title="")
            fig_imp.update_xaxes(range=[0, max(float(imp_df["importance"].max() * 100) * 1.25, 10)])
            style_plotly(fig_imp, height=400, legend_horizontal=False)
            st.plotly_chart(fig_imp, width="stretch")

        st.markdown("### Error by participant (M1)")
        ps_rows = []
        for sid, g in merged.groupby("subject_id"):
            demo = get_subject_demo(demo_df, sid)
            ps_rows.append({
                "Participant": sid,
                "Age": f"{float(demo['age']):.1f}" if demo and pd.notna(demo.get("age")) else "—",
                "Windows": int(len(g)),
                "Actual mean": round(float(g["actual"].mean()), 2),
                "Pred mean": round(float(g["predicted"].mean()), 2),
                "Bias": round(float((g["predicted"] - g["actual"]).mean()), 2),
                "MAE (kcal/min)": round(float(g["abs_error"].mean()), 2),
            })
        st.dataframe(pd.DataFrame(ps_rows), width="stretch", hide_index=True)

    # ==================================================================
    # MEMBER 2: ACTIVITY GROUP CLASSIFICATION
    # ==================================================================
    with tab_m2:
        clf_bundle = ctx.get("clf_bundle")
        clf_preds = ctx.get("clf_preds")
        if clf_bundle is None or clf_preds is None:
            st.markdown(
                """
                <div class="sc-banner sc-banner-missing">
                    <span class="sc-tag sc-tag-missing">[—] NOT FOUND</span>
                    Run <code>python src/classify.py</code> to generate Member 2 outputs.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            best_clf = str(clf_bundle["model_name"])
            cv_m2 = clf_bundle["cv_metrics"]
            te_m2 = clf_bundle["test_metrics"]
            classes = list(clf_bundle["class_names"])
            cls_friendly = [friendly_class_group(c) for c in classes]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Selected model", "Random Forest" if best_clf == "random_forest" else best_clf, "by CV Macro F1")
            k2.metric("CV Macro F1", f"{cv_m2[best_clf]['cv_oof_macro_f1']:.3f}", "5-fold GroupKFold")
            k3.metric("Test Macro F1", f"{te_m2[best_clf]['test_macro_f1']:.3f}", "7 unseen adults")
            k4.metric("Test Accuracy", f"{te_m2[best_clf]['test_accuracy']*100:.1f}%", f"{len(clf_preds):,} windows")

            st.caption("Excluded `syncJumping` (78 study-marker windows). No energy or heart-rate columns are used as inputs.")

            order_2 = [k for k in ("majority_baseline", "logreg", "random_forest", "hist_gb") if k in cv_m2]
            st.dataframe(
                pd.DataFrame([
                    {
                        "Model": k + (" ★ selected" if k == best_clf else ""),
                        "CV Macro F1": round(cv_m2[k]["cv_oof_macro_f1"], 4),
                        "CV Acc": f"{cv_m2[k]['cv_oof_accuracy']*100:.1f}%",
                        "Test Macro F1": round(te_m2[k]["test_macro_f1"], 4),
                        "Test Weighted F1": round(te_m2[k]["test_weighted_f1"], 4),
                        "Test Acc": f"{te_m2[k]['test_accuracy']*100:.1f}%",
                    }
                    for k in order_2
                ]),
                width="stretch", hide_index=True,
            )

            labels2 = [M2_DISPLAY.get(k, k) for k in order_2]
            fig_m2 = go.Figure()
            fig_m2.add_trace(go.Bar(
                x=labels2, y=[cv_m2[k]["cv_oof_macro_f1"] for k in order_2],
                name="CV Macro F1 (train folds)",
                marker=dict(color=PALETTE["brand"], line=dict(color=PALETTE["navy"], width=1.2)),
                error_y=dict(type="data", array=[cv_m2[k]["cv_fold_f1_std"] for k in order_2], visible=True, color=PALETTE["navy"]),
                text=[f"{cv_m2[k]['cv_oof_macro_f1']:.2f}" for k in order_2], textposition="outside",
            ))
            fig_m2.add_trace(go.Bar(
                x=labels2, y=[te_m2[k]["test_macro_f1"] for k in order_2],
                name="Test Macro F1 (7 unseen)",
                marker=dict(color=PALETTE["teal"], pattern=dict(shape="/", solidity=0.35), line=dict(color=PALETTE["navy"], width=1.2)),
                text=[f"{te_m2[k]['test_macro_f1']:.2f}" for k in order_2], textposition="outside",
            ))
            fig_m2.update_layout(title="Activity classifier comparison — Macro F1 (higher is better)", yaxis_title="Macro F1", barmode="group")
            fig_m2.update_yaxes(range=[0, 1.05])
            style_plotly(fig_m2, height=400, legend_horizontal=True)
            st.plotly_chart(fig_m2, width="stretch")

            # Confusion matrix with numbers inside every cell (readable even in grayscale!)
            cm = np.array(clf_bundle["confusion_matrix"])
            st.markdown("### Held-out confusion matrix (counts of 5s windows)")
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm, x=cls_friendly, y=cls_friendly,
                    colorscale=[[0, "#F8FAFC"], [0.4, "#93C5FD"], [1, "#0B4F6C"]],
                    text=cm, texttemplate="%{text}",
                    textfont=dict(size=14, color=PALETTE["navy"]),
                    hovertemplate="True: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Windows: %{z}<extra></extra>",
                )
            )
            fig_cm.update_layout(
                title=f"Confusion matrix — {best_clf} (7 unseen participants)",
                xaxis_title="Predicted activity group",
                yaxis_title="Recorded study group",
                yaxis=dict(autorange="reversed"),
            )
            style_plotly(fig_cm, height=470, legend_horizontal=False)
            st.plotly_chart(fig_cm, width="stretch")

            # Per-class metrics + Per-subject accuracy
            rep = clf_bundle.get("per_class_report", {})
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("### Per-activity metrics")
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Activity group": friendly_class_group(c),
                            "Precision": round(rep[c]["precision"], 2),
                            "Recall": round(rep[c]["recall"], 2),
                            "F1 score": round(rep[c]["f1-score"], 2),
                            "Test windows": int(rep[c]["support"]),
                        }
                        for c in classes if c in rep
                    ]),
                    width="stretch", hide_index=True,
                )
                st.caption("Notice `standing` (145 test windows) is hardest to separate from `sitting` and `household`.")
            with c_right:
                st.markdown("### Per-participant test accuracy")
                ps_c = clf_preds.groupby("subject_id", as_index=False).agg(
                    Windows=("correct", "size"),
                    Accuracy=("correct", lambda s: round(float(s.mean()) * 100, 1)),
                    Avg_conf=("confidence", lambda s: round(float(s.mean()) * 100, 1)),
                )
                ps_c.columns = ["Participant", "Windows", "Accuracy (%)", "Avg confidence (%)"]
                st.dataframe(ps_c, width="stretch", hide_index=True)

    # ==================================================================
    # MEMBER 3: UNSUPERVISED ACTIVITY CLUSTERING
    # ==================================================================
    with tab_m3:
        clu_bundle = ctx.get("cluster_bundle")
        clusters_df = ctx.get("clusters")
        if clu_bundle is None or clusters_df is None:
            st.markdown(
                """
                <div class="sc-banner sc-banner-missing">
                    <span class="sc-tag sc-tag-missing">[—] NOT FOUND</span>
                    Run <code>python src/cluster.py</code> to generate Member 3 outputs.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            best_k = int(clu_bundle["best_k"])
            k_scores = clu_bundle["k_scores"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Selected clusters (k)", f"{best_k}", "highest train silhouette")
            m2.metric("Train silhouette", f"{clu_bundle['train_silhouette']:.3f}", "24 training adults")
            m3.metric("Test silhouette", f"{clu_bundle['test_silhouette']:.3f}", "7 unseen adults")
            m4.metric("PCA components", f"{clu_bundle['pca_n_components']}", f"{clu_bundle['pca_total_variance']*100:.1f}% variance")

            st.caption("Unsupervised: **neither activity labels nor energy_target** were used during scaling, PCA, or K-Means fitting.")

            col_k, col_pca = st.columns([1, 1.25])
            with col_k:
                ks = sorted(int(k) for k in k_scores.keys())
                sils = [float(k_scores[k]) for k in ks]
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(
                    x=ks, y=sils, mode="lines+markers+text",
                    name="Train silhouette",
                    line=dict(color=PALETTE["brand"], width=2.6),
                    marker=dict(
                        size=[15 if k == best_k else 9 for k in ks],
                        symbol=["star" if k == best_k else "circle" for k in ks],
                        color=[PALETTE["crimson"] if k == best_k else PALETTE["brand"] for k in ks],
                        line=dict(color=PALETTE["navy"], width=1.2),
                    ),
                    text=[f"{v:.3f}" for v in sils], textposition="top center",
                    hovertemplate="k = %{x}<br>Silhouette: %{y:.4f}<extra></extra>",
                ))
                fig_k.update_layout(
                    title="Choosing number of clusters (k = 2 to 8)",
                    xaxis_title="Number of clusters (k)",
                    yaxis_title="Training Silhouette Score",
                    xaxis=dict(tickmode="linear", dtick=1),
                )
                fig_k.update_yaxes(range=[min(sils) - 0.04, max(sils) + 0.05])
                style_plotly(fig_k, height=400, legend_horizontal=False)
                st.plotly_chart(fig_k, width="stretch")

            with col_pca:
                te_clu = clusters_df[clusters_df["split"] == "test"].copy()
                te_clu["cluster_id"] = te_clu["cluster_id"].astype(int)
                fig_p = go.Figure()
                for cid, gdf in te_clu.groupby("cluster_id"):
                    st_c = cluster_style(int(cid))
                    lbl = clu_bundle["cluster_labels"].get(int(cid), f"Cluster {cid}")
                    fig_p.add_trace(go.Scatter(
                        x=gdf["pc1"], y=gdf["pc2"], mode="markers", name=lbl,
                        marker=dict(color=st_c["color"], symbol=st_c["symbol"], size=7, opacity=0.72, line=dict(color=PALETTE["navy"], width=0.4)),
                        customdata=gdf[["subject_id", "activity"]],
                        hovertemplate="<b>%{customdata[0]}</b> — <code>%{customdata[1]}</code><br>PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>",
                    ))
                fig_p.update_layout(
                    title="Held-out test windows mapped by cluster (2D PCA)",
                    xaxis_title="PC1", yaxis_title="PC2",
                )
                style_plotly(fig_p, height=400, legend_horizontal=True)
                st.plotly_chart(fig_p, width="stretch")

            # Post-hoc profiles & activity breakdown
            st.markdown("### Post-hoc cluster profiles (training windows)")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Cluster": f"Cluster {p['cluster_id']}",
                        "Plain summary": p["label"],
                        "Train windows": p["train_windows"],
                        "Avg energy (kcal/min)": p["mean_energy_kcal_min"],
                        "Top activities": ", ".join(p["top_activities"]),
                    }
                    for p in clu_bundle["cluster_profiles"]
                ]),
                width="stretch", hide_index=True,
            )

            # Activity-by-cluster heatmap on held-out test set
            te_clu["friendly"] = te_clu["activity"].map(friendly_activity)
            ct = pd.crosstab(te_clu["friendly"], te_clu["cluster_id"], normalize="index") * 100.0
            ct.columns = [f"Cluster {c}" for c in ct.columns]
            fig_hm = go.Figure(
                go.Heatmap(
                    z=ct.to_numpy(), x=list(ct.columns), y=list(ct.index),
                    colorscale=[[0, "#F8FAFC"], [0.5, "#FCD34D"], [1, "#0B4F6C"]],
                    text=np.round(ct.to_numpy(), 0).astype(int),
                    texttemplate="%{text}%",
                    textfont=dict(size=12, color=PALETTE["navy"]),
                    hovertemplate="<b>%{y}</b> → %{x}: %{z:.1f}%<extra></extra>",
                )
            )
            fig_hm.update_layout(
                title="How each test activity falls into the unsupervised clusters (%)",
                xaxis_title="Assigned cluster", yaxis_title="",
            )
            style_plotly(fig_hm, height=540, legend_horizontal=False)
            st.plotly_chart(fig_hm, width="stretch")

    render_page_footer()
