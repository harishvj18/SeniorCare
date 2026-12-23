"""Participant page: timeline (study vs M2 predicted), energy (M1), and clusters (M3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import get_subject_demo, show_missing_required_box
from utils.styles import (
    GROUP_STYLE,
    PALETTE,
    activity_group,
    cluster_style,
    friendly_activity,
    friendly_class_group,
    friendly_gender,
    render_page_footer,
    style_plotly,
)


def _insert_segment_breaks(df: pd.DataFrame, x_col: str, y_col: str) -> tuple[list[float | None], list[float | None]]:
    xs: list[float | None] = []
    ys: list[float | None] = []
    prev_seg = None
    for _, r in df.iterrows():
        seg = r["segment_id"]
        if prev_seg is not None and seg != prev_seg:
            xs.append(None)
            ys.append(None)
        xs.append(float(r[x_col]))
        ys.append(float(r[y_col]))
        prev_seg = seg
    return xs, ys


def _build_activity_blocks(sub: pd.DataFrame) -> pd.DataFrame:
    df = sub.sort_values("window_start").reset_index(drop=True)
    changed = (df["activity"] != df["activity"].shift(1)) | (df["segment_id"] != df["segment_id"].shift(1))
    df["block_id"] = changed.cumsum()
    agg_spec: dict[str, tuple[str, Any]] = {
        "segment_id": ("segment_id", "first"),
        "activity": ("activity", "first"),
        "start_min": ("record_min", "min"),
        "end_min": ("record_min", lambda s: float(s.max()) + 5.0 / 60.0),
        "windows": ("actual", "size"),
        "measured_avg": ("actual", "mean"),
        "predicted_avg": ("predicted", "mean"),
        "mae": ("abs_error", "mean"),
    }
    if "correct" in df.columns:
        agg_spec["clf_acc"] = ("correct", "mean")
    if "predicted_group" in df.columns:
        agg_spec["top_pred_group"] = ("predicted_group", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else "—")
    blocks = df.groupby("block_id", as_index=False).agg(**agg_spec)
    blocks["duration_min"] = blocks["windows"] * 5.0 / 60.0
    blocks["activity_friendly"] = blocks["activity"].map(friendly_activity)
    blocks["group"] = blocks["activity"].map(activity_group)
    return blocks


def render(ctx: dict[str, Any]) -> None:
    st.title("Participant View")
    st.markdown(
        "Choose one held-out test participant to view their **activity timeline & classifier match (Member 2)**, "
        "**measured vs predicted energy (Member 1)**, and **activity clusters (Member 3)**."
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    merged = ctx["merged_test"]
    test_subjects = ctx["test_subjects"]
    demo_df = ctx["demographics"]
    clusters_df = ctx.get("clusters")
    cluster_bundle = ctx.get("cluster_bundle")

    options_map: dict[str, str] = {}
    for sid in test_subjects:
        sub_tmp = merged[merged["subject_id"] == sid]
        dur = len(sub_tmp) * 5.0 / 60.0
        demo = get_subject_demo(demo_df, sid)
        if demo and pd.notna(demo.get("age")) and pd.notna(demo.get("gender")):
            options_map[sid] = f"{sid} — {friendly_gender(demo['gender'])}, {float(demo['age']):.1f} yrs ({dur:.0f} min)"
        else:
            options_map[sid] = f"{sid} — ({dur:.0f} min recorded)"

    selected_id = st.selectbox(
        "Select a held-out test participant",
        options=test_subjects,
        format_func=lambda s: options_map[s],
    )

    sub = merged[merged["subject_id"] == selected_id].sort_values("window_start").copy()
    sub["activity_friendly"] = sub["activity"].map(friendly_activity)
    sub["group"] = sub["activity"].map(activity_group)
    blocks = _build_activity_blocks(sub)
    demo = get_subject_demo(demo_df, selected_id)

    has_outdoor = bool(sub["activity"].isin(["walkingSlow", "walkingNormal", "walkingFast", "cycling"]).any())
    protocol_txt = "Indoor + outdoor" if has_outdoor else "Indoor only"
    bias = float((sub["predicted"] - sub["actual"]).mean())
    bias_word = "higher" if bias > 0.05 else ("lower" if bias < -0.05 else "about the same")

    clf_valid = sub["correct"].dropna() if "correct" in sub.columns else pd.Series(dtype=float)
    clf_acc_txt = f"{clf_valid.mean() * 100:.1f}%" if len(clf_valid) else "—"
    clf_sub_txt = f"{int(clf_valid.sum())}/{len(clf_valid)} matched" if len(clf_valid) else "M2 not loaded"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recording length", f"{len(sub) * 5 / 60:.1f} min", protocol_txt)
    c2.metric("Measured avg energy", f"{sub['actual'].mean():.2f}", "kcal/min (actual)")
    c3.metric("Energy error (M1 MAE)", f"±{sub['abs_error'].mean():.2f}", f"{bias:+.2f} kcal/min bias")
    c4.metric("Activity accuracy (M2)", clf_acc_txt, clf_sub_txt)

    age_note = ""
    if demo and pd.notna(demo.get("age")):
        age_val = float(demo["age"])
        wt_txt = f", {float(demo['weight']):.1f} kg" if pd.notna(demo.get("weight")) else ""
        ht_txt = f", {float(demo['height']):.0f} cm" if pd.notna(demo.get("height")) else ""
        bmi_txt = f", BMI {float(demo['bmi']):.1f}" if pd.notna(demo.get("bmi")) else ""
        age_note = f"Age <strong>{age_val:.1f}</strong> ({friendly_gender(demo['gender'])}{wt_txt}{ht_txt}{bmi_txt}). "
        if age_val >= 80:
            age_note += "<em>Oldest participant in GOTOV — errors may be larger than average.</em> "

    peak_act = sub.groupby("activity_friendly")["actual"].mean().idxmax()
    peak_val = sub.groupby("activity_friendly")["actual"].mean().max()

    st.markdown(
        f"""
        <div class="sc-banner">
            <strong>[i] Plain-language summary for {selected_id}:</strong>
            {age_note}Highest-effort recorded task: <strong>{peak_act}</strong> ({peak_val:.2f} kcal/min measured avg).
            Energy predictions were <strong>{bias_word}</strong> than measured ({bias:+.2f} kcal/min).
            {f"Member 2 activity classifier matched the recorded activity group <strong>{clf_acc_txt}</strong> of the time." if len(clf_valid) else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Activity Timeline (+ M2 comparison)
    st.markdown("## 1. Activity timeline & Member 2 classifier check")
    timeline_mode = "Recorded study labels"
    if "predicted_group" in sub.columns and sub["predicted_group"].notna().any():
        timeline_mode = st.radio(
            "Timeline view",
            options=["Recorded study labels", "Member 2 predicted activity groups"],
            horizontal=True,
        )

    if timeline_mode == "Recorded study labels":
        fig_tl = go.Figure()
        for grp, gdf in blocks.groupby("group"):
            st_cfg = GROUP_STYLE.get(grp, {"color": PALETTE["brand"], "pattern": ""})
            fig_tl.add_trace(
                go.Bar(
                    base=gdf["start_min"],
                    x=gdf["duration_min"],
                    y=gdf["group"],
                    orientation="h",
                    name=grp,
                    marker=dict(
                        color=st_cfg["color"],
                        pattern=dict(shape=st_cfg["pattern"], solidity=0.35),
                        line=dict(color=PALETTE["navy"], width=1.2),
                    ),
                    text=[
                        f"{act} ({dur:.1f}m)" if dur >= 3.2 else ""
                        for act, dur in zip(gdf["activity_friendly"], gdf["duration_min"])
                    ],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#FFFFFF"),
                    customdata=gdf[["activity_friendly", "activity", "duration_min", "measured_avg", "predicted_avg", "segment_id"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (<code>%{customdata[1]}</code>)<br>"
                        "Segment: %{customdata[5]} | Duration: %{customdata[2]:.1f} min<br>"
                        "Measured: %{customdata[3]:.2f} | Predicted: %{customdata[4]:.2f} kcal/min<extra></extra>"
                    ),
                )
            )
        group_order = [g for g in ["Study marker", "Higher effort", "Walking", "Household", "Standing / Light", "Rest"] if g in blocks["group"].values]
        fig_tl.update_layout(
            title=f"Chronological study activity blocks — {selected_id}",
            xaxis_title="Elapsed recording time (minutes, gaps collapsed)",
            yaxis_title="",
            barmode="overlay",
            yaxis=dict(categoryorder="array", categoryarray=group_order),
        )
        style_plotly(fig_tl, height=390, legend_horizontal=True)
        st.plotly_chart(fig_tl, width="stretch")
    else:
        ps = sub.dropna(subset=["predicted_group"]).copy()
        ps["true_lbl"] = ps["true_group"].map(friendly_class_group)
        ps["pred_lbl"] = ps["predicted_group"].map(friendly_class_group)
        fig_m2 = go.Figure()
        for ok_val, name_lbl, color, sym in [
            (1, "[✓] Classifier matched study label", PALETTE["teal"], "circle"),
            (0, "[!] Classifier differed", PALETTE["crimson"], "x"),
        ]:
            part = ps[ps["correct"] == ok_val]
            if part.empty:
                continue
            fig_m2.add_trace(
                go.Scatter(
                    x=part["record_min"],
                    y=part["pred_lbl"],
                    mode="markers",
                    name=name_lbl,
                    marker=dict(color=color, symbol=sym, size=9, line=dict(color=PALETTE["navy"], width=0.6)),
                    customdata=part[["true_lbl", "confidence"]],
                    hovertemplate=(
                        "Time: %{x:.1f} min<br>"
                        "Predicted: %{y}<br>"
                        "Study label: %{customdata[0]}<br>"
                        "Confidence: %{customdata[1]:.0%}<extra></extra>"
                    ),
                )
            )
        cls_order = ["Lying down", "Sitting", "Standing still", "Household chores", "Walking", "Exercise / cycling / stairs"]
        fig_m2.update_layout(
            title=f"Member 2 predicted activity groups over time — {selected_id} ({clf_acc_txt} match)",
            xaxis_title="Elapsed recording time (minutes)",
            yaxis_title="",
            yaxis=dict(categoryorder="array", categoryarray=cls_order),
        )
        style_plotly(fig_m2, height=400, legend_horizontal=True)
        st.plotly_chart(fig_m2, width="stretch")
        st.caption("`syncJumping` windows are excluded from Member 2 classification.")

    # 2. Predicted vs Measured Energy (Member 1)
    st.markdown("## 2. Predicted vs measured energy expenditure (Member 1)")
    tab_time, tab_scatter, tab_table = st.tabs(["Over time", "Predicted vs Measured plot", "Block summary table"])

    with tab_time:
        tx, ty_act = _insert_segment_breaks(sub, "record_min", "actual")
        _, ty_pred = _insert_segment_breaks(sub, "record_min", "predicted")
        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=tx, y=ty_act, mode="lines", name="Measured energy (actual)",
                line=dict(color=PALETTE["navy"], width=2.8, dash="solid"),
                hovertemplate="Time: %{x:.1f} min<br>Measured: %{y:.2f} kcal/min<extra></extra>",
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=tx, y=ty_pred, mode="lines+markers", name="Predicted energy (predicted)",
                line=dict(color=PALETTE["amber"], width=2.3, dash="dash"),
                marker=dict(symbol="circle-open", size=4, color=PALETTE["amber"]),
                hovertemplate="Time: %{x:.1f} min<br>Predicted: %{y:.2f} kcal/min<extra></extra>",
            )
        )
        fig_ts.update_layout(
            title=f"Energy expenditure over time — {selected_id} (kcal/min)",
            xaxis_title="Elapsed recording time (minutes; line breaks at pauses)",
            yaxis_title="Energy expenditure (kcal/min)",
        )
        style_plotly(fig_ts, height=420, legend_horizontal=True)
        st.plotly_chart(fig_ts, width="stretch")

    with tab_scatter:
        max_val = float(max(sub["actual"].max(), sub["predicted"].max())) * 1.08
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(
                x=[0, max_val], y=[0, max_val], mode="lines",
                name="Perfect match line (y = x)",
                line=dict(color=PALETTE["navy"], width=2, dash="dash"), hoverinfo="skip",
            )
        )
        for grp, gdf in sub.groupby("group"):
            st_cfg = GROUP_STYLE.get(grp, {"color": PALETTE["brand"], "symbol": "circle"})
            fig_sc.add_trace(
                go.Scatter(
                    x=gdf["actual"], y=gdf["predicted"], mode="markers", name=grp,
                    marker=dict(color=st_cfg["color"], symbol=st_cfg["symbol"], size=8, opacity=0.82, line=dict(color=PALETTE["navy"], width=0.6)),
                    customdata=gdf[["activity_friendly", "abs_error"]],
                    hovertemplate="<b>%{customdata[0]}</b><br>Measured: %{x:.2f}<br>Predicted: %{y:.2f}<br>Abs err: %{customdata[1]:.2f}<extra></extra>",
                )
            )
        fig_sc.update_layout(
            title=f"Predicted vs measured energy — {selected_id}",
            xaxis_title="Measured energy (actual, kcal/min)",
            yaxis_title="Predicted energy (predicted, kcal/min)",
        )
        fig_sc.update_xaxes(range=[0, max_val])
        fig_sc.update_yaxes(range=[0, max_val])
        style_plotly(fig_sc, height=450, legend_horizontal=True)
        st.plotly_chart(fig_sc, width="stretch")

    with tab_table:
        cols_keep = ["block_id", "segment_id", "activity_friendly", "activity", "duration_min", "windows", "measured_avg", "predicted_avg", "mae"]
        col_names = ["Block #", "Segment", "Activity (plain)", "Raw label", "Duration (min)", "5s windows", "Measured avg", "Predicted avg", "MAE"]
        if "clf_acc" in blocks.columns:
            cols_keep.append("clf_acc")
            col_names.append("M2 match %")
        bt = blocks[cols_keep].copy()
        bt.columns = col_names
        for c in ("Duration (min)", "Measured avg", "Predicted avg", "MAE"):
            bt[c] = bt[c].round(2)
        if "M2 match %" in bt.columns:
            bt["M2 match %"] = (bt["M2 match %"] * 100).round(0)
        st.dataframe(bt, width="stretch", hide_index=True)

        dl_cols = [c for c in ["subject_id", "window_start", "activity", "actual", "predicted", "error", "abs_error", "predicted_group", "confidence", "cluster_id", "cluster_label"] if c in sub.columns]
        st.download_button(
            label=f"Download {selected_id} full window outputs (CSV)",
            data=sub[dl_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_id}_seniorcare_outputs.csv",
            mime="text/csv",
        )

    # 3. Activity Clusters (Member 3 — REAL!)
    st.markdown("## 3. Activity clusters (Member 3 — unsupervised)")
    if not (status.clusterer_ok and status.clusters_ok and clusters_df is not None and cluster_bundle is not None):
        st.markdown(
            """
            <div class="sc-banner sc-banner-missing" role="status">
                <span class="sc-tag sc-tag-missing">[—] NOT AVAILABLE</span>
                <p style="margin-bottom:0;">Run <code>python src/cluster.py</code> to generate
                <code>models/clusterer.joblib</code> and <code>outputs/clusters.csv</code>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        sub_clu = sub.dropna(subset=["cluster_id"]).copy()
        sub_clu["cluster_id"] = sub_clu["cluster_id"].astype(int)
        all_test_clu = clusters_df[clusters_df["split"] == "test"].copy()
        all_test_clu["cluster_id"] = all_test_clu["cluster_id"].astype(int)

        st.caption(
            f"Clusters were discovered **without using activity labels or energy** "
            f"(StandardScaler → PCA {cluster_bundle['pca_n_components']} components, "
            f"{cluster_bundle['pca_total_variance']*100:.1f}% variance → K-Means k={cluster_bundle['best_k']}, "
            f"test silhouette {cluster_bundle['test_silhouette']:.3f})."
        )

        # Share bar chart for this participant
        c_counts = (
            sub_clu.groupby(["cluster_id", "cluster_label"], as_index=False)
            .size()
            .rename(columns={"size": "windows"})
        )
        c_counts["minutes"] = c_counts["windows"] * 5.0 / 60.0
        c_counts["pct"] = c_counts["minutes"] / c_counts["minutes"].sum() * 100.0

        col_c1, col_c2 = st.columns([1, 1.35])
        with col_c1:
            fig_cs = go.Figure()
            for _, r in c_counts.iterrows():
                st_c = cluster_style(int(r["cluster_id"]))
                fig_cs.add_trace(
                    go.Bar(
                        x=[f"Cluster {int(r['cluster_id'])}"],
                        y=[r["pct"]],
                        name=r["cluster_label"],
                        marker=dict(
                            color=st_c["color"],
                            pattern=dict(shape=st_c["pattern"], solidity=0.35),
                            line=dict(color=PALETTE["navy"], width=1.4),
                        ),
                        text=[f"{r['pct']:.1f}%<br>({r['minutes']:.1f} min)"],
                        textposition="outside",
                        textfont=dict(size=13, color=PALETTE["navy"]),
                        hovertemplate=f"<b>{r['cluster_label']}</b><br>%{{y:.1f}}% ({r['minutes']:.1f} min)<extra></extra>",
                    )
                )
            fig_cs.update_layout(
                title=f"Time in each cluster — {selected_id}",
                yaxis_title="Share of recording (%)",
                xaxis_title="",
                showlegend=False,
            )
            fig_cs.update_yaxes(range=[0, max(float(c_counts["pct"].max()) * 1.3, 40)])
            style_plotly(fig_cs, height=400, legend_horizontal=False)
            st.plotly_chart(fig_cs, width="stretch")

            for prof in cluster_bundle["cluster_profiles"]:
                st.markdown(
                    f"""
                    <div class="sc-card" style="padding:0.75rem 0.95rem;">
                        <strong>{prof['label']}</strong><br>
                        <span style="font-size:0.93rem;">
                        Avg energy: <strong>{prof['mean_energy_kcal_min']} kcal/min</strong> •
                        Top tasks: {', '.join(prof['top_activities'])}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_c2:
            fig_pca = go.Figure()
            # Background: other test participants in light neutral gray
            others = all_test_clu[all_test_clu["subject_id"] != selected_id]
            fig_pca.add_trace(
                go.Scatter(
                    x=others["pc1"], y=others["pc2"], mode="markers",
                    name="Other test adults",
                    marker=dict(color="#CBD5E1", size=5, symbol="circle", opacity=0.45),
                    hoverinfo="skip",
                )
            )
            for cid, gdf in sub_clu.groupby("cluster_id"):
                st_c = cluster_style(int(cid))
                lbl = cluster_bundle["cluster_labels"].get(int(cid), f"Cluster {cid}")
                fig_pca.add_trace(
                    go.Scatter(
                        x=gdf["pc1"], y=gdf["pc2"], mode="markers",
                        name=f"{selected_id} — {lbl}",
                        marker=dict(
                            color=st_c["color"], symbol=st_c["symbol"], size=8,
                            opacity=0.88, line=dict(color=PALETTE["navy"], width=0.6),
                        ),
                        customdata=gdf[["activity_friendly", "actual"]],
                        hovertemplate="<b>%{customdata[0]}</b><br>Measured: %{customdata[1]:.2f} kcal/min<br>PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>",
                    )
                )
            fig_pca.update_layout(
                title=f"Where {selected_id} sits in the movement cluster map (2D PCA)",
                xaxis_title="Movement pattern axis 1 (PC1)",
                yaxis_title="Movement pattern axis 2 (PC2)",
            )
            style_plotly(fig_pca, height=490, legend_horizontal=True)
            st.plotly_chart(fig_pca, width="stretch")

    render_page_footer()
