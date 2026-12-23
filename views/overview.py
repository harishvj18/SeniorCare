"""Overview page: 7 held-out test participants, time per activity, and energy expenditure."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import get_subject_demo, show_missing_required_box
from utils.styles import (
    GROUP_STYLE,
    PALETTE,
    activity_group,
    friendly_activity,
    friendly_gender,
    render_page_footer,
    style_plotly,
)


def render(ctx: dict[str, Any]) -> None:
    st.title("Test Participants & Activity Overview")
    st.markdown(
        "Summary of the **7 older adults held out for testing** — meaning the energy model "
        "never saw their data during training."
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    merged = ctx["merged_test"].copy()
    demo_df = ctx["demographics"]
    test_subjects = ctx["test_subjects"]

    # Build participant summary table from real data
    rows = []
    for sid in test_subjects:
        sub = merged[merged["subject_id"] == sid]
        if sub.empty:
            continue
        has_outdoor = bool(sub["activity"].isin(["walkingSlow", "walkingNormal", "walkingFast", "cycling"]).any())
        demo = get_subject_demo(demo_df, sid)
        age_val = float(demo["age"]) if demo and pd.notna(demo.get("age")) else None
        gender_val = friendly_gender(demo["gender"]) if demo and pd.notna(demo.get("gender")) else "—"
        row_dict = {
                "Participant": sid,
                "Sex": gender_val,
                "Age (yrs)": f"{age_val:.1f}" if age_val is not None else "—",
                "Protocol": "Indoor + outdoor" if has_outdoor else "Indoor only",
                "Minutes recorded": round(len(sub) * 5.0 / 60.0, 1),
                "5s windows": int(len(sub)),
                "Activities": int(sub["activity"].nunique()),
                "Measured avg (kcal/min)": round(float(sub["actual"].mean()), 2),
                "Predicted avg (kcal/min)": round(float(sub["predicted"].mean()), 2),
                "Avg error MAE (kcal/min)": round(float(sub["abs_error"].mean()), 2),
            }
        if "correct" in sub.columns and sub["correct"].notna().any():
            row_dict["M2 Accuracy (%)"] = round(float(sub["correct"].dropna().mean()) * 100.0, 1)
        if "cluster_id" in sub.columns and sub["cluster_id"].notna().any():
            row_dict["M3 Cluster 1 (%)"] = round(float((sub["cluster_id"].dropna() == 1).mean()) * 100.0, 1)
        rows.append(row_dict)
    summary_df = pd.DataFrame(rows)

    # Interactive filter (mobile-friendly)
    with st.expander("[Filter] Choose participants or protocol to explore", expanded=False):
        selected_ids = st.multiselect(
            "Test participants shown below",
            options=test_subjects,
            default=test_subjects,
        )
    if not selected_ids:
        st.warning("Select at least one participant to show charts.")
        render_page_footer()
        return

    filtered = merged[merged["subject_id"].isin(selected_ids)].copy()
    filtered["activity_friendly"] = filtered["activity"].map(friendly_activity)
    filtered["group"] = filtered["activity"].map(activity_group)

    # Top KPI cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Participants shown", f"{len(selected_ids)}", f"of {len(test_subjects)} test adults")
    k2.metric("Total time recorded", f"{len(filtered) * 5 / 60:.1f} min", f"{len(filtered):,} windows")
    k3.metric("Avg measured energy", f"{filtered['actual'].mean():.2f}", "kcal/min (COSMED)")
    k4.metric("Avg prediction error", f"±{filtered['abs_error'].mean():.2f}", "kcal/min (MAE)")

    # 1. Test participants table
    st.markdown("## 1. Held-out test participants")
    st.caption(
        "Source: `data/test_subjects.csv`, `data/features.csv`, `outputs/regression.csv`"
        + (", and `data/GOTOV_DataSummary.csv` (age & sex)." if status.demographics_ok else ".")
    )
    st.dataframe(
        summary_df[summary_df["Participant"].isin(selected_ids)],
        width="stretch",
        hide_index=True,
    )
    if any(r["Protocol"] == "Indoor only" for r in rows if r["Participant"] in selected_ids):
        st.markdown(
            """
            <div class="sc-banner">
                <strong>[i] Why recording times differ:</strong> Four test participants
                (<code>GOTOV23</code>, <code>GOTOV26</code>, <code>GOTOV34</code>, <code>GOTOV36</code>)
                completed <strong>indoor activities only</strong> (no outdoor walking or cycling),
                so their sessions are shorter (16–28 min) and their average energy is lower.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 2. Time in each activity
    st.markdown("## 2. Time spent in each activity")
    st.caption(
        "Using exact recorded study labels (`activity` column in `data/features.csv`). "
        "Bar patterns distinguish activity groups without relying on color alone."
    )

    act_time = (
        filtered.groupby(["activity", "activity_friendly", "group"], as_index=False)
        .agg(
            windows=("actual", "size"),
            measured_mean=("actual", "mean"),
            measured_median=("actual", "median"),
            predicted_mean=("predicted", "mean"),
        )
    )
    act_time["minutes"] = act_time["windows"] * 5.0 / 60.0
    act_time["pct_time"] = act_time["minutes"] / act_time["minutes"].sum() * 100.0
    act_time = act_time.sort_values("minutes", ascending=True)

    fig_time = go.Figure()
    for grp, gdf in act_time.groupby("group"):
        st_cfg = GROUP_STYLE.get(grp, {"color": PALETTE["brand"], "pattern": ""})
        fig_time.add_trace(
            go.Bar(
                y=gdf["activity_friendly"],
                x=gdf["minutes"],
                orientation="h",
                name=grp,
                marker=dict(
                    color=st_cfg["color"],
                    pattern=dict(shape=st_cfg["pattern"], solidity=0.35),
                    line=dict(color=PALETTE["navy"], width=1.2),
                ),
                text=[f"{m:.1f} min ({p:.1f}%)" for m, p in zip(gdf["minutes"], gdf["pct_time"])],
                textposition="outside",
                textfont=dict(size=12, color=PALETTE["navy"]),
                customdata=gdf[["activity", "windows", "pct_time"]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Raw label: <code>%{customdata[0]}</code><br>"
                    "Time: %{x:.1f} min (%{customdata[2]:.1f}%)<br>"
                    "5s windows: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    fig_time.update_layout(
        title="Total recorded time by activity (selected test participants)",
        xaxis_title="Minutes recorded (each 5-second window = 5 s)",
        yaxis_title="",
        barmode="stack",
        yaxis=dict(categoryorder="array", categoryarray=act_time["activity_friendly"].tolist()),
    )
    fig_time.update_xaxes(range=[0, max(float(act_time["minutes"].max()) * 1.28, 10)])
    style_plotly(fig_time, height=580, legend_horizontal=True)
    st.plotly_chart(fig_time, width="stretch")

    # 3. Energy expenditure by activity
    st.markdown("## 3. Energy expenditure by activity (kcal/min)")
    st.markdown(
        "Measured energy (`energy_target` from COSMED breathing mask, smoothed over 30 s) "
        "shows how hard the body worked during each everyday task."
    )

    order_energy = (
        filtered.groupby("activity_friendly")["actual"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    fig_energy = go.Figure()
    for grp, gdf in filtered.groupby("group"):
        st_cfg = GROUP_STYLE.get(grp, {"color": PALETTE["brand"], "symbol": "circle"})
        fig_energy.add_trace(
            go.Box(
                y=gdf["activity_friendly"],
                x=gdf["actual"],
                name=grp,
                orientation="h",
                marker=dict(color=st_cfg["color"], symbol=st_cfg["symbol"], size=6),
                line=dict(color=st_cfg["color"], width=2),
                boxmean=True,
                hovertemplate="<b>%{y}</b><br>Measured: %{x:.2f} kcal/min<extra></extra>",
            )
        )
    fig_energy.update_layout(
        title="Spread of measured energy expenditure (kcal/min) by activity",
        xaxis_title="Measured energy expenditure (kcal/min)",
        yaxis_title="",
        yaxis=dict(categoryorder="array", categoryarray=order_energy),
        boxmode="overlay",
    )
    style_plotly(fig_energy, height=600, legend_horizontal=True)
    st.plotly_chart(fig_energy, width="stretch")

    st.markdown(
        """
        <div class="sc-banner sc-banner-warn">
            <strong>[i] Honest note on oxygen lag:</strong>
            Notice that <em>Standing still</em> and <em>Lying down (left side)</em> show higher
            measured energy than you might expect for resting. That is real in the GOTOV data:
            oxygen uptake lags behind movement by about <strong>30–60 seconds</strong>, so rest
            periods right after active tasks (like jumping, stepping, or cycling) still carry
            elevated breathing energy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Measured vs predicted average per participant
    st.markdown("## 4. Average measured vs predicted energy per participant")
    subj_cmp = (
        filtered.groupby("subject_id", as_index=False)
        .agg(measured=("actual", "mean"), predicted=("predicted", "mean"), mae=("abs_error", "mean"))
        .sort_values("subject_id")
    )
    fig_cmp = go.Figure()
    fig_cmp.add_trace(
        go.Bar(
            x=subj_cmp["subject_id"],
            y=subj_cmp["measured"],
            name="Measured average (actual)",
            marker=dict(color=PALETTE["brand"], line=dict(color=PALETTE["navy"], width=1.2)),
            text=[f"{v:.2f}" for v in subj_cmp["measured"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Measured avg: %{y:.2f} kcal/min<extra></extra>",
        )
    )
    fig_cmp.add_trace(
        go.Bar(
            x=subj_cmp["subject_id"],
            y=subj_cmp["predicted"],
            name="Predicted average (predicted)",
            marker=dict(
                color=PALETTE["amber"],
                pattern=dict(shape="/", solidity=0.35),
                line=dict(color=PALETTE["navy"], width=1.2),
            ),
            text=[f"{v:.2f}" for v in subj_cmp["predicted"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Predicted avg: %{y:.2f} kcal/min<extra></extra>",
        )
    )
    fig_cmp.update_layout(
        title="Measured vs predicted mean energy (kcal/min) for each test participant",
        xaxis_title="Held-out test participant",
        yaxis_title="Mean energy (kcal/min)",
        barmode="group",
    )
    fig_cmp.update_yaxes(range=[0, max(float(subj_cmp[["measured", "predicted"]].to_numpy().max()) * 1.24, 3)])
    style_plotly(fig_cmp, height=430, legend_horizontal=True)
    st.plotly_chart(fig_cmp, width="stretch")

    with st.expander("View activity table with exact dataset spellings"):
        disp = act_time.sort_values("minutes", ascending=False)[
            ["activity_friendly", "activity", "group", "minutes", "pct_time", "windows", "measured_mean", "predicted_mean"]
        ].copy()
        disp.columns = [
            "Activity (plain name)",
            "Raw dataset label",
            "Group",
            "Minutes",
            "% of time",
            "5s windows",
            "Measured avg (kcal/min)",
            "Predicted avg (kcal/min)",
        ]
        for c in ("Minutes", "% of time", "Measured avg (kcal/min)", "Predicted avg (kcal/min)"):
            disp[c] = disp[c].round(2)
        st.dataframe(disp, width="stretch", hide_index=True)
        st.caption("Note: `stakingShelves` is the exact spelling inside the original GOTOV dataset.")

    render_page_footer()
