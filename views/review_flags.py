"""Review flags page: clearly labeled SIMULATED 14-day baseline comparison with plain reasons."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import show_missing_required_box
from utils.simulation import SCENARIOS, simulate_14_days
from utils.styles import PALETTE, render_page_footer, style_plotly


def render(ctx: dict[str, Any]) -> None:
    st.title("Review Flags (Simulated Days)")

    # Prominent upfront disclosure
    st.markdown(
        """
        <div class="sc-banner sc-banner-warn" role="note">
            <span class="sc-tag sc-tag-sim">[i] SIMULATED DAYS — NOT REAL MULTI-DAY DATA</span>
            <span class="sc-tag sc-tag-review">[!] NEEDS HUMAN REVIEW ONLY</span>
            <p style="margin-top:0.5rem; margin-bottom:0;">
                The GOTOV study recorded each person for only <strong>16 to 53 minutes</strong>
                on a single day — there are <strong>no real multi-day histories</strong>.
                Below, we create <strong>14 clearly labeled simulated days</strong> sampled
                strictly from the chosen person's own real 5-second windows to demonstrate
                how a future caregiver tool could notice unusual changes against
                <em>their own</em> usual baseline. This is <strong>not a medical alert</strong>
                or emergency service.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    merged = ctx["merged_test"]
    test_subjects = ctx["test_subjects"]

    c_sel1, c_sel2 = st.columns([1, 1.4])
    with c_sel1:
        selected_id = st.selectbox("Choose test participant", options=test_subjects, index=0)
    with c_sel2:
        scenario = st.selectbox(
            "Choose a simulated scenario to explore",
            options=list(SCENARIOS.keys()),
            index=0,
        )

    st.caption(f"**Scenario description (simulated):** {SCENARIOS[scenario]['description']}")

    sub = merged[merged["subject_id"] == selected_id].copy()
    days_df, baselines = simulate_14_days(sub, scenario_name=scenario, seed=42)

    flagged_df = days_df[days_df["status"] == "Needs human review"]
    base_act = baselines["active_min"]["mean"]
    base_rest = baselines["rest_pct"]["mean"]
    base_en = baselines["pred_energy_kcal_min"]["mean"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated baseline", "Days 1–7", "Own usual range")
    k2.metric("Usual active time", f"{base_act:.0f} min", "per 60-min SIM sample")
    k3.metric("Usual resting share", f"{base_rest:.0f}%", "sitting or lying (SIM)")
    k4.metric("Days needing review", f"{len(flagged_df)}", "of Days 8–14 (SIM)")

    # Plain-English flag cards FIRST (so caregivers see answers immediately on a phone)
    st.markdown("## Review summary for Days 8–14 (Simulated)")
    if flagged_df.empty:
        st.markdown(
            """
            <div class="sc-banner sc-banner-ok">
                <span class="sc-tag sc-tag-ok">[✓] WITHIN PERSONAL RANGE</span>
                <p style="margin-top:0.4rem; margin-bottom:0;">
                    All simulated monitoring days (Days 8–14) stayed close to
                    <strong>this person's own 7-day simulated baseline</strong>.
                    No human review flags were raised in this scenario.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for _, row in flagged_df.iterrows():
            st.markdown(
                f"""
                <div class="sc-banner sc-banner-alert">
                    <span class="sc-tag sc-tag-sim">SIMULATED DAY {int(row['day'])}</span>
                    <span class="sc-tag sc-tag-review">[!] NEEDS HUMAN REVIEW</span>
                    <p style="margin-top:0.5rem; margin-bottom:0.35rem;">
                        <strong>Plain reason:</strong> {row['plain_reason']}
                    </p>
                    <p style="margin-bottom:0.25rem;">
                        <strong>Gentle next step:</strong> {row['suggested_step']}
                    </p>
                    <p style="margin-bottom:0; font-size:0.9rem; color:#334155;">
                        <em>Demo note: {row['injected_demo']}.</em>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Accessible charts with DISTINCT marker shapes + dashed baseline + text labels (never color alone!)
    st.markdown("## 14-day simulated trend vs personal baseline")
    tab_active, tab_rest, tab_gap = st.tabs([
        "Active movement (min)",
        "Resting share (%)",
        "Predicted vs measured gap",
    ])

    def _plot_trend(
        y_col: str,
        title: str,
        y_title: str,
        baseline_mean: float,
        baseline_std: float,
        threshold_val: float,
        threshold_label: str,
    ) -> go.Figure:
        fig = go.Figure()
        # Shaded baseline range band (Days 1–14 reference)
        fig.add_hrect(
            y0=baseline_mean - baseline_std,
            y1=baseline_mean + baseline_std,
            fillcolor="rgba(11, 79, 108, 0.10)",
            line_width=0,
            annotation_text="Usual range (Days 1–7 SIM)",
            annotation_position="top left",
            annotation_font=dict(size=12, color=PALETTE["brand"]),
        )
        fig.add_hline(
            y=baseline_mean,
            line_dash="dash",
            line_color=PALETTE["brand"],
            line_width=2,
            annotation_text=f"Own baseline: {baseline_mean:.1f}",
            annotation_position="bottom left",
            annotation_font=dict(size=12, color=PALETTE["brand"]),
        )
        fig.add_hline(
            y=threshold_val,
            line_dash="dot",
            line_color=PALETTE["crimson"],
            line_width=2,
            annotation_text=threshold_label,
            annotation_position="bottom right",
            annotation_font=dict(size=12, color=PALETTE["crimson"]),
        )
        # Connecting trend line
        fig.add_trace(
            go.Scatter(
                x=days_df["day"],
                y=days_df[y_col],
                mode="lines",
                name="14-day line (SIM)",
                line=dict(color=PALETTE["slate"], width=2),
                hoverinfo="skip",
            )
        )
        # Distinct shapes per status (never color alone!)
        status_styles = [
            ("Baseline day", PALETTE["brand"], "circle", 10, "Baseline (Days 1–7 SIM)"),
            ("Within personal range", PALETTE["teal"], "square", 11, "Within range (SIM)"),
            ("Needs human review", PALETTE["crimson"], "triangle-up", 15, "[!] Needs human review (SIM)"),
        ]
        for st_name, color, symbol, size, legend_lbl in status_styles:
            sdf = days_df[days_df["status"] == st_name]
            if sdf.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sdf["day"],
                    y=sdf[y_col],
                    mode="markers+text" if st_name == "Needs human review" else "markers",
                    name=legend_lbl,
                    text=["REVIEW" for _ in range(len(sdf))] if st_name == "Needs human review" else None,
                    textposition="top center",
                    textfont=dict(size=11, color=PALETTE["crimson"]),
                    marker=dict(color=color, symbol=symbol, size=size, line=dict(color=PALETTE["navy"], width=1.4)),
                    customdata=sdf[["day_label", "status", "plain_reason"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Status: %{customdata[1]}<br>"
                        f"{y_title}: %{{y:.2f}}<br>"
                        "Reason: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            title=f"{title} — {selected_id} (SIMULATED)",
            xaxis_title="Simulated day number (Days 1–7 = baseline, Days 8–14 = monitoring)",
            yaxis_title=y_title,
            xaxis=dict(tickmode="linear", tick0=1, dtick=1, range=[0.4, 14.6]),
        )
        return style_plotly(fig, height=430, legend_horizontal=True)

    with tab_active:
        thresh_act = base_act * 0.75
        st.plotly_chart(
            _plot_trend(
                "active_min",
                "Active movement time per 60-min sample",
                "Active minutes",
                base_act,
                baselines["active_min"]["std"],
                thresh_act,
                f"Review line (-25%): {thresh_act:.1f} min",
            ),
            width="stretch",
        )

    with tab_rest:
        thresh_rest = base_rest + 15.0
        st.plotly_chart(
            _plot_trend(
                "rest_pct",
                "Share of time sitting or lying down",
                "Resting share (%)",
                base_rest,
                baselines["rest_pct"]["std"],
                thresh_rest,
                f"Review line (+15 pts): {thresh_rest:.0f}%",
            ),
            width="stretch",
        )

    with tab_gap:
        gap_b = baselines["energy_gap_kcal_min"]["mean"]
        thresh_gap = gap_b + 0.9
        st.plotly_chart(
            _plot_trend(
                "energy_gap_kcal_min",
                "Gap between measured and predicted energy",
                "Actual − Predicted (kcal/min)",
                gap_b,
                baselines["energy_gap_kcal_min"]["std"],
                thresh_gap,
                f"Review line (+0.90): {thresh_gap:+.2f}",
            ),
            width="stretch",
        )

    # Full table with clear SIMULATED column
    st.markdown("## All 14 simulated days")
    tbl = days_df[
        [
            "day_label",
            "period",
            "status",
            "active_min",
            "rest_pct",
            "pred_energy_kcal_min",
            "actual_energy_kcal_min",
            "energy_gap_kcal_min",
            "plain_reason",
        ]
    ].copy()
    tbl.columns = [
        "Day (SIMULATED)",
        "Period",
        "Review status",
        "Active min / 60m",
        "Rest %",
        "Pred kcal/min",
        "Actual kcal/min",
        "Gap (act − pred)",
        "Plain reason",
    ]
    for c in ("Active min / 60m", "Rest %"):
        tbl[c] = tbl[c].round(1)
    for c in ("Pred kcal/min", "Actual kcal/min", "Gap (act − pred)"):
        tbl[c] = tbl[c].round(2)
    st.dataframe(tbl, width="stretch", hide_index=True)

    with st.expander("How are these review flags calculated? (Simple rules)"):
        st.markdown(
            f"""
            Every rule compares a simulated monitoring day (Days 8–14) against
            **{selected_id}'s own simulated baseline (Days 1–7)**:
            1. **Less active movement:** active minutes drop **25% or more** below baseline (and at least 4 min lower).
            2. **More resting:** sitting/lying share rises **15 percentage points or more** above baseline.
            3. **Lower predicted effort:** model-predicted kcal/min drops **20% or more** below baseline.
            4. **Energy-vs-movement gap:** `actual − predicted` shifts **0.90 kcal/min or more** away from baseline.

            These thresholds are **illustrative research demo rules only** — they are NOT clinically validated.
            They are also computed strictly from `{selected_id}`'s own real windows in `outputs/regression.csv`
            and `data/features.csv` (so indoor-only participants never get fake cycling or outdoor walking).
            """
        )

    render_page_footer()
