"""Limitations page: honest safety notice, dataset limits, and repository transparency check."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.styles import render_page_footer


def render(ctx: dict[str, Any]) -> None:
    st.title("Limitations & Safety Notice")
    st.markdown(
        "Read this before trusting any chart in Project SeniorCare. Honest limits keep "
        "caregivers and older adults safe."
    )

    # Big clear non-diagnosis / non-emergency statement
    st.markdown(
        """
        <div class="sc-banner sc-banner-alert" role="alert">
            <span class="sc-tag sc-tag-review">[!] IMPORTANT SAFETY LIMIT</span>
            <h3 style="margin-top:0.4rem;">Not a medical diagnosis tool. Not an emergency service.</h3>
            <p style="margin-bottom:0;">
                SeniorCare <strong>cannot</strong> diagnose illness, detect falls or heart events,
                predict hospital visits, or call for help. If someone is unwell or in danger,
                contact a doctor, caregiver, or local emergency services immediately.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Core limitation cards
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="sc-card">
                <h3>1. Healthy volunteers only</h3>
                <p>The GOTOV dataset recruited relatively healthy, community-dwelling adults who
                could complete everyday chores — and in many cases brisk walking, stairs, cycling,
                and even a sync jump.</p>
                <p>It has <strong>not</strong> been tested on frail older adults, people using
                walkers or wheelchairs, or people recovering from surgery, stroke, or heart and
                lung conditions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sc-card">
                <h3>3. Set, scripted study activities</h3>
                <p>Participants performed <strong>16 pre-planned tasks</strong> (like sitting on a
                sofa, washing dishes, and vacuuming) under researcher supervision — not messy,
                unscripted days at home.</p>
                <p>Four of the seven test participants only did indoor tasks. Very short tasks
                (<code>syncJumping</code>: 19 test windows, <code>walkingStairsUp</code>: 25 test
                windows) have limited data.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sc-card">
                <h3>5. Sensor & oxygen-lag limits</h3>
                <p>Energy predictions use only <strong>ankle and wrist accelerometers</strong>
                (measured at <strong>85.714 Hz</strong>; note the original GOTOV PDF mentions
                both 83 Hz and 88 Hz).</p>
                <p>True energy comes from a COSMED breathing mask (<code>EEm</code>, smoothed
                over 30 s centered windows). Oxygen uptake lags movement by
                <strong>~30–60 seconds</strong>, so rest right after active tasks looks slightly
                elevated.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        # Compute real age stats from GOTOV_DataSummary.csv if available
        demo_df = ctx.get("demographics")
        if demo_df is not None and "age" in demo_df.columns:
            age_min = float(demo_df["age"].min())
            age_max = float(demo_df["age"].max())
            age_mean = float(demo_df["age"].mean())
            under_60 = demo_df[demo_df["age"] < 60.0][["ID", "age"]]
            u60_txt = ", ".join(f"{r.ID} ({r.age:.1f})" for r in under_60.itertuples())
            age_detail = (
                f"In <code>GOTOV_DataSummary.csv</code>, ages actually range from "
                f"<strong>{age_min:.1f} to {age_max:.1f} years</strong> (mean {age_mean:.1f}). "
                f"Two participants are slightly under 60: <strong>{u60_txt}</strong>, and only "
                "one participant (<code>GOTOV36</code>, age 81.3) is over 80."
            )
        else:
            age_detail = (
                "The study targets older adults around 60+ years old, with a small number of "
                "participants over age 75."
            )

        st.markdown(
            f"""
            <div class="sc-card">
                <h3>2. Small dataset</h3>
                <p>Although GOTOV has 35 total participants, <strong>4 lack COSMED energy data</strong>
                (<code>GOTOV02</code>, <code>GOTOV03</code>, <code>GOTOV04</code>, <code>GOTOV19</code>).
                Only <strong>31 adults</strong> are used here: 24 for training and 7 for testing.</p>
                <p>{age_detail}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sc-card">
                <h3>4. No real multi-day histories</h3>
                <p>Each test participant contributed only <strong>16 to 53 minutes</strong> of
                labeled, matched data from a single session.</p>
                <p>Therefore, the <strong>Review flags</strong> page uses <strong>simulated days</strong>
                built by resampling each person's own real windows. Those demo thresholds are
                <em>not</em> clinically validated.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sc-card">
                <h3>6. Classification &amp; clustering limits</h3>
                <p><strong>Member 2 (activity classifier)</strong> groups 15 everyday tasks into
                6 broad categories (excluding <code>syncJumping</code>). It distinguishes walking
                well (F1 = 0.97) but struggles on <code>standing</code> (F1 = 0.48) and on
                <code>GOTOV23</code> (60.4% accuracy) and <code>GOTOV36</code> (70.4%, age 81.3).</p>
                <p><strong>Member 3 (clustering)</strong> finds 2 broad motion profiles
                (silhouette 0.365) — light vs higher-effort movement — not clinical diagnoses.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Repository file audit table
    st.markdown("## Data & file transparency check")
    st.caption("Exact status of every expected file checked by this app right now:")
    fc = ctx["file_check"]
    rows = []
    for info in fc.values():
        if info["exists"]:
            state = "[✓] Present"
            size_txt = f"{info['size_bytes'] / 1024:.1f} KB" if info["size_bytes"] < 1024 * 1024 else f"{info['size_bytes'] / (1024 * 1024):.1f} MB"
        elif info["required"]:
            state = "[!] Missing (required)"
            size_txt = "—"
        else:
            state = "[—] Missing (optional / not in repo)"
            size_txt = "—"
        rows.append(
            {
                "File path": info["rel_path"],
                "Status": state,
                "Required": "Yes" if info["required"] else "No",
                "Size": size_txt,
                "Purpose": info["description"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("## Dataset citation")
    st.markdown(
        "- Paraschiakos, S., Cachucho, R., Moed, M. et al. *Activity recognition using wearable "
        "sensors for tracking the elderly.* User Modeling and User-Adapted Interaction (2020). "
        "[doi:10.1007/s11257-020-09268-2](https://doi.org/10.1007/s11257-020-09268-2)\n"
        "- Paraschiakos, S. et al. *RNNs on monitoring physical activity energy expenditure in "
        "older people* (2020). [arXiv:2006.01169](https://arxiv.org/abs/2006.01169)"
    )

    render_page_footer()
