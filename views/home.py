"""Home page: the problem, who it helps, how it works, and real repo status."""

from __future__ import annotations

from typing import Any

import streamlit as st

from utils.data_loader import show_missing_required_box
from utils.styles import render_page_footer


def render(ctx: dict[str, Any]) -> None:
    st.title("Project SeniorCare")
    st.markdown(
        "<p style='font-size:1.18rem; color:#334155; margin-top:-0.2rem;'>"
        "A calm, easy-to-read research prototype that turns wearable motion data from "
        "older adults into everyday activity and effort summaries.</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sc-banner sc-banner-warn" role="note">
            <span class="sc-tag sc-tag-sim">[i] RESEARCH PROTOTYPE</span>
            <strong>Not a medical diagnosis tool or emergency service.</strong><br>
            This website explores how wearable sensors might support human caregivers using the
            public <strong>GOTOV</strong> study (adults mostly over 60 doing set activities).
            Always rely on qualified professionals and real emergency services for health concerns.
        </div>
        """,
        unsafe_allow_html=True,
    )

    status = ctx["status"]
    if status.errors:
        show_missing_required_box(status.errors)
        render_page_footer()
        return

    features_df = ctx["features"]
    merged_test = ctx["merged_test"]
    test_subjects = ctx["test_subjects"]
    bundle = ctx["bundle"]

    total_subjects = int(features_df["subject_id"].nunique())
    n_test = len(test_subjects)
    n_activities = int(features_df["activity"].nunique())
    test_hours = len(merged_test) * 5.0 / 3600.0
    best_model_mae = float(bundle["test_metrics"][bundle["model_name"]]["test_mae"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Study participants", f"{total_subjects}", f"{n_test} held out for testing")
    c2.metric("Everyday activities", f"{n_activities}", "Exact study labels")
    c3.metric("Test recording time", f"{test_hours:.1f} hrs", f"{len(merged_test):,} five-sec windows")
    c4.metric("Energy model error", f"±{best_model_mae:.2f}", "kcal/min avg error (MAE)")

    # Problem & Who it helps
    st.markdown("## The problem we are exploring")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="sc-card">
                <h3>[?] Why this matters</h3>
                <p>Families and caregivers often notice changes in an older loved one's daily
                movement only after a big event — like a bad week of tiredness or skipping walks.</p>
                <p>Raw wrist and ankle sensor charts are full of numbers that are hard for
                everyday people to read. <strong>SeniorCare</strong> asks:
                <em>Can we turn simple motion readings into clear, respectful summaries that
                invite a friendly human check-in?</em></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="sc-card">
                <h3>[+] Who this helps</h3>
                <ul>
                    <li><strong>Family caregivers</strong> wanting plain-English snapshots of daily movement and rest.</li>
                    <li><strong>Care coordinators</strong> comparing changes against a person's <em>own</em> usual routine, not a generic score.</li>
                    <li><strong>Students and researchers</strong> inspecting honest model errors and dataset limits on real older-adult data.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # How it works
    st.markdown("## How it works")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        (
            s1,
            "STEP 1",
            "Wearable motion sensors",
            "Ankle and wrist accelerometers record gentle movement 85.7 times per second. "
            "No cameras, microphones, or heart-rate inputs are used to predict energy.",
        ),
        (
            s2,
            "STEP 2",
            "5-second summaries",
            "Continuous same-activity recordings are grouped into 5-second windows, "
            "measuring average tilt, movement strength, peaks, and spread (32 features).",
        ),
        (
            s3,
            "STEP 3",
            "Energy estimate",
            "A Random Forest model (saved in this repo) estimates energy used in "
            "kcal/min — compared strictly on 7 people the model never studied.",
        ),
        (
            s4,
            "STEP 4",
            "Human review only",
            "Unusual shifts from a person's own baseline are labeled "
            "\"needs human review\" with plain reasons — never alarms or diagnoses.",
        ),
    ]
    for col, step_tag, title, body in steps:
        with col:
            st.markdown(
                f"""
                <div class="sc-card">
                    <span class="sc-step-num">{step_tag}</span>
                    <h3>{title}</h3>
                    <p style="font-size:0.96rem;">{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Real repository contents status (all 4 members!)
    st.markdown("## What is included in this repository")
    c_left, c_right = st.columns(2)
    m2_ok = status.classifier_ok and status.classification_ok
    m3_ok = status.clusterer_ok and status.clusters_ok
    m2_txt = f"<strong>[✓] Member 2 — Activity classifier:</strong> <code>models/classifier.joblib</code> ({ctx['clf_bundle']['test_metrics'][ctx['clf_bundle']['model_name']]['test_accuracy'] * 100:.1f}% test acc, 6 groups)" if m2_ok else "<strong>[—] Member 2 — Activity classifier:</strong> Not in repo"
    m3_txt = f"<strong>[✓] Member 3 — Activity clustering:</strong> <code>models/clusterer.joblib</code> (k={ctx['cluster_bundle']['best_k']} clusters, test silhouette {ctx['cluster_bundle']['test_silhouette']:.3f})" if m3_ok else "<strong>[—] Member 3 — Activity clustering:</strong> Not in repo"

    with c_left:
        st.markdown(
            f"""
            <div class="sc-banner sc-banner-ok">
                <span class="sc-tag sc-tag-ok">[✓] FULL PIPELINE AVAILABLE</span>
                <ul style="margin-top:0.5rem; margin-bottom:0;">
                    <li><strong>[✓] Member 1 — Energy regression:</strong> <code>models/regressor.joblib</code> (±{best_model_mae:.2f} kcal/min test MAE)</li>
                    <li>{m2_txt}</li>
                    <li>{m3_txt}</li>
                    <li><strong>[✓] Member 4 — Caregiver website:</strong> All 7 pages + live input predictions</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            """
            <div class="sc-banner sc-banner-missing">
                <span class="sc-tag sc-tag-sim">[i] IMPORTANT DATA NOTES</span>
                <ul style="margin-top:0.5rem; margin-bottom:0;">
                    <li><strong>Same split everywhere:</strong> All 3 ML models share <code>data/features.csv</code> (24 train / 7 unseen test adults).</li>
                    <li><strong>Study sync marker:</strong> <code>syncJumping</code> (78 windows) is excluded from Member 2 classification.</li>
                    <li><strong>Multi-day histories:</strong> GOTOV has one short session per person, so <em>Review flags</em> uses clearly labeled <strong>simulated days</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## Where to go next")
    st.markdown(
        "- **Overview** — Meet the 7 test participants, time spent in each activity, and energy levels.\n"
        "- **Participant** — Choose one person to inspect their timeline and measured vs predicted energy.\n"
        "- **Review flags** — Explore clearly labeled simulated daily changes and plain caregiver reasons.\n"
        "- **Try it (live input)** — Give real test windows, custom sliders, or an uploaded CSV to get live energy predictions from the saved model.\n"
        "- **Model results** — Inspect accuracy charts and honest errors for all 3 saved regression models.\n"
        "- **Limitations** — Understand what this prototype can and cannot safely do."
    )

    render_page_footer()
