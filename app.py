"""Project SeniorCare — Accessible Streamlit website for the GOTOV prototype."""

from __future__ import annotations

import streamlit as st

from utils.data_loader import load_all_data
from utils.styles import inject_accessible_css
from views import home, limitations, model_results, overview, participant, predict_demo, review_flags

st.set_page_config(
    page_title="Project SeniorCare — GOTOV Prototype",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_accessible_css()

# Load all real project files once (read-only, cached, error-safe)
ctx = load_all_data()


def _page_home() -> None:
    home.render(ctx)


def _page_overview() -> None:
    overview.render(ctx)


def _page_participant() -> None:
    participant.render(ctx)


def _page_review_flags() -> None:
    review_flags.render(ctx)


def _page_try_it() -> None:
    predict_demo.render(ctx)


def _page_model_results() -> None:
    model_results.render(ctx)


def _page_limitations() -> None:
    limitations.render(ctx)


pages = [
    st.Page(_page_home, title="Home", icon="🏠", default=True, url_path="home"),
    st.Page(_page_overview, title="Overview", icon="📊", url_path="overview"),
    st.Page(_page_participant, title="Participant", icon="🧑", url_path="participant"),
    st.Page(_page_review_flags, title="Review flags (SIM)", icon="🚩", url_path="review-flags"),
    st.Page(_page_try_it, title="Try it (live input)", icon="🎛️", url_path="try-it"),
    st.Page(_page_model_results, title="Model results", icon="📈", url_path="model-results"),
    st.Page(_page_limitations, title="Limitations", icon="⚠️", url_path="limitations"),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### Project SeniorCare")
    st.caption("GOTOV older-adult activity & energy prototype")
    st.markdown("---")
    st.markdown("**Data & Model Status**")
    st_obj = ctx["status"]
    st.markdown(f"- M1 Energy model: {'`[✓] Loaded`' if st_obj.regressor_ok else '`[!] Missing`'}")
    st.markdown(f"- M2 Activity model: {'`[✓] Loaded`' if st_obj.classifier_ok and st_obj.classification_ok else '`[—] Missing`'}")
    st.markdown(f"- M3 Clustering: {'`[✓] Loaded`' if st_obj.clusterer_ok and st_obj.clusters_ok else '`[—] Missing`'}")
    st.markdown(f"- Test predictions: {'`[✓] Loaded`' if st_obj.regression_ok else '`[!] Missing`'}")
    st.markdown("---")
    st.caption(
        "**[!] Notice:** Research prototype only. "
        "Not a diagnosis tool or emergency service."
    )

nav.run()
