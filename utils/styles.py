"""High-contrast, caregiver-friendly, mobile-responsive styles and label helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# High-contrast, colorblind-safe palette (Okabe-Ito inspired, darkened for text contrast on white)
PALETTE = {
    "navy": "#0F172A",
    "brand": "#0B4F6C",
    "brand_light": "#E0F2FE",
    "teal": "#0F766E",
    "teal_light": "#CCFBF1",
    "amber": "#B45309",
    "amber_light": "#FEF3C7",
    "purple": "#5B21B6",
    "purple_light": "#EDE9FE",
    "crimson": "#991B1B",
    "crimson_light": "#FEE2E2",
    "slate": "#334155",
    "muted": "#475569",
    "border": "#CBD5E1",
    "surface": "#F8FAFC",
    "white": "#FFFFFF",
}

# Friendly caregiver-readable labels for the EXACT activity strings in GOTOV data/features.csv
ACTIVITY_DISPLAY = {
    "lyingDownLeft": "Lying down (left side)",
    "lyingDownRight": "Lying down (right side)",
    "sittingChair": "Sitting on a chair",
    "sittingSofa": "Sitting on a sofa",
    "sittingCouch": "Sitting on a couch (feet up)",
    "standing": "Standing still",
    "dishwashing": "Washing dishes",
    "stakingShelves": "Stacking shelves",  # exact dataset spelling: stakingShelves
    "vacuumCleaning": "Vacuum cleaning",
    "walkingSlow": "Walking slowly",
    "walkingNormal": "Walking (normal pace)",
    "walkingFast": "Walking quickly",
    "step": "Stepping exercise",
    "walkingStairsUp": "Walking up stairs",
    "cycling": "Cycling",
    "syncJumping": "Brief jump (sync marker)",
}

# Activity group mapping (used for marker shapes & non-color visual grouping)
ACTIVITY_GROUP = {
    "lyingDownLeft": "Rest",
    "lyingDownRight": "Rest",
    "sittingChair": "Rest",
    "sittingSofa": "Rest",
    "sittingCouch": "Rest",
    "standing": "Standing / Light",
    "dishwashing": "Household",
    "stakingShelves": "Household",
    "vacuumCleaning": "Household",
    "walkingSlow": "Walking",
    "walkingNormal": "Walking",
    "walkingFast": "Walking",
    "step": "Higher effort",
    "walkingStairsUp": "Higher effort",
    "cycling": "Higher effort",
    "syncJumping": "Study marker",
}

GROUP_STYLE = {
    "Rest": {"color": "#0B4F6C", "symbol": "circle", "pattern": "", "short": "R"},
    "Standing / Light": {"color": "#475569", "symbol": "diamond", "pattern": ".", "short": "S"},
    "Household": {"color": "#0F766E", "symbol": "square", "pattern": "/", "short": "H"},
    "Walking": {"color": "#B45309", "symbol": "triangle-up", "pattern": "\\", "short": "W"},
    "Higher effort": {"color": "#5B21B6", "symbol": "star", "pattern": "x", "short": "E"},
    "Study marker": {"color": "#991B1B", "symbol": "x", "pattern": "+", "short": "M"},
}

GENDER_DISPLAY = {
    "man": "Male",
    "vrouw": "Female",
}

# Friendly labels for Member 2's 6 everyday activity groups
CLASS_GROUP_DISPLAY = {
    "lying": "Lying down",
    "sitting": "Sitting",
    "standing": "Standing still",
    "household": "Household chores",
    "walking": "Walking",
    "exercise": "Exercise / cycling / stairs",
}

CLUSTER_STYLES = [
    {"color": "#0B4F6C", "symbol": "circle", "pattern": ""},
    {"color": "#B45309", "symbol": "diamond", "pattern": "/"},
    {"color": "#0F766E", "symbol": "square", "pattern": "\\"},
    {"color": "#5B21B6", "symbol": "triangle-up", "pattern": "x"},
    {"color": "#991B1B", "symbol": "star", "pattern": "+"},
    {"color": "#334155", "symbol": "hexagram", "pattern": "."},
    {"color": "#0369A1", "symbol": "cross", "pattern": "-"},
    {"color": "#7C2D12", "symbol": "pentagon", "pattern": "|"},
]


def friendly_class_group(group_name: str) -> str:
    """Return caregiver-readable name for a Member 2 predicted/true activity group."""
    return CLASS_GROUP_DISPLAY.get(str(group_name), str(group_name))


def cluster_style(cid: int) -> dict[str, str]:
    """Return colorblind-safe color, marker symbol, and bar hatch pattern for a cluster ID."""
    return CLUSTER_STYLES[int(cid) % len(CLUSTER_STYLES)]

# Plain-English labels for the 32 ankle+wrist accelerometer features
FEATURE_LABELS = {
    "mean": "average",
    "std": "variability (spread)",
    "min": "lowest reading",
    "max": "highest reading",
    "mag": "overall movement strength",
    "x": "X-axis tilt/motion",
    "y": "Y-axis tilt/motion",
    "z": "Z-axis tilt/motion",
}


def friendly_activity(raw_label: str) -> str:
    """Return plain-English label for an exact GOTOV activity name."""
    return ACTIVITY_DISPLAY.get(str(raw_label), str(raw_label))


def activity_group(raw_label: str) -> str:
    """Return broad plain-English category for a GOTOV activity name."""
    return ACTIVITY_GROUP.get(str(raw_label), "Other")


def friendly_gender(raw_gender: str) -> str:
    """Translate GOTOV Dutch gender codes (man/vrouw) to plain English."""
    return GENDER_DISPLAY.get(str(raw_gender).strip().lower(), str(raw_gender))


def friendly_feature_name(col: str) -> str:
    """Translate raw feature column like f_wrist_mag_std into plain words."""
    parts = col.split("_")
    if len(parts) == 4 and parts[0] == "f":
        _, sensor, axis, stat = parts
        sensor_txt = "Ankle" if sensor == "ankle" else "Wrist"
        axis_txt = FEATURE_LABELS.get(axis, axis)
        stat_txt = FEATURE_LABELS.get(stat, stat)
        return f"{sensor_txt} {axis_txt} — {stat_txt}"
    return col


def inject_accessible_css() -> None:
    """Inject high-contrast, large-text, phone-friendly CSS across all pages."""
    st.markdown(
        """
        <style>
        /* Larger, high-contrast base typography */
        html, body, [class*="css"] {
            font-size: 17px;
            color: #0F172A;
        }
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        h1 {
            font-size: 2.1rem !important;
            line-height: 1.25 !important;
            color: #0F172A !important;
            font-weight: 800 !important;
            margin-bottom: 0.4rem !important;
        }
        h2 {
            font-size: 1.5rem !important;
            line-height: 1.3 !important;
            color: #0B4F6C !important;
            font-weight: 700 !important;
            margin-top: 1.5rem !important;
            margin-bottom: 0.6rem !important;
        }
        h3 {
            font-size: 1.22rem !important;
            color: #0F172A !important;
            font-weight: 700 !important;
        }
        p, li, label, .stMarkdown {
            font-size: 1.02rem !important;
            line-height: 1.62 !important;
            color: #0F172A !important;
        }

        /* Make sidebar readable and touch-friendly */
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC !important;
            border-right: 2px solid #CBD5E1;
        }
        section[data-testid="stSidebar"] a,
        section[data-testid="stSidebar"] button {
            min-height: 44px;
            font-size: 1rem !important;
        }

        /* High-contrast metric cards */
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 2px solid #94A3B8;
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.95rem !important;
            font-weight: 700 !important;
            color: #334155 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.92rem !important;
            font-weight: 600 !important;
        }

        /* Touch-friendly controls */
        div[data-baseweb="select"] > div,
        .stButton > button,
        .stDownloadButton > button {
            min-height: 46px !important;
            font-size: 1rem !important;
            border-width: 2px !important;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 1rem !important;
            font-weight: 700 !important;
            padding: 0.7rem 1rem !important;
            min-height: 46px !important;
        }

        /* Custom accessible cards & banners */
        .sc-banner {
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin: 0.6rem 0 1.2rem 0;
            border: 2px solid #0B4F6C;
            background-color: #F0F9FF;
            color: #0F172A;
        }
        .sc-banner-warn {
            border: 2px solid #92400E;
            border-left: 8px solid #92400E;
            background-color: #FFFBEB;
            color: #0F172A;
        }
        .sc-banner-alert {
            border: 2px solid #991B1B;
            border-left: 8px solid #991B1B;
            background-color: #FEF2F2;
            color: #0F172A;
        }
        .sc-banner-ok {
            border: 2px solid #0F766E;
            border-left: 8px solid #0F766E;
            background-color: #F0FDFA;
            color: #0F172A;
        }
        .sc-banner-missing {
            border: 2px dashed #475569;
            border-left: 8px solid #475569;
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .sc-card {
            border: 2px solid #CBD5E1;
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            background-color: #FFFFFF;
            margin-bottom: 0.85rem;
            height: 100%;
        }
        .sc-card h3 {
            margin-top: 0 !important;
            margin-bottom: 0.45rem !important;
            color: #0B4F6C !important;
        }
        .sc-tag {
            display: inline-block;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            margin-right: 0.4rem;
            margin-bottom: 0.3rem;
            border: 2px solid #0F172A;
            background-color: #F1F5F9;
            color: #0F172A;
            text-transform: uppercase;
        }
        .sc-tag-sim {
            border-color: #92400E;
            background-color: #FEF3C7;
            color: #78350F;
        }
        .sc-tag-review {
            border-color: #991B1B;
            background-color: #FEE2E2;
            color: #7F1D1D;
        }
        .sc-tag-ok {
            border-color: #0F766E;
            background-color: #CCFBF1;
            color: #134E4A;
        }
        .sc-tag-missing {
            border-color: #475569;
            background-color: #E2E8F0;
            color: #1E293B;
        }
        .sc-step-num {
            display: inline-block;
            font-size: 0.88rem;
            font-weight: 800;
            background-color: #0B4F6C;
            color: #FFFFFF;
            padding: 0.15rem 0.55rem;
            border-radius: 6px;
            margin-bottom: 0.4rem;
        }
        .sc-footer {
            margin-top: 2.2rem;
            padding-top: 1rem;
            border-top: 2px solid #CBD5E1;
            font-size: 0.92rem;
            color: #334155;
        }

        /* Better focus outline for keyboard navigation */
        a:focus, button:focus, input:focus, select:focus, [tabindex]:focus {
            outline: 3px solid #0B4F6C !important;
            outline-offset: 2px !important;
        }

        /* Responsive adjustments for phone screens */
        @media (max-width: 768px) {
            html, body, [class*="css"] {
                font-size: 16px;
            }
            .main .block-container {
                padding-left: 0.85rem;
                padding-right: 0.85rem;
                padding-top: 1rem;
            }
            h1 {
                font-size: 1.65rem !important;
            }
            h2 {
                font-size: 1.32rem !important;
            }
            div[data-testid="stMetricValue"] {
                font-size: 1.35rem !important;
            }
            .sc-card, .sc-banner {
                padding: 0.85rem 0.95rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 420, legend_horizontal: bool = True) -> go.Figure:
    """Apply high-contrast, large-font, phone-friendly layout defaults to Plotly charts."""
    legend_cfg = (
        dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=13, color=PALETTE["navy"]),
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
        )
        if legend_horizontal
        else dict(font=dict(size=13, color=PALETTE["navy"]))
    )
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="sans-serif", size=14, color=PALETTE["navy"]),
        title_font=dict(size=17, color=PALETTE["navy"]),
        paper_bgcolor=PALETTE["white"],
        plot_bgcolor=PALETTE["white"],
        margin=dict(l=16, r=16, t=68, b=48),
        legend=legend_cfg,
        hoverlabel=dict(font_size=14, bgcolor=PALETTE["white"], bordercolor=PALETTE["navy"]),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        linecolor=PALETTE["navy"],
        linewidth=1.5,
        title_font=dict(size=14, color=PALETTE["navy"]),
        tickfont=dict(size=13, color=PALETTE["navy"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        linecolor=PALETTE["navy"],
        linewidth=1.5,
        title_font=dict(size=14, color=PALETTE["navy"]),
        tickfont=dict(size=13, color=PALETTE["navy"]),
    )
    return fig


def render_page_footer() -> None:
    """Consistent calm disclaimer footer at the bottom of every page."""
    st.markdown(
        """
        <div class="sc-footer">
            <strong>[i] Research Prototype Notice:</strong> Project SeniorCare uses the public
            GOTOV dataset of older adults performing set everyday activities. It is for research
            and education only — it is <strong>not a medical diagnosis tool</strong> and
            <strong>not an emergency service</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )
