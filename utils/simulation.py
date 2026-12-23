"""Transparent, deterministic 14-day SIMULATED history built from real test windows.

GOTOV only recorded ~16–53 minutes per participant in a single study session.
To demonstrate how a future daily review tool could flag unusual personal changes,
this module builds clearly labeled SIMULATED days by sampling ONLY from the selected
participant's own real 5-second windows (never mixing in other people's data or
inventing activities the person did not perform).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.styles import activity_group

SCENARIOS = {
    "Combined demo (3 unusual days)": {
        "description": "Days 1–7 form a personal baseline. Day 11 has less active movement, "
        "Day 13 has more sitting/lying time, and Day 14 has a larger gap between predicted and "
        "measured energy.",
        "events": {11: "lower_activity", 13: "more_rest", 14: "energy_gap"},
    },
    "Gradual lower activity": {
        "description": "Simulates a steady drop in active movement time during Days 10–14.",
        "events": {11: "lower_activity", 12: "lower_activity", 13: "lower_activity", 14: "lower_activity"},
    },
    "More time resting": {
        "description": "Simulates spending noticeably more time sitting or lying down on Days 12–14.",
        "events": {12: "more_rest", 13: "more_rest", 14: "more_rest"},
    },
    "Energy-vs-movement gap": {
        "description": "Simulates days where measured effort differs noticeably from movement-based predictions.",
        "events": {10: "energy_gap", 14: "energy_gap"},
    },
    "All normal days (no alerts)": {
        "description": "Every simulated day stays within the person's own typical range.",
        "events": {},
    },
}

# Active = movement/household/walking/higher effort; Rest = sitting/lying
REST_ACTIVITIES = {"lyingDownLeft", "lyingDownRight", "sittingChair", "sittingSofa", "sittingCouch"}
NON_DAILY_MARKERS = {"syncJumping"}


def _draw_day(
    rest_df: pd.DataFrame,
    active_df: pd.DataFrame,
    n_windows: int,
    rest_fraction: float,
    rng: np.random.Generator,
    energy_shift: float = 0.0,
) -> dict[str, float]:
    """Sample a simulated day strictly from one participant's real windows."""
    if len(rest_df) == 0 and len(active_df) == 0:
        raise ValueError("Participant has no usable windows for simulation.")

    if len(rest_df) == 0:
        n_rest, n_active = 0, n_windows
    elif len(active_df) == 0:
        n_rest, n_active = n_windows, 0
    else:
        n_rest = int(round(n_windows * np.clip(rest_fraction, 0.05, 0.95)))
        n_active = max(0, n_windows - n_rest)

    parts = []
    if n_rest > 0:
        parts.append(rest_df.iloc[rng.integers(0, len(rest_df), size=n_rest)])
    if n_active > 0:
        parts.append(active_df.iloc[rng.integers(0, len(active_df), size=n_active)])
    day_df = pd.concat(parts, ignore_index=True)

    active_min = float((~day_df["activity"].isin(REST_ACTIVITIES)).sum()) * 5.0 / 60.0
    rest_pct = float(day_df["activity"].isin(REST_ACTIVITIES).mean()) * 100.0
    pred_energy_mean = float(day_df["predicted"].mean())
    actual_energy_mean = float(np.clip(day_df["actual"].mean() + energy_shift, 0.8, 14.0))
    energy_gap = float(actual_energy_mean - pred_energy_mean)
    walking_min = float((day_df["activity"].map(activity_group) == "Walking").sum()) * 5.0 / 60.0

    return {
        "active_min": active_min,
        "walking_min": walking_min,
        "rest_pct": rest_pct,
        "pred_energy_kcal_min": pred_energy_mean,
        "actual_energy_kcal_min": actual_energy_mean,
        "energy_gap_kcal_min": energy_gap,
    }


def simulate_14_days(
    subject_df: pd.DataFrame,
    scenario_name: str = "Combined demo (3 unusual days)",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Build 14 clearly labeled SIMULATED days and evaluate plain-language review flags.

    Returns:
        days_df: 14 rows with baseline comparisons, status, plain reasons, and next steps.
        baselines: dict of baseline mean & std computed from Days 1–7 ONLY.
    """
    clean_df = subject_df[~subject_df["activity"].isin(NON_DAILY_MARKERS)].copy()
    if clean_df.empty:
        clean_df = subject_df.copy()

    rest_df = clean_df[clean_df["activity"].isin(REST_ACTIVITIES)]
    active_df = clean_df[~clean_df["activity"].isin(REST_ACTIVITIES)]

    # Use participant's own real rest share as their baseline anchor (typical daily window count = 120 = 10 min)
    # Scaled conceptually to a 60-minute daily sample of 720 five-second windows for easy reading in minutes.
    n_windows = 720  # 60 minutes of sampled 5-second windows per simulated day
    base_rest_frac = float(len(rest_df) / len(clean_df)) if len(clean_df) else 0.5
    base_rest_frac = float(np.clip(base_rest_frac, 0.25, 0.72))

    # Deterministic seed tied to scenario + subject ID so switching participants stays reproducible
    subject_id = str(clean_df["subject_id"].iloc[0])
    subj_offset = sum(ord(ch) for ch in subject_id)
    rng = np.random.default_rng(seed + subj_offset)

    events = SCENARIOS[scenario_name]["events"]

    rows: list[dict[str, object]] = []
    for day_num in range(1, 15):
        period = "Baseline (Simulated)" if day_num <= 7 else "Monitoring (Simulated)"
        jitter = float(rng.normal(0.0, 0.03))
        rest_frac = base_rest_frac + jitter
        energy_shift = 0.0
        injected = "None (normal variation)"

        event = events.get(day_num)
        if event == "lower_activity":
            rest_frac = min(0.92, base_rest_frac + 0.26)
            injected = "Injected demo: lower active movement"
        elif event == "more_rest":
            rest_frac = min(0.93, base_rest_frac + 0.28)
            injected = "Injected demo: extra time sitting/lying"
        elif event == "energy_gap":
            # Shift measured energy upward relative to movement prediction to demonstrate gap flagging
            energy_shift = 1.45
            injected = "Injected demo: higher effort than movement predicted"

        metrics = _draw_day(
            rest_df=rest_df,
            active_df=active_df,
            n_windows=n_windows,
            rest_fraction=rest_frac,
            rng=rng,
            energy_shift=energy_shift,
        )
        rows.append(
            {
                "day": day_num,
                "day_label": f"Day {day_num} (SIM)",
                "period": period,
                "injected_demo": injected,
                "source_event": event or "normal",
                **metrics,
            }
        )

    days_df = pd.DataFrame(rows)

    # Personal baseline computed strictly from simulated Days 1–7
    base_df = days_df[days_df["day"] <= 7]
    baselines: dict[str, dict[str, float]] = {}
    for col in ("active_min", "rest_pct", "pred_energy_kcal_min", "energy_gap_kcal_min"):
        baselines[col] = {
            "mean": float(base_df[col].mean()),
            "std": float(max(base_df[col].std(ddof=1), 1e-6)),
        }

    # Evaluate plain-language "needs human review" flags against the person's OWN baseline
    statuses: list[str] = []
    reasons_list: list[str] = []
    next_steps: list[str] = []
    flag_counts: list[int] = []

    for _, row in days_df.iterrows():
        if row["day"] <= 7:
            statuses.append("Baseline day")
            reasons_list.append("Part of this person's 7-day simulated starting baseline.")
            next_steps.append("No review needed — used to learn their usual range.")
            flag_counts.append(0)
            continue

        reasons: list[str] = []
        steps: list[str] = []

        # Rule 1: Drop in active movement >= 25% below own baseline AND >= 4 min difference
        act_b = baselines["active_min"]["mean"]
        act_drop_pct = (act_b - row["active_min"]) / max(act_b, 1.0) * 100.0
        if act_b >= 5.0 and act_drop_pct >= 25.0 and (act_b - row["active_min"]) >= 4.0:
            reasons.append(
                f"Active movement was {act_drop_pct:.0f}% lower than their usual baseline "
                f"({row['active_min']:.0f} min vs usual {act_b:.0f} min per 60-min sample)."
            )
            steps.append("Check in gently to ask if they felt tired, sore, or simply had a quiet day.")

        # Rule 2: Rest share >= 15 percentage points higher than own baseline
        rest_b = baselines["rest_pct"]["mean"]
        rest_inc = row["rest_pct"] - rest_b
        if rest_inc >= 15.0:
            reasons.append(
                f"Time spent sitting or lying down was {rest_inc:.0f} percentage points higher "
                f"than usual ({row['rest_pct']:.0f}% vs usual {rest_b:.0f}%)."
            )
            steps.append("Notice whether this continues for several days before acting.")

        # Rule 3: Predicted energy dropped >= 20% below own baseline
        en_b = baselines["pred_energy_kcal_min"]["mean"]
        en_drop_pct = (en_b - row["pred_energy_kcal_min"]) / max(en_b, 0.5) * 100.0
        if en_drop_pct >= 20.0:
            reasons.append(
                f"Average predicted effort was {en_drop_pct:.0f}% lower than usual "
                f"({row['pred_energy_kcal_min']:.2f} vs usual {en_b:.2f} kcal/min)."
            )
            steps.append("Compare with their routine, weather, sleep, or daily plans.")

        # Rule 4: Gap between measured & predicted energy shifted >= 0.9 kcal/min vs own baseline
        gap_b = baselines["energy_gap_kcal_min"]["mean"]
        gap_diff = row["energy_gap_kcal_min"] - gap_b
        if abs(gap_diff) >= 0.9:
            direction = "higher" if gap_diff > 0 else "lower"
            reasons.append(
                f"Measured energy effort was {abs(gap_diff):.2f} kcal/min {direction} than usual "
                "compared to what movement sensors predicted."
            )
            steps.append(
                "Note that sensor fit, oxygen lag, or unusual effort can cause gaps — "
                "mention lasting changes at a routine doctor visit."
            )

        if reasons:
            statuses.append("Needs human review")
            reasons_list.append(" ".join(reasons))
            next_steps.append(" ".join(dict.fromkeys(steps)))
            flag_counts.append(len(reasons))
        else:
            statuses.append("Within personal range")
            reasons_list.append("Movement, rest time, and effort stayed close to this person's usual baseline.")
            next_steps.append("No action needed.")
            flag_counts.append(0)

    days_df["status"] = statuses
    days_df["plain_reason"] = reasons_list
    days_df["suggested_step"] = next_steps
    days_df["n_triggers"] = flag_counts

    return days_df, baselines
