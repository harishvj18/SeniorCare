
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw")
OUT_FEATURES = Path("data/features.csv")
OUT_TEST_SUBJECTS = Path("data/test_subjects.csv")

WINDOW_MS = 5000          # 5-second non-overlapping windows
MIN_WINDOW_SPAN_MS = 4800 # Reject truncated tail fragments at segment ends
MIN_SAMPLES_PER_WINDOW = 342  # >=80% of 5s * 85.714 Hz (~428.6 samples)
GAP_THRESHOLD_MS = 1000   # Split recording into contiguous segments at gaps > 1s

SMOOTH_HALF_WINDOW_MS = 15000  # 30-second centered smoothing window (+/- 15 s)
MIN_BREATHS_FOR_TARGET = 2     # Minimum valid COSMED breaths inside the 30s window
MIN_VALID_EEM_KCAL_MIN = 0.5   # Filter mask warm-up/leak artifacts below resting EE

N_TEST_SUBJECTS = 7
RANDOM_SEED = 42

USE_COLS = [
    "time",
    "ankle_x",
    "ankle_y",
    "ankle_z",
    "wrist_x",
    "wrist_y",
    "wrist_z",
    "EEm",
    "original_activity_labels",
]

FEATURE_COLUMNS = [
    f"f_{sensor}_{axis}_{stat}"
    for sensor in ("ankle", "wrist")
    for axis in ("x", "y", "z", "mag")
    for stat in ("mean", "std", "min", "max")
]


def discover_sources(raw_dir: Path) -> tuple[str, list[tuple[str, str | Path]], zipfile.ZipFile | None]:
    """Find Energy_Expenditure_Measurements CSVs (extracted folder or zip archive)."""
    extracted_candidates = [
        raw_dir / "Energy_Expenditure_Measurements",
        raw_dir,
    ]
    subject_re = re.compile(r"^GOTOV\d+\.csv$")
    for folder in extracted_candidates:
        if folder.is_dir():
            csvs = sorted(p for p in folder.glob("GOTOV*.csv") if subject_re.match(p.name))
            if csvs:
                items = [(p.stem, p) for p in csvs]
                return "folder", items, None

    zip_path = raw_dir / "Energy_Expenditure_Measurements.zip"
    if zip_path.is_file():
        zf = zipfile.ZipFile(zip_path, "r")
        names = sorted(
            n
            for n in zf.namelist()
            if n.endswith(".csv")
            and not n.startswith("__MACOSX")
            and "/._" not in n
            and subject_re.match(Path(n).name)
        )
        items = [(Path(n).stem, n) for n in names]
        return "zip", items, zf

    raise FileNotFoundError(
        f"Could not find Energy_Expenditure_Measurements CSVs or zip archive in: {raw_dir}"
    )


def load_subject_df(source_type: str, ref: str | Path, zf: zipfile.ZipFile | None) -> pd.DataFrame:
    """Load only needed columns for one subject."""
    if source_type == "folder":
        return pd.read_csv(ref, usecols=USE_COLS, low_memory=False)
    assert zf is not None
    with zf.open(str(ref)) as f:
        return pd.read_csv(io.BytesIO(f.read()), usecols=USE_COLS, low_memory=False)


def process_subject(subject_id: str, df: pd.DataFrame) -> tuple[list[dict], dict]:
    """Extract 5-second non-overlapping single-activity windows for one subject."""
    # Ensure chronological order by timestamp
    if not df["time"].is_monotonic_increasing:
        df = df.sort_values("time", kind="mergesort").reset_index(drop=True)

    time_ms = df["time"].to_numpy(dtype=np.float64)
    if len(time_ms) == 0:
        return [], {"subject_id": subject_id, "windows": 0, "dropped_no_eem": 0}

    # Split into contiguous recording segments wherever timestamp gap > 1s
    dt = np.diff(time_ms, prepend=time_ms[0])
    seg_id = np.cumsum(dt > GAP_THRESHOLD_MS)

    ankle_x = df["ankle_x"].to_numpy(dtype=np.float64)
    ankle_y = df["ankle_y"].to_numpy(dtype=np.float64)
    ankle_z = df["ankle_z"].to_numpy(dtype=np.float64)
    wrist_x = df["wrist_x"].to_numpy(dtype=np.float64)
    wrist_y = df["wrist_y"].to_numpy(dtype=np.float64)
    wrist_z = df["wrist_z"].to_numpy(dtype=np.float64)
    eem = df["EEm"].to_numpy(dtype=np.float64)
    labels = df["original_activity_labels"].to_numpy(dtype=object)

    rows: list[dict] = []
    dropped_no_eem = 0
    dropped_missing_accel = 0

    for sid_val in np.unique(seg_id):
        seg_mask = seg_id == sid_val
        seg_idx = np.flatnonzero(seg_mask)
        seg_t = time_ms[seg_idx]
        seg_eem = eem[seg_idx]
        seg_lbl = labels[seg_idx]

        # Valid COSMED breath-by-breath points in THIS contiguous segment only
        valid_breath = np.isfinite(seg_eem) & (seg_eem >= MIN_VALID_EEM_KCAL_MIN)
        breath_t = seg_t[valid_breath]
        breath_eem = seg_eem[valid_breath]
        if len(breath_t) < MIN_BREATHS_FOR_TARGET:
            continue

        # Find contiguous runs with a single non-null activity label
        is_labeled = pd.notna(seg_lbl)
        if not np.any(is_labeled):
            continue

        # Build run boundaries inside the segment
        lbl_str = np.where(is_labeled, seg_lbl.astype(str), "")
        change = np.empty(len(lbl_str), dtype=bool)
        change[0] = True
        change[1:] = lbl_str[1:] != lbl_str[:-1]
        run_starts = np.flatnonzero(change)
        run_ends = np.append(run_starts[1:], len(lbl_str))

        for rs, re in zip(run_starts, run_ends):
            activity = lbl_str[rs]
            if activity == "":
                continue  # skip unlabeled / transition periods

            run_t = seg_t[rs:re]
            if run_t[-1] - run_t[0] < MIN_WINDOW_SPAN_MS:
                continue

            # Assign non-overlapping 5-second bins anchored at run start
            bin_ids = ((run_t - run_t[0]) // WINDOW_MS).astype(np.int64)
            # Find bin boundaries in O(n)
            b_change = np.empty(len(bin_ids), dtype=bool)
            b_change[0] = True
            b_change[1:] = bin_ids[1:] != bin_ids[:-1]
            b_starts = np.flatnonzero(b_change)
            b_ends = np.append(b_starts[1:], len(bin_ids))

            for bs, be in zip(b_starts, b_ends):
                n_samples = be - bs
                if n_samples < MIN_SAMPLES_PER_WINDOW:
                    continue
                g_start = seg_idx[rs + bs]
                g_end = seg_idx[rs + be - 1] + 1
                w_t_start = time_ms[g_start]
                w_t_end = time_ms[g_end - 1]
                if w_t_end - w_t_start < MIN_WINDOW_SPAN_MS:
                    continue

                # Center-aligned 30-second smoothed COSMED EEm (kcal/min)
                w_center = w_t_start + WINDOW_MS / 2.0
                left = np.searchsorted(breath_t, w_center - SMOOTH_HALF_WINDOW_MS, side="left")
                right = np.searchsorted(breath_t, w_center + SMOOTH_HALF_WINDOW_MS, side="right")
                if right - left < MIN_BREATHS_FOR_TARGET:
                    dropped_no_eem += 1
                    continue
                energy_target = float(np.mean(breath_eem[left:right]))

                ax, ay, az = ankle_x[g_start:g_end], ankle_y[g_start:g_end], ankle_z[g_start:g_end]
                wx, wy, wz = wrist_x[g_start:g_end], wrist_y[g_start:g_end], wrist_z[g_start:g_end]
                if (
                    not np.all(np.isfinite(ax))
                    or not np.all(np.isfinite(ay))
                    or not np.all(np.isfinite(az))
                    or not np.all(np.isfinite(wx))
                    or not np.all(np.isfinite(wy))
                    or not np.all(np.isfinite(wz))
                ):
                    dropped_missing_accel += 1
                    continue

                a_mag = np.sqrt(ax * ax + ay * ay + az * az)
                w_mag = np.sqrt(wx * wx + wy * wy + wz * wz)

                row: dict[str, object] = {
                    "subject_id": subject_id,
                    "window_start": int(round(w_t_start)),
                    "activity": activity,
                    "energy_target": energy_target,
                }
                for sensor_name, signals in (
                    ("ankle", (("x", ax), ("y", ay), ("z", az), ("mag", a_mag))),
                    ("wrist", (("x", wx), ("y", wy), ("z", wz), ("mag", w_mag))),
                ):
                    for axis_name, arr in signals:
                        row[f"f_{sensor_name}_{axis_name}_mean"] = float(np.mean(arr))
                        row[f"f_{sensor_name}_{axis_name}_std"] = float(np.std(arr))
                        row[f"f_{sensor_name}_{axis_name}_min"] = float(np.min(arr))
                        row[f"f_{sensor_name}_{axis_name}_max"] = float(np.max(arr))

                rows.append(row)

    stats = {
        "subject_id": subject_id,
        "windows": len(rows),
        "dropped_no_eem": dropped_no_eem,
        "dropped_missing_accel": dropped_missing_accel,
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/features.csv and data/test_subjects.csv")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Folder containing Energy_Expenditure_Measurements/ or Energy_Expenditure_Measurements.zip",
    )
    parser.add_argument("--out-features", type=Path, default=OUT_FEATURES)
    parser.add_argument("--out-test-subjects", type=Path, default=OUT_TEST_SUBJECTS)
    args = parser.parse_args()

    source_type, items, zf = discover_sources(args.raw_dir)
    print(f"Found {len(items)} subject energy files via {source_type} in {args.raw_dir}")

    all_rows: list[dict] = []
    try:
        for subject_id, ref in items:
            df = load_subject_df(source_type, ref, zf)
            rows, stats = process_subject(subject_id, df)
            all_rows.extend(rows)
            print(
                f"  {subject_id}: {stats['windows']:4d} windows "
                f"(dropped_no_eem={stats['dropped_no_eem']}, "
                f"dropped_missing_accel={stats['dropped_missing_accel']})"
            )
    finally:
        if zf is not None:
            zf.close()

    if not all_rows:
        raise RuntimeError("No windows generated. Check raw data directory and format.")

    col_order = ["subject_id", "window_start", "activity", "energy_target"] + FEATURE_COLUMNS
    features_df = pd.DataFrame(all_rows, columns=col_order)
    features_df = features_df.sort_values(["subject_id", "window_start"]).reset_index(drop=True)

    args.out_features.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(args.out_features, index=False)

    # Pick 7 held-out test subjects reproducibly with seed 42
    subjects = sorted(features_df["subject_id"].unique().tolist())
    if len(subjects) <= N_TEST_SUBJECTS:
        raise ValueError(f"Need more than {N_TEST_SUBJECTS} subjects; found {len(subjects)}")
    rng = np.random.default_rng(RANDOM_SEED)
    test_subjects = sorted(rng.choice(subjects, size=N_TEST_SUBJECTS, replace=False).tolist())

    args.out_test_subjects.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"subject_id": test_subjects}).to_csv(args.out_test_subjects, index=False)

    print("\n=== Preprocessing Summary ===")
    print(f"Saved features:      {args.out_features} ({len(features_df)} rows, {len(FEATURE_COLUMNS)} f_ features)")
    print(f"Subjects total:      {len(subjects)}")
    print(f"Saved test subjects: {args.out_test_subjects} -> {test_subjects}")
    print(
        f"energy_target (kcal/min, 30s centered mean of valid EEm): "
        f"min={features_df['energy_target'].min():.2f}, "
        f"median={features_df['energy_target'].median():.2f}, "
        f"mean={features_df['energy_target'].mean():.2f}, "
        f"max={features_df['energy_target'].max():.2f}"
    )
    print("\nWindows per activity:")
    print(features_df["activity"].value_counts().to_string())


if __name__ == "__main__":
    main()
