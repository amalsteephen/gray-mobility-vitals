import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os


def detect_motion_spo2_artifacts(df):
    """
    Rule: If motion exceeded 2.0g in the last 3 seconds AND SpO2
    dropped more than 4% compared to 3 seconds ago → artifact.

    Physiological reasoning:
    The pulse oximeter probe lifts off the skin during strong vibration.
    This causes falsely low readings for 2-5 seconds after the bump.
    The real SpO2 hasn't changed — the sensor has just lost contact.
    """
    df = df.copy()
    df["spo2_artifact"] = False

    for i in range(3, len(df)):
        recent_motion = df["motion"].iloc[i - 3: i + 1].max()
        if recent_motion > 2.0:
            spo2_drop = df["spo2"].iloc[i - 3] - df["spo2"].iloc[i]
            if spo2_drop > 4.0:
                df.loc[df.index[i], "spo2_artifact"] = True

    return df


def fix_spo2_artifacts(df):
    """
    Replace artifact SpO2 values with linear interpolation.
    Gaps <= 5 seconds: interpolate (safe — short gap).
    Gaps  > 5 seconds: forward fill then flag as uncertain.
    """
    df = df.copy()
    df["spo2_clean"] = df["spo2"].copy().astype(float)
    df.loc[df["spo2_artifact"], "spo2_clean"] = np.nan

    df["spo2_clean"] = df["spo2_clean"].interpolate(
        method="linear", limit=5, limit_direction="both"
    )
    df["spo2_clean"] = df["spo2_clean"].ffill()

    return df


def detect_hr_spikes(df):
    """
    Rule: HR cannot change by more than 25 bpm in a single second.
    The sinoatrial node physically cannot fire that fast.

    Any jump > 25 bpm/sec is sensor noise (electrode movement,
    electrical interference from vehicle systems).

    Fix: Replace spike with 5-second rolling median of surrounding values.
    """
    df = df.copy()
    df["hr_clean"]    = df["hr"].copy().astype(float)
    df["hr_artifact"] = False

    hr_diff    = df["hr"].diff().abs()
    spike_mask = hr_diff > 25.0

    df.loc[spike_mask, "hr_artifact"] = True

    rolling_med = df["hr"].rolling(window=5, center=True, min_periods=1).median()
    df.loc[spike_mask, "hr_clean"] = rolling_med[spike_mask]

    return df


def handle_missing_data(df):
    """
    Simulate 2% random sensor dropout and handle it.

    Strategy:
      Gap <= 5 sec : forward fill
      Gap  > 5 sec : rolling mean fill + flag as data_gap=True
    """
    df = df.copy()
    np.random.seed(55)

    n_missing  = int(0.02 * len(df))
    missing_idx = np.random.choice(df.index, size=n_missing, replace=False)

    df.loc[missing_idx, "hr_clean"]   = np.nan
    df.loc[missing_idx, "spo2_clean"] = np.nan
    df["data_gap"] = False
    df.loc[missing_idx, "data_gap"]   = True

    df["hr_clean"]   = df["hr_clean"].ffill(limit=5)
    df["spo2_clean"] = df["spo2_clean"].ffill(limit=5)

    df["hr_clean"] = df["hr_clean"].fillna(
        df["hr_clean"].rolling(30, min_periods=1).mean()
    )
    df["spo2_clean"] = df["spo2_clean"].fillna(
        df["spo2_clean"].rolling(30, min_periods=1).mean()
    )

    return df


def run_artifact_pipeline(df):
    print("Step 1/3 : Detecting motion-SpO2 artifacts ...")
    df = detect_motion_spo2_artifacts(df)
    df = fix_spo2_artifacts(df)

    print("Step 2/3 : Detecting HR spikes ...")
    df = detect_hr_spikes(df)

    print("Step 3/3 : Handling missing data ...")
    df = handle_missing_data(df)

    n_spo2 = int(df["spo2_artifact"].sum())
    n_hr   = int(df["hr_artifact"].sum())
    n_gap  = int(df["data_gap"].sum())

    print("\nSummary of artifacts found:")
    print("  SpO2 motion artifacts : {}".format(n_spo2))
    print("  HR spike artifacts    : {}".format(n_hr))
    print("  Missing data points   : {}".format(n_gap))

    return df


def plot_before_after(df, patient_id="P01"):
    p = df[df["patient_id"] == patient_id].copy().reset_index(drop=True)
    t = np.arange(len(p)) / 60.0

    os.makedirs("reports", exist_ok=True)

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle(
        "Artifact Detection — Patient {}".format(patient_id),
        fontsize=14, fontweight="bold"
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, p["spo2"], color="tomato", linewidth=0.8, alpha=0.8, label="Raw SpO2")
    artifact_mask = p["spo2_artifact"]
    ax1.scatter(
        t[artifact_mask], p["spo2"][artifact_mask],
        color="black", s=18, zorder=5, label="Artifact flagged"
    )
    ax1.set_title("SpO2 — BEFORE cleaning", fontsize=11)
    ax1.set_ylabel("SpO2 (%)")
    ax1.set_ylim(70, 102)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.2)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, p["spo2_clean"], color="seagreen", linewidth=0.8, label="Cleaned SpO2")
    ax2.set_title("SpO2 — AFTER cleaning", fontsize=11)
    ax2.set_ylabel("SpO2 (%)")
    ax2.set_ylim(70, 102)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.2)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, p["hr"], color="darkorange", linewidth=0.8, alpha=0.8, label="Raw HR")
    ax3.set_title("Heart Rate — BEFORE cleaning", fontsize=11)
    ax3.set_ylabel("HR (bpm)")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.2)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t, p["hr_clean"], color="steelblue", linewidth=0.8, label="Cleaned HR")
    ax4.set_title("Heart Rate — AFTER cleaning", fontsize=11)
    ax4.set_ylabel("HR (bpm)")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.2)

    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(t, p["motion"], color="mediumpurple", linewidth=0.6, label="Motion (g)")
    ax5.axhline(
        y=2.0, color="red", linestyle="--", linewidth=1.0,
        label="Artifact threshold (2.0g)"
    )
    ax5.set_title("Motion / Vibration Signal", fontsize=11)
    ax5.set_xlabel("Time (minutes)")
    ax5.set_ylabel("Acceleration (g)")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.2)

    out_path = "reports/artifact_detection.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print("\nPlot saved --> {}".format(out_path))
    plt.close()


if __name__ == "__main__":
    df_raw   = pd.read_csv("data/raw_vitals.csv")
    df_clean = run_artifact_pipeline(df_raw)

    df_clean.to_csv("data/cleaned_vitals.csv", index=False)
    print("\nSaved --> data/cleaned_vitals.csv ({} rows, {} columns)".format(
        len(df_clean), len(df_clean.columns)
    ))
    print("New columns added:", [c for c in df_clean.columns if c not in df_raw.columns])

    plot_before_after(df_clean, patient_id="P01")