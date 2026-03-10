import pandas as pd
import numpy as np


def compute_risk_score(hr, spo2, sbp, dbp, confidence):
    """
    Rule-based weighted risk score (0 to 100).

    Weight rationale:
      SpO2 → 40 pts : Brain damage begins within 4-6 min at SpO2 < 85%.
                      Highest weight because deterioration is irreversible fastest.
      HR   → 25 pts : Both extremes are dangerous. Tachycardia = compensating
                      for blood loss. Bradycardia = failing compensation.
      SBP  → 20 pts : Systolic < 90 = inadequate organ perfusion.
      DBP  → 10 pts : Wide pulse pressure = aortic pathology.
      AI   →  5 pts : Model confidence bonus. Avoids over-reliance on ML alone.

    Design decision: we intentionally err toward higher scores (sensitivity).
    A false alarm costs a paramedic 10 seconds to verify.
    A missed alert can cost a patient's life.
    """
    score = 0.0

    # SpO2 scoring (max 40 pts)
    if spo2 < 80:
        score += 40
    elif spo2 < 85:
        score += 30
    elif spo2 < 90:
        score += 20
    elif spo2 < 94:
        score += 10

    # HR scoring (max 25 pts)
    if hr > 140 or hr < 40:
        score += 25
    elif hr > 120 or hr < 50:
        score += 15
    elif hr > 100 or hr < 60:
        score += 7

    # Systolic BP (max 20 pts)
    if sbp < 80 or sbp > 180:
        score += 20
    elif sbp < 90 or sbp > 160:
        score += 12
    elif sbp < 100 or sbp > 140:
        score += 5

    # Diastolic BP (max 10 pts)
    if dbp < 50 or dbp > 110:
        score += 10
    elif dbp < 60 or dbp > 100:
        score += 5

    # AI model confidence bonus (max 5 pts)
    score += round(float(confidence) * 5, 1)

    return min(round(score, 1), 100.0)


def triage_level(score):
    """
    Three-tier triage based on risk score.

    CRITICAL (>=70): Intervene immediately. Notify receiving hospital.
    WARNING  (>=40): Prepare equipment. Increase monitoring.
    NORMAL   (< 40): Routine transport. Continue standard monitoring.

    Thresholds chosen to maximise recall at CRITICAL level.
    """
    if score >= 70:
        return "CRITICAL"
    elif score >= 40:
        return "WARNING"
    else:
        return "NORMAL"


def should_suppress_alert(recent_scores, window=3):
    """
    Suppression rule: only fire an alert if the risk score
    has stayed >= 40 for at least 3 consecutive windows (~90 seconds).

    Why this matters:
      A single high-score window can come from a motion spike that
      wasn't fully cleaned. Requiring 3 consecutive windows confirms
      that deterioration is real and sustained, not a blip.

    Override: bypassed at API level if SpO2 < 88
    (oxygen emergency — cannot wait 90 seconds to confirm).
    """
    if len(recent_scores) < window:
        return False
    last_n = recent_scores[-window:]
    return not all(s >= 40 for s in last_n)


def apply_risk_scoring(df):
    """Apply risk score and suppression logic to all prediction windows."""
    df = df.copy()

    df["risk_score"] = df.apply(
        lambda row: compute_risk_score(
            row["hr_mean"],
            row["spo2_mean"],
            row["sbp_mean"],
            row["dbp_mean"],
            row["confidence"]
        ),
        axis=1
    )

    df["triage"] = df["risk_score"].apply(triage_level)

    # Suppression applied per patient separately
    df["alert_suppressed"] = False

    for pid in df["patient_id"].unique():
        mask   = df["patient_id"] == pid
        scores = df.loc[mask, "risk_score"].tolist()

        suppressed = []
        for i in range(len(scores)):
            suppressed.append(should_suppress_alert(scores[: i + 1], window=3))

        df.loc[mask, "alert_suppressed"] = suppressed

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/predictions.csv")
    df = apply_risk_scoring(df)

    out_path = "data/risk_scored.csv"
    df.to_csv(out_path, index=False)
    print("Saved --> {}  ({} rows)".format(out_path, len(df)))

    print("\nTriage distribution across all patients:")
    print(df["triage"].value_counts().to_string())

    print("\nAlert suppression rate: {:.1f}%".format(
        100 * df["alert_suppressed"].mean()
    ))

    print("\nSample output (first 15 rows):")
    cols = ["patient_id", "hr_mean", "spo2_mean",
            "risk_score", "triage", "alert_suppressed"]
    print(df[cols].head(15).to_string())