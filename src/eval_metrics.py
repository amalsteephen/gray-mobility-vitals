import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, confusion_matrix


def compute_alert_latency(df, patient_id):
    """
    Alert latency = seconds between when distress truly started
    and when our model first flagged it.

    Each window = 30 seconds, so latency in windows * 30 = seconds.
    Target: < 60 seconds. Anything over 120 seconds is dangerous.
    """
    p = df[df["patient_id"] == patient_id].reset_index(drop=True)

    distress_windows = p[p["y_true"] == 1].index
    if len(distress_windows) == 0:
        return None
    first_true = distress_windows[0]

    detected = p[(p["y_pred"] == 1) & (p.index >= first_true)].index
    if len(detected) == 0:
        return None

    latency_windows = detected[0] - first_true
    return int(latency_windows * 30)


def run_evaluation(df):
    print("=" * 60)
    print("ALERT QUALITY EVALUATION REPORT")
    print("=" * 60)

    y_true = df["y_true"].values
    y_pred = df["y_pred"].values

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    false_alert_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print("\nPrecision        : {:.3f}".format(precision))
    print("  Of all alerts fired, {:.1f}% were real distress".format(
        precision * 100))

    print("\nRecall           : {:.3f}".format(recall))
    print("  Of all real distress windows, we caught {:.1f}%".format(
        recall * 100))

    print("\nFalse Alert Rate : {:.3f}".format(false_alert_rate))
    print("  {:.1f}% of normal windows triggered a false alarm".format(
        false_alert_rate * 100))

    print("\nConfusion matrix breakdown:")
    print("  True Positives  (TP) : {}  correctly flagged distress".format(tp))
    print("  False Positives (FP) : {}  false alarms".format(fp))
    print("  False Negatives (FN) : {}  MISSED distress (most dangerous)".format(fn))
    print("  True Negatives  (TN) : {}  correctly silent".format(tn))

    print("\n--- Acceptable vs Unacceptable Errors ---")
    print("FALSE POSITIVE : Acceptable if rate < 20%.")
    print("  Paramedic checks the patient and dismisses if stable.")
    print("  Cost: ~10 seconds of distraction.")
    print("FALSE NEGATIVE : NEVER acceptable at CRITICAL triage level.")
    print("  Patient deteriorates without any alert.")
    print("  Cost: potential death or irreversible organ damage.")

    print("\n--- Alert Latency per Patient ---")
    for pid in sorted(df["patient_id"].unique()):
        lat = compute_alert_latency(df, pid)
        if lat is not None:
            flag = "OK" if lat <= 60 else "WARNING — too slow"
            print("  Patient {} : {}s  [{}]".format(pid, lat, flag))
        else:
            print("  Patient {} : no detection found".format(pid))

    return precision, recall, false_alert_rate


def failure_analysis(df):
    print("\n" + "=" * 60)
    print("FAILURE ANALYSIS — 3 Cases")
    print("=" * 60)

    # ── CASE 1: False positive from motion artifact ──
    print("\nCASE 1 | False Positive During High-Motion Window")
    case1 = df[
        (df["motion_max"] > 2.5) &
        (df["y_pred"] == 1) &
        (df["y_true"] == 0)
    ]
    if len(case1) > 0:
        print("  Count  : {} false alert windows during high motion".format(len(case1)))
        print("  Avg motion_max : {:.2f}g".format(case1["motion_max"].mean()))
        print("  What failed : Artifact cleaner missed SpO2 drops just below 4% threshold.")
        print("  Why it failed : Our 4% threshold was too conservative.")
        print("  Fix : Lower threshold to 2.5% OR suppress anomaly if")
        print("        motion_max > 2.5g AND spo2_mean is still >= 93%.")
    else:
        print("  No cases found in this run.")

    # ── CASE 2: Missed gradual deterioration ──
    print("\nCASE 2 | Missed Gradual Deterioration (False Negative)")
    case2 = df[
        (df["y_pred"] == 0) &
        (df["y_true"] == 1) &
        (df["spo2_mean"] >= 90)
    ]
    if len(case2) > 0:
        print("  Count  : {} missed distress windows".format(len(case2)))
        print("  Avg SpO2 : {:.1f}%".format(case2["spo2_mean"].mean()))
        print("  Avg HR   : {:.1f} bpm".format(case2["hr_mean"].mean()))
        print("  What failed : SpO2 was borderline (90-93%), still near normal cluster.")
        print("  Why it failed : Isolation Forest did not penalise borderline values.")
        print("  Fix : Add trend rule — if spo2_trend < -0.3 for 3 windows → force alert.")
    else:
        print("  No cases found in this run.")
        print("  This is still a documented risk for slower deterioration rates.")

    # ── CASE 3: Suppression caused high latency ──
    print("\nCASE 3 | Suppression Logic Delayed Alert")
    slow_patients = []
    for pid in df["patient_id"].unique():
        lat = compute_alert_latency(df, pid)
        if lat is not None and lat > 90:
            slow_patients.append((pid, lat))

    if slow_patients:
        for pid, lat in slow_patients:
            print("  Patient {} : latency = {}s".format(pid, lat))
        print("  What failed : 3-window suppression required ~90s of sustained scores.")
        print("  Why it failed : Gradual onset kept scores low for first few windows.")
        print("  Fix : Reduce suppression to 2 windows if spo2_trend is negative.")
    else:
        print("  All patients detected within 90s in this run.")
        print("  Still a documented risk — slower SpO2 drop rates would cause this.")


if __name__ == "__main__":
    df = pd.read_csv("data/risk_scored.csv")
    precision, recall, far = run_evaluation(df)
    failure_analysis(df)