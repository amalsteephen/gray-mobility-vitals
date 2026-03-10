import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os


WINDOW_SIZE = 30


def extract_window_features(window):
    """
    Extract 16 statistical features from a 30-second window.

    Why these features?
    - Mean: overall level of the vital in this window
    - Std:  variability (high std in HR = arrhythmia-like pattern)
    - Min/Max: captures extremes that mean might hide
    - Trend (slope): gradual worsening is more dangerous than noise
    - Pulse pressure (sbp-dbp): narrows in shock — known clinical sign
    """
    hr   = window["hr_clean"].values
    spo2 = window["spo2_clean"].values
    sbp  = window["sbp"].values
    dbp  = window["dbp"].values
    mot  = window["motion"].values
    t    = np.arange(WINDOW_SIZE)

    def safe_slope(signal):
        try:
            return np.polyfit(t, signal, 1)[0]
        except Exception:
            return 0.0

    return {
        "hr_mean":        np.mean(hr),
        "hr_std":         np.std(hr),
        "hr_min":         np.min(hr),
        "hr_max":         np.max(hr),
        "hr_trend":       safe_slope(hr),

        "spo2_mean":      np.mean(spo2),
        "spo2_std":       np.std(spo2),
        "spo2_min":       np.min(spo2),
        "spo2_trend":     safe_slope(spo2),

        "sbp_mean":       np.mean(sbp),
        "sbp_trend":      safe_slope(sbp),
        "dbp_mean":       np.mean(dbp),

        "motion_mean":    np.mean(mot),
        "motion_max":     np.max(mot),

        "pulse_pressure": np.mean(sbp - dbp),
        "hr_spo2_ratio":  np.mean(hr) / (np.mean(spo2) + 1e-6),
    }


def create_windows(df):
    """
    Sliding window over a single patient's data.
    Label rule: if >50% of rows in window are distress → label = 1
    """
    features = []
    labels   = []

    for i in range(WINDOW_SIZE, len(df)):
        window = df.iloc[i - WINDOW_SIZE: i]
        features.append(extract_window_features(window))
        majority = 1 if window["true_label"].mean() > 0.5 else 0
        labels.append(majority)

    return pd.DataFrame(features), np.array(labels)


def train_model(df_clean):
    """
    Train Isolation Forest ONLY on Phase 1 normal data.

    Why unsupervised?
    In real deployment we rarely have labelled anomaly examples.
    Isolation Forest learns what normal looks like, then flags
    anything that does not fit. contamination=0.05 tells the model
    to expect ~5% anomalies even in the training set (sensor noise).
    """
    print("Building training set from Phase 1 (normal) data only ...")
    normal_segments = []

    for pid in df_clean["patient_id"].unique():
        patient = df_clean[df_clean["patient_id"] == pid].reset_index(drop=True)
        normal_segments.append(patient.iloc[:600])

    normal_data = pd.concat(normal_segments, ignore_index=True)
    X_train, _  = create_windows(normal_data)

    print("Training samples (30s windows): {}".format(len(X_train)))
    print("Features used: {}".format(list(X_train.columns)))

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        max_samples="auto"
    )
    model.fit(X_scaled)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model,                   "models/isolation_forest.pkl")
    joblib.dump(scaler,                  "models/scaler.pkl")
    joblib.dump(list(X_train.columns),   "models/feature_names.pkl")

    print("Saved --> models/isolation_forest.pkl")
    print("Saved --> models/scaler.pkl")

    return model, scaler, list(X_train.columns)


def run_inference(df_clean, model, scaler):
    """
    Run trained model on ALL patients (full 35 minute timeline).
    Returns DataFrame with predictions and confidence scores.
    """
    all_results = []

    for pid in df_clean["patient_id"].unique():
        patient   = df_clean[df_clean["patient_id"] == pid].reset_index(drop=True)
        X, y_true = create_windows(patient)

        X_scaled  = scaler.transform(X)
        raw_pred  = model.predict(X_scaled)
        dec_score = model.decision_function(X_scaled)

        y_pred = (raw_pred == -1).astype(int)

        d_min, d_max = dec_score.min(), dec_score.max()
        if d_max > d_min:
            confidence = 1.0 - (dec_score - d_min) / (d_max - d_min)
        else:
            confidence = np.zeros(len(dec_score))

        result               = X.copy()
        result["patient_id"] = pid
        result["y_true"]     = y_true
        result["y_pred"]     = y_pred
        result["confidence"] = np.round(confidence, 3)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())

        print("Patient {} | anomaly windows: {} | TP={} FP={} FN={}".format(
            pid, int(y_pred.sum()), tp, fp, fn
        ))
        all_results.append(result)

    return pd.concat(all_results, ignore_index=True)


if __name__ == "__main__":
    df_clean = pd.read_csv("data/cleaned_vitals.csv")

    model, scaler, features = train_model(df_clean)
    print()

    results = run_inference(df_clean, model, scaler)

    out_path = "data/predictions.csv"
    results.to_csv(out_path, index=False)
    print("\nSaved --> {}  ({} rows)".format(out_path, len(results)))
    print("\nSample predictions:")
    print(results[["patient_id", "hr_mean", "spo2_mean",
                   "y_true", "y_pred", "confidence"]].head(10).to_string())