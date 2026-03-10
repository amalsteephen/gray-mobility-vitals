import numpy as np
import pandas as pd
import os


def generate_patient_data(patient_id, duration_minutes=35, seed=None):
    """
    Generates realistic ambulance patient vitals at 1Hz (1 row per second).

    Three phases:
      Phase 1 (0-10 min)  : Normal transport, stable vitals
      Phase 2 (10-22 min) : Gradual deterioration (distress)
      Phase 3 (22-35 min) : Critical / shock state

    Assumptions:
      - Adult patient aged 25-60
      - Urban ambulance, moderate road vibration baseline
      - SpO2 sensor is motion-sensitive (corrupted at motion > 2g)
      - BP is simulated (not directly measurable in moving ambulance)
      - 1 row = 1 second of streaming data
    """

    if seed is not None:
        np.random.seed(seed)

    total_seconds = duration_minutes * 60
    timestamps = pd.date_range(
        start="2024-01-15 08:00:00",
        periods=total_seconds,
        freq="1s"
    )

    # ── PHASE 1: Normal (0 to 600 seconds) ──
    p1 = 600
    hr_p1     = np.random.normal(loc=78,  scale=3.0, size=p1)
    spo2_p1   = np.random.normal(loc=98,  scale=0.5, size=p1)
    sbp_p1    = np.random.normal(loc=120, scale=4.0, size=p1)
    dbp_p1    = np.random.normal(loc=78,  scale=3.0, size=p1)
    motion_p1 = np.abs(np.random.normal(loc=0.3, scale=0.15, size=p1))

    # ── PHASE 2: Deterioration (600 to 1320 seconds) ──
    p2 = 720
    hr_p2   = np.linspace(78, 130, p2) + np.random.normal(0, 4.0, p2)
    spo2_p2 = np.linspace(98, 86,  p2) + np.random.normal(0, 1.0, p2)
    sbp_p2  = np.linspace(120, 165, p2) + np.random.normal(0, 5.0, p2)
    dbp_p2  = np.linspace(78, 105, p2) + np.random.normal(0, 3.0, p2)
    motion_p2 = np.abs(np.random.normal(loc=0.8, scale=0.4, size=p2))

    # ── PHASE 3: Critical (1320 to 2100 seconds) ──
    p3 = total_seconds - p1 - p2
    hr_p3   = np.linspace(130, 48, p3) + np.random.normal(0, 5.0, p3)
    spo2_p3 = np.linspace(86, 80,  p3) + np.random.normal(0, 1.5, p3)
    sbp_p3  = np.linspace(165, 85, p3) + np.random.normal(0, 6.0, p3)
    dbp_p3  = np.linspace(105, 55, p3) + np.random.normal(0, 4.0, p3)
    motion_p3 = np.abs(np.random.normal(loc=0.5, scale=0.3, size=p3))

    # ── COMBINE ALL PHASES ──
    hr     = np.concatenate([hr_p1,     hr_p2,     hr_p3])
    spo2   = np.concatenate([spo2_p1,   spo2_p2,   spo2_p3])
    sbp    = np.concatenate([sbp_p1,    sbp_p2,    sbp_p3])
    dbp    = np.concatenate([dbp_p1,    dbp_p2,    dbp_p3])
    motion = np.concatenate([motion_p1, motion_p2, motion_p3])

    # ── ROAD BUMPS every ~2 minutes ──
    bump_times = np.arange(120, total_seconds, 120)
    for t in bump_times:
        dur = np.random.randint(2, 6)
        end = min(t + dur, total_seconds)
        motion[t:end] += np.random.uniform(2.0, 4.5, end - t)

    # ── CLIP to physiological limits ──
    hr   = np.clip(hr,   20,  220)
    spo2 = np.clip(spo2, 60,  100)
    sbp  = np.clip(sbp,  60,  220)
    dbp  = np.clip(dbp,  40,  140)

    # ── GROUND TRUTH LABELS ──
    # 0 = normal, 1 = distress
    # We know this because we designed the phases
    labels = np.concatenate([
        np.zeros(p1),
        np.ones(p2),
        np.ones(p3)
    ])

    df = pd.DataFrame({
        "timestamp":  timestamps,
        "patient_id": patient_id,
        "hr":         np.round(hr,     1),
        "spo2":       np.round(spo2,   1),
        "sbp":        np.round(sbp,    1),
        "dbp":        np.round(dbp,    1),
        "motion":     np.round(motion, 3),
        "true_label": labels.astype(int)
    })

    return df


def generate_all_patients(n_patients=4):
    seeds = [42, 7, 13, 99]
    all_dfs = []

    for i in range(n_patients):
        pid = "P{:02d}".format(i + 1)
        df  = generate_patient_data(
            patient_id=pid,
            duration_minutes=35,
            seed=seeds[i]
        )
        all_dfs.append(df)
        print("Generated {}: {} rows | distress rows: {}".format(
            pid, len(df), int(df["true_label"].sum())
        ))

    combined = pd.concat(all_dfs, ignore_index=True)

    os.makedirs("data", exist_ok=True)
    combined.to_csv("data/raw_vitals.csv", index=False)
    print("\nSaved --> data/raw_vitals.csv ({} total rows)".format(len(combined)))
    return combined


if __name__ == "__main__":
    df = generate_all_patients()
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nBasic stats:")
    print(df[["hr", "spo2", "sbp", "dbp", "motion"]].describe().round(2))