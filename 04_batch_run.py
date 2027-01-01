import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

DATA_DIR = "data_cache"
os.makedirs("figures", exist_ok=True)

signal_files = sorted(glob.glob(os.path.join(DATA_DIR, "bidmc_*_Signals.csv")))
rows = []

for sig_path in signal_files:
    rec_id = os.path.basename(sig_path).split("_Signals.csv")[0]
    num_path = sig_path.replace("_Signals.csv", "_Numerics.csv")

    signals = pd.read_csv(sig_path)
    signals.columns = signals.columns.str.strip()
    time = signals["Time [s]"].to_numpy()
    pleth = signals["PLETH"].to_numpy()
    fs = 1.0 / np.median(np.diff(time))

    # Interpolate any NaNs before zero-phase filtering
    if np.isnan(pleth).any():
        valid_idx = ~np.isnan(pleth)
        pleth = np.interp(time, time[valid_idx], pleth[valid_idx])

    b, a = butter(3, [0.5 / (0.5 * fs), 5.0 / (0.5 * fs)], btype="band")
    pleth_filt = filtfilt(b, a, pleth)
    peaks, _ = find_peaks(pleth_filt, distance=int(0.35 * fs), prominence=0.3 * np.std(pleth_filt))

    rr = np.diff(time[peaks])
    inst_bpm = 60.0 / rr
    valid = (rr >= 0.35) & (rr <= 1.50)
    rel_jump = np.abs(np.diff(rr, prepend=rr[0])) / np.maximum(rr, 1e-6)
    valid = valid & (rel_jump <= 0.30)
    rr_clean = rr[valid]

    ref_pulse = np.nan
    if os.path.exists(num_path):
        numerics = pd.read_csv(num_path)
        numerics.columns = numerics.columns.str.strip()
        if "PULSE" in numerics.columns:
            ref_pulse = float(np.nanmean(numerics["PULSE"].to_numpy()))

    mean_bpm = float(np.mean(inst_bpm))
    rows.append({
        "record": rec_id,
        "peaks": len(peaks),
        "outlier_pct": float((~valid).mean() * 100.0),
        "ppg_bpm": mean_bpm,
        "ref_pulse": ref_pulse,
        "abs_err": abs(mean_bpm - ref_pulse) if not np.isnan(ref_pulse) else np.nan,
        "sdnn_clean_ms": float(np.std(rr_clean, ddof=1) * 1000.0) if len(rr_clean) > 1 else np.nan,
        "rmssd_clean_ms": float(np.sqrt(np.mean(np.diff(rr_clean) ** 2)) * 1000.0) if len(rr_clean) > 2 else np.nan,
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv("figures/day4_bidmc_summary.csv", index=False)
print("\nSaved figures/day4_bidmc_summary.csv")
