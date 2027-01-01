import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

DATA_DIR = "data_cache"
SIGNALS_FILE = os.path.join(DATA_DIR, "bidmc_01_Signals.csv")
NUMERICS_FILE = os.path.join(DATA_DIR, "bidmc_01_Numerics.csv")
os.makedirs("figures", exist_ok=True)

# 1. Load data
signals = pd.read_csv(SIGNALS_FILE)
signals.columns = signals.columns.str.strip()
numerics = pd.read_csv(NUMERICS_FILE)
numerics.columns = numerics.columns.str.strip()

time = signals["Time [s]"].to_numpy()
pleth = signals["PLETH"].to_numpy()
fs = 1.0 / np.median(np.diff(time))

# 2. Filter & peak detection
b, a = butter(3, [0.5 / (0.5 * fs), 5.0 / (0.5 * fs)], btype="band")
pleth_filt = filtfilt(b, a, pleth)
peaks, _ = find_peaks(pleth_filt, distance=int(0.35 * fs), prominence=0.3 * np.std(pleth_filt))

peak_times = time[peaks]
rr = np.diff(peak_times)
ibi_times = peak_times[1:]
inst_bpm = 60.0 / rr

# Raw HRV
sdnn_raw = np.std(rr, ddof=1) * 1000.0
rmssd_raw = np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0

# 3. Simple physiological & step-change outlier mask
valid = (rr >= 0.35) & (rr <= 1.50)
rel_jump = np.abs(np.diff(rr, prepend=rr[0])) / np.maximum(rr, 1e-6)
valid = valid & (rel_jump <= 0.30)

rr_clean = rr[valid]
sdnn_clean = np.std(rr_clean, ddof=1) * 1000.0
rmssd_clean = np.sqrt(np.mean(np.diff(rr_clean) ** 2)) * 1000.0

print(f"Total IBIs: {len(rr)} | Flagged outliers: {int((~valid).sum())} ({(~valid).mean()*100:.2f}%)")
print(f"HRV (raw)   -> SDNN: {sdnn_raw:.2f} ms, RMSSD: {rmssd_raw:.2f} ms")
print(f"HRV (clean) -> SDNN: {sdnn_clean:.2f} ms, RMSSD: {rmssd_clean:.2f} ms")

# 4. Time-aligned comparison against Numerics PULSE & HR
num_t = numerics["Time [s]"].to_numpy()
ppg_interp = np.interp(num_t, ibi_times, inst_bpm)

for col in ["PULSE", "HR"]:
    if col in numerics.columns:
        ref = numerics[col].to_numpy()
        mask = ~np.isnan(ref)
        err = ppg_interp[mask] - ref[mask]
        mae = np.mean(np.abs(err))
        rmse = np.sqrt(np.mean(err ** 2))
        corr = np.corrcoef(ppg_interp[mask], ref[mask])[0, 1]
        print(f"vs {col:5s} -> MAE: {mae:.2f} BPM | RMSE: {rmse:.2f} BPM | r: {corr:.3f} | Bias: {np.mean(err):+.2f}")

# 5. Plot time-aligned agreement & Bland-Altman
ref_pulse = numerics["PULSE"].to_numpy()
mask = ~np.isnan(ref_pulse)
bias = np.mean(ppg_interp[mask] - ref_pulse[mask])
diff = ppg_interp[mask] - ref_pulse[mask]
mean_pair = 0.5 * (ppg_interp[mask] + ref_pulse[mask])
loa = 1.96 * np.std(diff, ddof=1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
ax1.plot(num_t[mask], ref_pulse[mask], label="Reference PULSE", linewidth=1.2)
ax1.plot(num_t[mask], ppg_interp[mask], label="PPG Peak BPM", linewidth=1.0, alpha=0.85)
ax1.set_title("bidmc_01 — Time-Aligned Heart Rate")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("BPM")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.scatter(mean_pair, diff, s=12, alpha=0.6)
ax2.axhline(bias, color="k", linestyle="--", label=f"Bias ({bias:+.2f})")
ax2.axhline(bias + loa, color="r", linestyle=":", label=f"+1.96 SD ({bias+loa:+.2f})")
ax2.axhline(bias - loa, color="r", linestyle=":", label=f"-1.96 SD ({bias-loa:+.2f})")
ax2.set_title("Bland–Altman (PPG − PULSE)")
ax2.set_xlabel("Mean BPM")
ax2.set_ylabel("Difference (BPM)")
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8)

plt.tight_layout()
plt.savefig("figures/day3_bpm_agreement.png", dpi=150)

# 6. Plot IBI outliers
plt.figure(figsize=(11, 3.6))
plt.plot(ibi_times, rr * 1000.0, linewidth=0.9, label="IBI (ms)")
plt.scatter(ibi_times[~valid], rr[~valid] * 1000.0, color="red", s=25, label="Flagged Outlier")
plt.title("bidmc_01 — Inter-Beat Intervals & Flagged Artifacts")
plt.xlabel("Time (s)")
plt.ylabel("IBI (ms)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/day3_ibi_outliers.png", dpi=150)
print("Saved figures/day3_bpm_agreement.png and figures/day3_ibi_outliers.png")
