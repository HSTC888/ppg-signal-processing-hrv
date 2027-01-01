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

# 2. Zero-phase Butterworth bandpass filter (0.5 - 5.0 Hz)
lowcut, highcut = 0.5, 5.0
order = 3
nyquist = 0.5 * fs
b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype="band")
pleth_filt = filtfilt(b, a, pleth)

# 3. Systolic peak detection
# Min distance ~0.35s allows up to ~171 BPM without double-counting dicrotic notches
min_distance = int(0.35 * fs)
prominence = 0.3 * np.std(pleth_filt)
peaks, properties = find_peaks(pleth_filt, distance=min_distance, prominence=prominence)

peak_times = time[peaks]
rr_intervals = np.diff(peak_times)  # seconds between consecutive beats
inst_bpm = 60.0 / rr_intervals

# 4. Summary metrics (PPG-derived)
mean_bpm = float(np.mean(inst_bpm))
sdnn_ms = float(np.std(rr_intervals, ddof=1) * 1000.0)
rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_intervals) ** 2)) * 1000.0)

print(f"Detected peaks: {len(peaks)}")
print(f"PPG Mean BPM: {mean_bpm:.2f}")
print(f"PPG SDNN: {sdnn_ms:.2f} ms")
print(f"PPG RMSSD: {rmssd_ms:.2f} ms")

# Compare against Numerics PULSE reference (mean over recording)
if "PULSE" in numerics.columns:
    ref_pulse = numerics["PULSE"].dropna().to_numpy()
    print(f"Reference PULSE mean: {np.mean(ref_pulse):.2f} BPM | Abs diff: {abs(mean_bpm - np.mean(ref_pulse)):.2f} BPM")

# 5. Plot 20s comparison: Raw vs Filtered + Peaks
t_max = time[0] + 20.0
m_sig = time <= t_max
m_pk = (peak_times >= time[0]) & (peak_times <= t_max)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax1.plot(time[m_sig], pleth[m_sig], linewidth=1.0, label="Raw PLETH")
ax1.set_title("bidmc_01 — Raw vs. Bandpass-Filtered PLETH (0.5–5 Hz)")
ax1.set_ylabel("Raw Amplitude")
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper right")

ax2.plot(time[m_sig], pleth_filt[m_sig], linewidth=1.0, label="Filtered PLETH")
ax2.plot(peak_times[m_pk], pleth_filt[peaks[m_pk]], "ro", markersize=4, label="Detected Peaks")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Filtered Amplitude")
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig("figures/day2_filtered_peaks.png", dpi=150)
print("Saved figures/day2_filtered_peaks.png")
