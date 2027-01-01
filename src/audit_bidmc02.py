import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

sig = pd.read_csv(os.path.join("data_cache", "bidmc_02_Signals.csv"))
sig.columns = sig.columns.str.strip()
t = sig["Time [s]"].to_numpy()
pleth = sig["PLETH"].to_numpy()
ecg = sig["II"].to_numpy()
fs = 1.0 / np.median(np.diff(t))

# Bandpass PLETH (same as pipeline) and ECG (wider QRS band)
b_p, a_p = butter(3, [0.5 / (0.5 * fs), 5.0 / (0.5 * fs)], btype="band")
pleth_f = filtfilt(b_p, a_p, np.nan_to_num(pleth))

b_e, a_e = butter(3, [1.0 / (0.5 * fs), 20.0 / (0.5 * fs)], btype="band")
ecg_f = filtfilt(b_e, a_e, np.nan_to_num(ecg))

p_peaks, _ = find_peaks(pleth_f, distance=int(0.35 * fs), prominence=0.3 * np.std(pleth_f))
e_peaks, _ = find_peaks(ecg_f, distance=int(0.35 * fs), prominence=0.5 * np.std(ecg_f))

# Compare counts & rough BPM over full recording
dur_min = (t[-1] - t[0]) / 60.0
print(f"ECG peaks: {len(e_peaks)} (~{len(e_peaks)/dur_min:.2f}/min) | PPG peaks: {len(p_peaks)} (~{len(p_peaks)/dur_min:.2f}/min)")

# Plot a 15s window where PPG IBIs look weird
rr = np.diff(t[p_peaks])
bad_idx = np.where((rr < 0.35) | (rr > 1.5))[0]
t0 = t[p_peaks[bad_idx[0]]] - 3.0 if len(bad_idx) else t[0] + 60.0
m = (t >= t0) & (t <= t0 + 15.0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
ep = e_peaks[(t[e_peaks] >= t0) & (t[e_peaks] <= t0 + 15.0)]
pp = p_peaks[(t[p_peaks] >= t0) & (t[p_peaks] <= t0 + 15.0)]

ax1.plot(t[m], ecg_f[m], lw=0.9, label="ECG II (filtered)")
ax1.plot(t[ep], ecg_f[ep], "k^", ms=5, label="ECG peaks")
ax1.set_ylabel("ECG II")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

ax2.plot(t[m], pleth_f[m], lw=0.9, label="PLETH (filtered)")
ax2.plot(t[pp], pleth_f[pp], "ro", ms=4, label="PPG peaks")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("PLETH")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/day5_bidmc02_ecg_vs_ppg.png", dpi=150)
print("Saved figures/day5_bidmc02_ecg_vs_ppg.png")

edges = np.arange(t[0], t[-1] + 60.0, 60.0)
for start, end in zip(edges[:-1], edges[1:]):
    e_cnt = np.sum((t[e_peaks] >= start) & (t[e_peaks] < end))
    p_cnt = np.sum((t[p_peaks] >= start) & (t[p_peaks] < end))
    print(f"{start:5.0f}-{end:5.0f}s | ECG: {e_cnt:3d} | PPG: {p_cnt:3d} | diff: {p_cnt - e_cnt:+3d}")
