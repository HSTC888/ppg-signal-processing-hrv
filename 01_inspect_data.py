import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = "data_cache"
SIGNALS_FILE = os.path.join(DATA_DIR, "bidmc_01_Signals.csv")
NUMERICS_FILE = os.path.join(DATA_DIR, "bidmc_01_Numerics.csv")

os.makedirs("figures", exist_ok=True)

# Load CSVs and strip leading spaces from column names
signals = pd.read_csv(SIGNALS_FILE)
signals.columns = signals.columns.str.strip()

numerics = pd.read_csv(NUMERICS_FILE)
numerics.columns = numerics.columns.str.strip()

print("Signals columns:", signals.columns.tolist())
print("Signals shape:", signals.shape)
print("Numerics columns:", numerics.columns.tolist())
print("Numerics shape:", numerics.shape)

# Sampling rate from Time [s] column
time = signals["Time [s]"].values
fs = 1.0 / np.median(np.diff(time))
print(f"Estimated sampling frequency: {fs:.2f} Hz")
print(f"Total duration: {time[-1] - time[0]:.1f} seconds")

# Inspect PLETH (PPG) channel
pleth = signals["PLETH"].values
nan_count = int(np.isnan(pleth).sum())
print(f"PLETH NaN count: {nan_count} ({nan_count / len(pleth) * 100:.2f}%)")
print(
    f"PLETH min/max/mean/std: "
    f"{np.nanmin(pleth):.3f} / {np.nanmax(pleth):.3f} / "
    f"{np.nanmean(pleth):.3f} / {np.nanstd(pleth):.3f}"
)

# Preview reference HR/PULSE from Numerics
print("\nFirst 5 rows of Numerics (reference):")
print(numerics.head())

# Plot the first 20 seconds of raw PLETH
seconds_to_plot = 20
mask = time <= (time[0] + seconds_to_plot)

plt.figure(figsize=(11, 3.8))
plt.plot(time[mask], pleth[mask], linewidth=1.0)
plt.title(f"bidmc_01 — Raw PLETH (First {seconds_to_plot}s at {fs:.0f} Hz)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/day1_raw_pleth.png", dpi=150)
print("\nSaved figures/day1_raw_pleth.png")
