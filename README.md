# PPG vs. ECG Signal Processing & HRV Validation Pipeline

An automated Python signal-processing pipeline that filters photoplethysmography (PPG/PLETH) waveforms, detects systolic peaks, and validates derived heart rate and heart rate variability (HRV) metrics against reference ECG lead II annotations across **PhysioNet BIDMC** records (`bidmc_01`–`bidmc_05`).

## Key Figure: `bidmc_02` Failure-Mode Audit
![ECG vs PPG peak comparison on bidmc_02](figures/05_bidmc02_ecg_vs_ppg.png)

On `bidmc_02`, a static-prominence global threshold produced **752 PPG peaks vs. 732 ECG peaks** (+1 to +5 extra peaks/min). These false-positive detections split inter-beat intervals (IBIs) and artificially inflated `RMSSD`.

## Pipeline Overview
1. **Preprocessing (`src/02_filter_and_peaks.py`):** Zero-phase Butterworth bandpass filter (0.5–5 Hz) to remove baseline wander and high-frequency noise.
2. **Peak Detection:** Static-prominence peak detection via `scipy.signal.find_peaks`.
3. **Validation & HRV (`src/03_validate_hrv.py`):** IBI outlier rejection, `SDNN` / `RMSSD` computation, and BPM agreement (MAE, RMSE, Bland-Altman bias) vs. ECG lead II.
4. **Batch Evaluation (`src/04_batch_run.py`):** Aggregates metrics across `bidmc_01`–`bidmc_05` into `results/bidmc_summary.csv`.
5. **Failure-Mode Audit (`src/audit_bidmc02.py`):** Isolates and plots PPG overcounting against reference ECG annotations.

## Setup & Usage
Raw PhysioNet BIDMC waveform files are excluded from this repository (`data_cache/`).

```bash
pip install -r requirements.txt
python src/04_batch_run.py
python src/audit_bidmc02.py