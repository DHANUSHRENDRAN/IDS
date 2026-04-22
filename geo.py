"""
geo.py  —  Geophone Signal Classifier
=======================================
Matches training exactly:
  - SR = 1000 Hz
  - Butterworth bandpass 1-200Hz order 4
  - Window = 500 samples (0.5s), hop = 250 (50% overlap)
  - 18 features same as training
  - Random Forest, classes: Human=0, Vehicle=1, Background=2

Run:
    py -3.12 geo.py --input seismic_human.csv

Install:
    py -3.12 -m pip install numpy pandas scikit-learn scipy
"""

import argparse, json
from pathlib import Path
import numpy as np

import os
BASE           = str(Path(__file__).parent)
GEO_MODEL_PATH = os.path.join(BASE, "models", "geo_model.pkl")

GEO_CLASSES   = ["Human", "Vehicle", "Background"]
ALARM_CLASSES = {"Human", "Vehicle"}
CONF_THRESHOLD = 0.40   # RF rarely exceeds 0.5 on geophone — 0.40 is correct

SR          = 1000   # Hz
WINDOW_SIZE = 500    # samples — 0.5 seconds
STEP_SIZE   = 250    # 50% overlap


# ── Bandpass filter — exactly as training ─────────────────────────────────────

def bandpass(signal, lowcut=1.0, highcut=200.0, fs=SR, order=4):
    from scipy.signal import butter, filtfilt
    nyq  = fs / 2.0
    low  = lowcut  / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal).astype(np.float32)


# ── 18 Feature extractor — matches training exactly ───────────────────────────

def extract_features(window: np.ndarray, sr: int = SR) -> np.ndarray:
    from scipy.stats import kurtosis, skew
    from scipy.signal import welch

    eps = 1e-10
    n   = len(window)

    # ── time domain ──────────────────────────────────────────────
    rms          = float(np.sqrt(np.mean(window ** 2)))
    peak         = float(np.max(np.abs(window)))
    crest_factor = float(peak / (rms + eps))
    kurt         = float(kurtosis(window))
    skewness     = float(skew(window))
    zcr          = float(np.sum(np.diff(np.sign(window)) != 0) / n)
    energy       = float(np.sum(window ** 2))

    # ── frequency domain ─────────────────────────────────────────
    freqs, psd = welch(window, fs=sr, nperseg=min(256, n))
    total      = float(np.sum(psd)) + eps

    def band_power(flo, fhi):
        idx = np.where((freqs >= flo) & (freqs < fhi))[0]
        return float(np.sum(psd[idx])) if len(idx) > 0 else 0.0

    low_band     = band_power(1,   10)
    human_band   = band_power(10,  50)
    vehicle_band = band_power(50, 200)

    spec_centroid = float(np.sum(freqs * psd) / total)
    spec_spread   = float(np.sqrt(np.sum(((freqs - spec_centroid) ** 2) * psd) / total))
    peak_freq     = float(freqs[np.argmax(psd)])

    cum          = np.cumsum(psd)
    rolloff_idx  = np.searchsorted(cum, 0.85 * cum[-1])
    spec_rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    # cadence via autocorrelation (rhythmic frequency of footsteps)
    autocorr = np.correlate(window - window.mean(), window - window.mean(), mode="full")
    autocorr = autocorr[len(autocorr) // 2:]   # keep positive lags
    autocorr = autocorr / (autocorr[0] + eps)
    # find first peak after lag 50 (ignore very short lags)
    min_lag = int(sr * 0.1)   # 100ms minimum period
    max_lag = int(sr * 2.0)   # 2s maximum period
    search  = autocorr[min_lag: min(max_lag, len(autocorr))]
    if len(search) > 2:
        peaks = np.where((search[1:-1] > search[:-2]) &
                         (search[1:-1] > search[2:]))[0] + 1
        if len(peaks) > 0:
            best_lag = peaks[0] + min_lag
            cadence_hz = float(sr / best_lag)
        else:
            cadence_hz = 0.0
    else:
        cadence_hz = 0.0

    log_rms    = float(np.log10(rms    + eps))
    log_peak   = float(np.log10(peak   + eps))
    log_energy = float(np.log10(energy + eps))

    return np.array([
        rms, peak, crest_factor, kurt, skewness, zcr, energy,
        low_band, human_band, vehicle_band,
        spec_centroid, spec_spread, peak_freq, spec_rolloff,
        cadence_hz, log_rms, log_peak, log_energy
    ], dtype=np.float32)


# ── Signal loader ─────────────────────────────────────────────────────────────

def _load_signal(csv_path):
    import pandas as pd
    df     = pd.read_csv(csv_path, header=None)
    signal = df.iloc[:, -1].values.astype(np.float32)
    return signal   # raw — bandpass applied after


def _save(path, events, alarm):
    if path:
        with open(path, "w") as f:
            json.dump({"events": events, "alarm": alarm}, f)


# ── Main ──────────────────────────────────────────────────────────────────────

def run(args):
    import pickle

    if not Path(GEO_MODEL_PATH).exists():
        print(f"[geo] Model not found: {GEO_MODEL_PATH}")
        _save(args.result, [], False); return

    if not Path(args.input).exists():
        print(f"[geo] CSV not found: {args.input}")
        _save(args.result, [], False); return

    print("[geo] Loading model ...")
    with open(GEO_MODEL_PATH, "rb") as f:
        pkg = pickle.load(f)

    model   = pkg["model"]
    scaler  = pkg["scaler"]
    classes = pkg.get("class_names", GEO_CLASSES)
    print(f"[geo] {pkg.get('model_name','RF')} | Classes: {classes}")

    print(f"[geo] Reading {Path(args.input).name} ...")
    raw = _load_signal(args.input)
    print(f"[geo] Samples: {len(raw)}  (~{len(raw)/SR:.1f}s)")

    # apply bandpass filter — same as training
    print("[geo] Applying bandpass filter (1-200Hz) ...")
    signal = bandpass(raw)

    event_counts = {}   # class → count of windows above threshold
    window_count = 0

    for start in range(0, len(signal) - WINDOW_SIZE, STEP_SIZE):
        window = signal[start: start + WINDOW_SIZE]
        feats  = extract_features(window, SR)
        scaled = scaler.transform(feats[np.newaxis, :])
        probs  = model.predict_proba(scaled)[0]
        cls_id = int(np.argmax(probs))
        conf   = float(probs[cls_id])
        name   = classes[cls_id] if cls_id < len(classes) else str(cls_id)
        window_count += 1

        if conf >= CONF_THRESHOLD and name != "Background":
            event_counts[name] = event_counts.get(name, 0) + 1

    print(f"[geo] Windows processed: {window_count}")

    # only report if detected in >5% of windows (reduces false positives)
    #min_windows = max(1, int(window_count * 0.05))
    
    min_windows = 2   # for testing, set to 1 — change to 5% in production
    event_set = {k for k, v in event_counts.items() if v > 0}
    #event_set   = {k for k, v in event_counts.items() if v >= min_windows}

    all_events = sorted(event_set)
    alarm      = bool(event_set & ALARM_CLASSES)
    _save(args.result, all_events, alarm)

    print(f"[geo] Detection counts: {event_counts}")
    print(f"[geo] Events : {', '.join(all_events) if all_events else 'none'}")
    if alarm:
        print(f"[geo] *** ALARM — {', '.join(event_set & ALARM_CLASSES)} detected ***")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True)
    ap.add_argument("--result", default=None)
    run(ap.parse_args())



# """
# geo.py  —  Geophone Signal Classifier
# =======================================
# Model: Random Forest  |  Features: 18  |  Classes: Human, Vehicle, Background

# Run standalone:
#     py -3.12 geo.py --input seismic_human.csv

# Install:
#     py -3.12 -m pip install numpy pandas scikit-learn scipy
# """

# import argparse, json
# from pathlib import Path
# import numpy as np

# BASE           = r"D:\Final year project\intrusion_system\Rough\intrusion_system"
# GEO_MODEL_PATH = BASE + r"\models\geo_model.pkl"

# # Classes from model — exactly as stored
# GEO_CLASSES   = ["Human", "Vehicle", "Background"]
# ALARM_CLASSES = {"Human", "Vehicle"}   # both are threats
# CONF_THRESHOLD = 0.40

# # Signal sampling rate (check your training script — typical geo SR)
# SIGNAL_SR   = 1000    # Hz — change if your geo sensor uses different SR
# WINDOW_SEC  = 2.0     # seconds per window
# STEP_SEC    = 1.0     # step between windows

# WINDOW_SIZE = int(SIGNAL_SR * WINDOW_SEC)   # samples per window
# STEP_SIZE   = int(SIGNAL_SR * STEP_SEC)


# # ── 18 Feature extractor — matches training exactly ───────────────────────────

# def extract_features(window: np.ndarray, sr: int = SIGNAL_SR) -> np.ndarray:
#     """
#     Computes the exact 18 features the model was trained on:
#     RMS, Peak, Crest Factor, Kurtosis, Skewness, ZCR, Energy,
#     Low Band, Human Band, Vehicle Band, Spectral Centroid,
#     Spectral Spread, Peak Frequency, Spectral Rolloff,
#     Cadence Hz, Log RMS, Log Peak, Log Energy
#     """
#     from scipy.stats import kurtosis, skew
#     from scipy.signal import welch

#     eps = 1e-10
#     n   = len(window)

#     # ── time domain ──────────────────────────────────────────────
#     rms         = float(np.sqrt(np.mean(window ** 2)))
#     peak        = float(np.max(np.abs(window)))
#     crest_factor= float(peak / (rms + eps))
#     kurt        = float(kurtosis(window))
#     skewness    = float(skew(window))
#     zcr         = float(np.sum(np.diff(np.sign(window)) != 0) / n)
#     energy      = float(np.sum(window ** 2))

#     # ── frequency domain via Welch PSD ───────────────────────────
#     freqs, psd = welch(window, fs=sr, nperseg=min(256, n))
#     total_power = np.sum(psd) + eps

#     def band_power(flo, fhi):
#         idx = np.where((freqs >= flo) & (freqs < fhi))[0]
#         return float(np.sum(psd[idx])) if len(idx) > 0 else 0.0

#     low_band     = band_power(1,   10)    # Low Band (1-10Hz)
#     human_band   = band_power(10,  50)    # Human Band (10-50Hz)
#     vehicle_band = band_power(50, 200)    # Vehicle Band (50-200Hz)

#     # spectral centroid
#     spec_centroid= float(np.sum(freqs * psd) / total_power)

#     # spectral spread
#     spec_spread  = float(np.sqrt(np.sum(((freqs - spec_centroid) ** 2) * psd) / total_power))

#     # peak frequency
#     peak_freq    = float(freqs[np.argmax(psd)])

#     # spectral rolloff (85% power)
#     cumsum = np.cumsum(psd)
#     rolloff_idx  = np.searchsorted(cumsum, 0.85 * cumsum[-1])
#     spec_rolloff = float(freqs[min(rolloff_idx, len(freqs)-1)])

#     # cadence — dominant low-freq oscillation in 1-5Hz
#     cadence_idx  = np.where((freqs >= 1) & (freqs <= 5))[0]
#     cadence_hz   = float(freqs[cadence_idx[np.argmax(psd[cadence_idx])]]) if len(cadence_idx) > 0 else 0.0

#     # log features
#     log_rms      = float(np.log10(rms    + eps))
#     log_peak     = float(np.log10(peak   + eps))
#     log_energy   = float(np.log10(energy + eps))

#     return np.array([
#         rms, peak, crest_factor, kurt, skewness, zcr, energy,
#         low_band, human_band, vehicle_band,
#         spec_centroid, spec_spread, peak_freq, spec_rolloff,
#         cadence_hz, log_rms, log_peak, log_energy
#     ], dtype=np.float32)


# # ── Signal loader ─────────────────────────────────────────────────────────────

# def _load_signal(csv_path):
#     import pandas as pd
#     df     = pd.read_csv(csv_path, header=None)
#     signal = df.iloc[:, -1].values.astype(np.float32)
#     return signal   # keep raw — do NOT clip to 0-1, features need real values


# # ── JSON saver ────────────────────────────────────────────────────────────────

# def _save(path, events, alarm):
#     if path:
#         with open(path, "w") as f:
#             json.dump({"events": events, "alarm": alarm}, f)


# # ── Main ──────────────────────────────────────────────────────────────────────

# def run(args):
#     import pickle

#     if not Path(GEO_MODEL_PATH).exists():
#         print(f"[geo] Model not found: {GEO_MODEL_PATH}")
#         _save(args.result, [], False); return

#     if not Path(args.input).exists():
#         print(f"[geo] CSV not found: {args.input}")
#         _save(args.result, [], False); return

#     print("[geo] Loading model ...")
#     with open(GEO_MODEL_PATH, "rb") as f:
#         pkg = pickle.load(f)

#     model   = pkg["model"]
#     scaler  = pkg["scaler"]
#     classes = pkg.get("class_names", GEO_CLASSES)
#     print(f"[geo] Model: {pkg.get('model_name','?')}  |  Classes: {classes}")

#     print(f"[geo] Reading {Path(args.input).name} ...")
#     signal = _load_signal(args.input)
#     print(f"[geo] Signal samples: {len(signal)}  (~{len(signal)/SIGNAL_SR:.1f}s at {SIGNAL_SR}Hz)")

#     event_set    = set()
#     window_count = 0

#     for start in range(0, len(signal) - WINDOW_SIZE, STEP_SIZE):
#         window = signal[start: start + WINDOW_SIZE]
#         feats  = extract_features(window, SIGNAL_SR)       # (18,)
#         feats  = scaler.transform(feats[np.newaxis, :])    # scale same as training

#         probs  = model.predict_proba(feats)[0]
#         cls_id = int(np.argmax(probs))
#         conf   = float(probs[cls_id])
#         name   = classes[cls_id] if cls_id < len(classes) else str(cls_id)

#         window_count += 1

#         if conf >= CONF_THRESHOLD and name != "Background":
#             event_set.add(name)

#     print(f"[geo] Windows processed: {window_count}")

#     all_events = sorted(event_set)
#     alarm      = bool(event_set & ALARM_CLASSES)
#     _save(args.result, all_events, alarm)

#     print(f"[geo] Events : {', '.join(all_events) if all_events else 'none'}")
#     if alarm:
#         print(f"[geo] *** ALARM — {', '.join(event_set & ALARM_CLASSES)} detected ***")


# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--input",  required=True)
#     ap.add_argument("--result", default=None)
#     run(ap.parse_args())