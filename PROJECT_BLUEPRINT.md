# 🛡️ MSDAS — Multi-Modal Security & Detection Alert System
## Project Blueprint & Documentation

Welcome to the MSDAS Architecture documentation. This file serves as the single source of truth for the project's structure, workflows, and requirements following the transition from our legacy Web Push (VAPID) codebase to the native **Android APK (Ntfy)** infrastructure.

---

### 📂 Directory Structure (E:\tmp\)

Below is the clean and updated folder blueprint. All legacy test files (`kk.html`, `old_server.py`) and redundant technology footprints (`generate_vapid.py`, Service Workers, Web Manifests) have been securely purged.

```text
E:\tmp\
│
├── server.py             # 🟢 MAIN BACKEND & WEB SERVER: Flask app handling analysis & mobile API push 
├── index.html            # 🟢 MAIN FRONTEND UI: Responsive Web Dashboard (HTML/CSS/JS combo) handles drag-and-drop & streaming
├── SETUP.txt             # 🟢 SETUP GUIDE: Quick-reference instructions for installation & execution
├── PROJECT_BLUEPRINT.md  # 🟢 THIS FILE: Project documentation and structure overview
│
├── IntrusionAlert.apk    # 📱 ANDROID APP: Native Ntfy wrapper for max-priority SOS background notifications
├── cloudflared.exe       # 🌐 TUNNEL UTILITY: Exposes your localhost secure tunnel for mobile access/download globally
│
├── master.py             # ⚙️ CLI TOOL: Optional command-line tool allowing terminal-based analysis testing
├── run_vision.py         # 🧠 ML MODULE 1: Video analytics & object/weapon detection (YOLO/Torch)
├── audio.py              # 🧠 ML MODULE 2: Sound analytics (YAMNet) for anomaly detection 
├── geo.py                # 🧠 ML MODULE 3: Geophone / Seismic activity CSV data analyzer
│
├── models/               # 📦 MODEL WEIGHTS: Checkpoints & .pb/.pt/.onnx files for ML models
│   ├── (rgb_model, weapon_model, best_ir, audio_model, geo_model)
│
└── output/               # 📂 GENERATED DATA: Temporary audio extracts, processed videos, and analysis .json records
```

---

### ⚙️ How It Works (Execution Flow)

The system works by combining multiple layers of physical event metrics (Video/Vision + Audio/Acoustics + Geophone/Seismic signals) using parallel processing.

#### Step 1: User Upload
- The dashboard (`index.html`) running on your laptop accepts a **Video Stream (.mp4)** to analyze, and an **(Optional) Geophone CSV log**. 

#### Step 2: Parallel Processing (Backend)
- Flask (`server.py`) splits the data.
- It triggers a background thread to extract a 16kHz audio `.wav` from the video.
- **Three independent processes start strictly parallel**:
  1. `run_vision.py`: Analyzes video frames.
  2. `audio.py`: Runs YAMNet on the extracted audio.
  3. `geo.py`: Checks the amplitude values in the CSV.
- The processes report live metadata back into JSON stores (`_v.json`, `_a.json`, `_g.json`).

#### Step 3: Streamed Server-Sent Events (SSE)
- To ensure a non-blocking UI without browser crashing, `server.py` emits asynchronous SSE lines (Server-Sent Events) dynamically feeding the dashboard the text logs exactly as they are calculated.

#### Step 4: Native SOS Notification Delivery
- If ANY of the deep-learning models (`audio`, `vision`, `geo`) outputs a flag evaluated as `alarm: True` (e.g. `weapon_found` or a gunshot event):
- The `trigger_alert()` method is executed securely.
- Using Ntfy's pub/sub paradigm (`msdas_intrusion` topic), a `Priority 5` (Critical override) HTTP Request is dispatched.
- **The Installed Android APK** intercepts this trigger from its background runner, unconditionally waking up your device display and triggering a loud ringing alarm overriding Do Not Disturb modes.

---

### 📦 System Requirements & Dependencies
Before deployment, Python 3.11 should be present with the following environment requirements: 
- `flask` — Lightweight robust web server hosting the dashboard & API.
- `requests` — Lightweight networking protocol dependency used for issuing the APK API push payloads.
- `av`, `soundfile`, `librosa`, `numpy` — Systematically required inside `server.py` and `master.py` to seamlessly decode, resample, and convert video audio feeds directly into raw acoustic components properly.

To install everything cleanly:
```bash
pip install flask requests av soundfile numpy librosa
```

---

### 🗑️ Cleanup Note
All logic surrounding Service Worker PWAs (offline manifest caches, raw push notification web API) has systematically been eradicated for maximum robustness via Ntfy APIs. The folder is fully clean, leaving zero UI functional differences.
