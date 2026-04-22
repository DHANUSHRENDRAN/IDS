# 🛡️ MSDAS — Multi-Modal Security & Detection Alert System

An advanced intrusion detection system that analyzes video, audio, and seismic data using AI/ML models to detect security threats and send real-time alerts to Android devices.

## Features

- **Multi-Modal Analysis**: Combines video (YOLO object detection), audio (YAMNet anomaly detection), and geophone/seismic data
- **Real-Time Alerts**: Sends critical notifications to Android devices via Ntfy, bypassing Do Not Disturb
- **Web Dashboard**: Responsive HTML/CSS/JS interface for uploading and monitoring analysis
- **Parallel Processing**: Efficient background processing of multiple data streams
- **Cloudflare Tunneling**: Secure global access to your local server

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/DHANUSHRENDRAN/IDS.git
   cd IDS
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the models (excluded from repo due to size):
   - Place your trained models in the `models/` directory
   - Required: `rgb_model.pt`, `weapon_model.pt`, `best_ir.onnx`, `audio_model.pb`, etc.

## Usage

### Start the Server
```bash
python server.py
```

### Create Secure Tunnel (Optional)
```bash
./cloudflared.exe tunnel --url http://localhost:5000
```

### Android Alerts Setup
1. Download and install `IntrusionAlert.apk` on your Android device
2. Open the app and subscribe to topic: `msdas_intrusion`
3. The app will receive real-time alerts even when locked/screen off

### Web Dashboard
- Open `http://localhost:5000` (or your tunnel URL)
- Upload video files for analysis
- Monitor real-time processing logs via Server-Sent Events

## Project Structure

```
├── server.py              # Main Flask backend server
├── index.html             # Web dashboard UI
├── requirements.txt       # Python dependencies
├── SETUP.txt              # Quick setup guide
├── master.py              # CLI analysis tool
├── run_vision.py          # Video/ML analysis module
├── audio.py               # Audio analysis module
├── geo.py                 # Geophone data analysis
├── models/                # AI model weights (excluded from repo)
├── static/                # Web assets (HTML, JS, icons)
└── output/                # Generated analysis data
```

## Dependencies

- Flask: Web server
- OpenCV, PyTorch, Ultralytics YOLO: Computer vision
- TensorFlow, Librosa: Audio processing
- NumPy, SciPy, Scikit-learn: Data processing
- Requests: HTTP client for alerts
- Ntfy: Push notification service

## License

[Add your license here]

## Contributing

[Add contribution guidelines]