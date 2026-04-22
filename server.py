"""
server.py  —  Intrusion Detection Web Server + Android APK Alerts
==============================================================

FOLDER STRUCTURE:
    E:\tmp\
        server.py           ← this file
        index.html
        IntrusionAlert.apk  ← Android app!
        models\
            rgb_model.pt
            ...
        output\

SETUP (one time):
    pip install requests

RUN (2 terminals):
    Terminal 1:  py -3.11 server.py
    Terminal 2:  .\cloudflared.exe tunnel --url http://localhost:5000

PHONE ALERTS SETUP:
    1. Your phone will download the APK directly from the dashboard!
    2. Open your phone's browser, go to:
       https://your-cloudflare-url.com/download-app
    3. Install the app, click '+' button at bottom right, and "Subscribe to topic"
    4. Enter topic name: msdas_intrusion
"""

import json, os, threading, subprocess, sys, time, uuid
from pathlib import Path
from flask import Flask, request, Response, send_from_directory, jsonify

app        = Flask(__name__, static_folder=".")
BASE       = Path(__file__).parent
PYTHON     = [sys.executable]
OUTPUT_DIR = BASE / "output"

# ══════════════════════════════════════════════════════════════════════════════
#  ▶  ALERT CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# Ntfy is a real background service. We post alerts here, your phone wakes up.
# Topic must match what you enter in the Android App.
NTFY_TOPIC = "msdas_intrusion"
NTFY_URL   = f"https://ntfy.sh/{NTFY_TOPIC}"

SCRIPT_DIR = BASE   # same folder as server.py

# ══════════════════════════════════════════════════════════════════════════════
#  SEND ALERT TO ANDROID APP (Works even when phone is locked/screen off)
# ══════════════════════════════════════════════════════════════════════════════

def trigger_alert(data: dict):
    """
    Sends the push notification to the Ntfy Android app.
    """
    import requests
    title = data.get("title", "SECURITY ALERT")
    body  = data.get("body", "Threat detected by MSDAS.")
    # HTTP headers must be ASCII-only — strip emoji, keep in body only
    title_ascii = title.encode("ascii", errors="ignore").decode("ascii").strip()
    if not title_ascii:
        title_ascii = "MSDAS ALARM"
    headers = {
        "Title":    title_ascii,
        "Priority": "5",
        "Tags":     "warning,rotating_light,sos"
    }
    print(f"[ALERTS] >>> Sending push to {NTFY_URL}", flush=True)
    print(f"[ALERTS] >>> Title: {title}", flush=True)
    print(f"[ALERTS] >>> Body: {body[:80]}", flush=True)
    try:
        response = requests.post(NTFY_URL, data=body.encode('utf-8'), headers=headers, timeout=10)
        print(f"[ALERTS] >>> HTTP Status: {response.status_code}", flush=True)
        if response.status_code == 200:
            print(f"[ALERTS] ✓ SUCCESS — Alert pushed to phone! (Topic: {NTFY_TOPIC})", flush=True)
        else:
            print(f"[ALERTS] ✗ FAILED — HTTP {response.status_code}: {response.text}", flush=True)
    except Exception as e:
        print(f"[ALERTS] ✗ NETWORK ERROR: {e}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def extract_audio(video_path, out_wav):
    try:
        import av, soundfile as sf, numpy as np
        container    = av.open(str(video_path))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if not audio_stream:
            return False
        samples, resampler = [], av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for frame in container.decode(audio_stream):
            for rf in resampler.resample(frame):
                samples.append(rf.to_ndarray()[0].astype("float32"))
        container.close()
        if not samples:
            return False
        audio = np.concatenate(samples)
        peak  = max(abs(audio.max()), abs(audio.min()), 1e-6)
        if peak > 1.0:
            audio = audio / peak
        sf.write(str(out_wav), audio, 16000)
        return True
    except:
        return False

def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except:
        return default

def run_script(name, args, log_fn):
    proc = subprocess.Popen(
        PYTHON + [str(SCRIPT_DIR / name)] + args,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1
    )
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log_fn(line)
    proc.wait()


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES — Static files
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(str(BASE), "index.html")

# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES — Mobile App Setup
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/download-app")
def download_app():
    """
    Directly serve the Android APK package so the user can easily install it on their phone!
    If they load it from browser, we give them a gorgeous page that initiates the download and gives instructions.
    """
    html = f"""<!DOCTYPE html>
<html><head>
<meta charset='UTF-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<meta name='theme-color' content='#FF5500'>
<title>Install MSDAS Alert App</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:system-ui,sans-serif;background:#0a0a14;color:#f9fafb;
       display:flex;align-items:center;justify-content:center;
       min-height:100vh;flex-direction:column;padding:20px;text-align:center}}
  .card{{background:#111827;border:1px solid #1f2937;border-radius:20px;
        padding:32px 24px;max-width:360px;width:100%}}
  .icon{{font-size:64px;margin-bottom:16px}}
  h1{{font-size:22px;font-weight:700;color:#FF5500;margin-bottom:10px}}
  p{{font-size:14px;color:#9ca3af;line-height:1.7;margin-bottom:20px}}
  .btn{{display:block;padding:16px;background:#FF5500;border-radius:12px;
       color:white;font-size:16px;font-weight:700;text-decoration:none;margin-bottom:20px}}
  .steps{{text-align:left;font-size:13px;color:#9ca3af;line-height:2.2;background:#1a2234;padding:15px;border-radius:12px;}}
  .steps b{{color:#f9fafb;font-size:14px;display:inline-block;margin-bottom:5px}}
  .tip{{background:#1f2937;border-radius:10px;padding:14px;font-size:12px;
       color:#6b7280;margin-top:16px;text-align:left;line-height:1.6}}
  .code{{padding:6px;background:#000;color:#00E57A;font-family:monospace;border-radius:6px;font-size:15px;letter-spacing:1px;text-align:center;display:block;margin:5px 0}}
</style>
</head><body>
<div class='card'>
  <div class='icon'>🛡</div>
  <h1>MSDAS Alert System</h1>
  <p>Native Android APK with SOS alarm override. Wakes up the screen 24/7.</p>
  <a href='/get-apk' class='btn'>📲 Download APK File</a>
  <div class='steps'>
    <b>How to Setup:</b><br>
    1. Click Download APK above and install it.<br>
    2. Open the App and click the <b>(+)</b> button.<br>
    3. Select <b>Subscribe to topic</b>.<br>
    4. Type the exact word below:<br>
    <div class='code'>{NTFY_TOPIC}</div>
    5. Hit subscribe! You're fully connected.
  </div>
  <div class='tip'>
    💡 Test the connection instantly on your PC by clicking the green EXECUTE button.
  </div>
</div>
</body></html>"""
    return html, 200, {'Content-Type': 'text/html'}


@app.route("/get-apk")
def get_apk():
    """Serves the actual Android `.apk` file."""
    return send_from_directory(str(BASE), "IntrusionAlert.apk", as_attachment=True, download_name="IntrusionAlert.apk")


@app.route("/api/test-alert", methods=["POST"])
def api_test_alert():
    """Hit this endpoint to test push without running actual detection."""
    trigger_alert({
        "title": "🧪 TEST — MSDAS SYSTEM",
        "body": "Android Push notifications are working perfectly! You will receive alerts here.",
    })
    return jsonify({"status": "test alert sent to Android app"})


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS ROUTE
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/analyze", methods=["POST"])
def analyze():
    video = request.files.get("video")
    geo   = request.files.get("geo")
    if not video:
        return Response("No video", status=400)

    OUTPUT_DIR.mkdir(exist_ok=True)
    raw        = Path(video.filename).stem
    stem       = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)[:20].strip("_") or "out"
    video_path = OUTPUT_DIR / f"{stem}_input{Path(video.filename).suffix}"
    out_video  = OUTPUT_DIR / f"{stem}_result.mp4"
    out_wav    = OUTPUT_DIR / f"{stem}_audio.wav"
    v_json     = OUTPUT_DIR / "_v.json"
    a_json     = OUTPUT_DIR / "_a.json"
    g_json     = OUTPUT_DIR / "_g.json"

    video.save(str(video_path))
    geo_path = None
    if geo and geo.filename:
        geo_path = OUTPUT_DIR / f"{stem}_geo.csv"
        geo.save(str(geo_path))

# for f in [v_json, a_json, g_json]:
#     f.unlink(missing_ok=True)

    def generate():
        def sse(msg, t="log"):
            return f"data: {json.dumps({'type':t,'msg':msg})}\n\n"

        yield sse(f"Video  : {video.filename}")
        yield sse("Starting all modules in parallel ...")

        t0       = time.time()
        v_result = {}; a_result = {}; g_result = {}
        buf = []; lock = threading.Lock()

        def log(msg):
            with lock: buf.append(msg)

        def _vision():
            log("── [VISION] loading models ...")
            run_script("run_vision.py", [
                "--input",  str(video_path),
                "--output", str(out_video),
                "--result", str(v_json)
            ], log)
            v_result.update(read_json(v_json, {"detected": [], "weapon_found": False, "frames": 0}))
            det = ", ".join(v_result.get("detected", [])) or "nothing"
            log(f"── [VISION] done  →  {det}")
            if v_result.get("weapon_found"):
                log("── [VISION] *** WEAPON DETECTED ***")

        def _audio():
            log("── [AUDIO] loading YAMNet ...")
            run_script("audio.py", ["--input", str(video_path), "--result", str(a_json)], log)
            a_result.update(read_json(a_json, {"events": [], "alarm": False}))
            ev = ", ".join(a_result.get("events", [])) or "nothing"
            log(f"── [AUDIO] done  →  {ev}")
            if a_result.get("alarm"):
                log("── [AUDIO] *** ALARM TRIGGERED ***")

        def _geo():
            if not geo_path or not Path(str(geo_path)).exists():
                log("── [GEO]   skipped"); return
            log("── [GEO]   reading signal ...")
            run_script("geo.py", ["--input", str(geo_path), "--result", str(g_json)], log)
            g_result.update(read_json(g_json, {"events": [], "alarm": False}))
            ev = ", ".join(g_result.get("events", [])) or "nothing"
            log(f"── [GEO]   done  →  {ev}")
            if g_result.get("alarm"):
                log("── [GEO]   *** ALARM TRIGGERED ***")

        threads = [threading.Thread(target=f) for f in (_vision, _audio, _geo)]
        for t in threads: t.start()

        sent = 0
        realtime_alert_sent = False

        while any(t.is_alive() for t in threads):
            with lock:
                new = buf[sent:]; sent = len(buf)
            for m in new:
                yield sse(m)
            time.sleep(0.25)
        for t in threads: t.join()
        with lock:
            for m in buf[sent:]:
                yield sse(m)

        elapsed = round(time.time() - t0, 1)

        v_list = v_result.get("detected") or []
        w_found = v_result.get("weapon_found", False)
        a_list = a_result.get("events") or []
        g_list = g_result.get("events") or []

        mods = 0
        if v_list: mods += 1
        if a_list: mods += 1
        if g_list: mods += 1

        high_risk_audio = any(x in ["GunFire", "Explosion"] for x in a_list)
        med_classes = {"soldier", "camouflage_soldier", "military_vehicle", "military_artillery", "animal", "truck"}
        has_med_class = any(x.lower() in med_classes for x in v_list)

        level_str = "CLEAR"
        if w_found or high_risk_audio or mods == 3:
            level_str = "HIGH RISK"
        elif has_med_class or mods == 2:
            level_str = "MEDIUM RISK"
        elif mods == 1:
            level_str = "SUSPICIOUS"

        print(f"[DEBUG] counts = {mods}, w={w_found}, a={high_risk_audio}")
        print(f"[DEBUG] fusion level = {level_str}")

        if level_str != "CLEAR":
            yield sse("══════════════════════════════════════")
            yield sse(f"*** {level_str} — THREAT ALERT TRIGGERED")
            yield sse("══════════════════════════════════════")

            try:
                det_str   = ", ".join(str(d) for d in v_list)
                audio_str = ", ".join(str(a) for a in a_list)
                geo_str   = ", ".join(str(g) for g in g_list)

                payload_body = (
                    f"Weapon: {'YES ⚠' if w_found else 'NO'}\n"
                    + (f"Vision: {det_str}\n"   if det_str   else "")
                    + (f"Audio: {audio_str}\n"  if audio_str else "")
                    + (f"Geo: {geo_str}"         if geo_str   else "")
                )

                alert_thread = threading.Thread(
                    target=trigger_alert,
                    args=({"title": f"🚨 {level_str} ALARM", "body": payload_body},),
                    daemon=False
                )
                alert_thread.start()
                yield sse("Phone Alert dispatched to Android App!")
            except Exception as e:
                print(f"[ALERTS] CRASH during payload build: {e}")
                yield sse(f"Phone Alert failed: {e}")
        else:
            yield sse("Analysis complete — system CLEAR")

        result = {
            "frames":          v_result.get("frames", 0),
            "time":            elapsed,
            "vision_detected": v_list,
            "weapon_found":    w_found,
            "audio_events":    a_list,
            "geo_events":      g_list,
            "level":           level_str,
            "alarm":           level_str == "HIGH RISK",
        }
        yield f"data: {json.dumps({'type':'result','data':result})}\n\n"
        yield f"data: {json.dumps({'type':'done'})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# ══════════════════════════════════════════════════════════════════════════════
#  STARTUP
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  MSDAS — Intrusion Detection  |  Web Server")
    print("=" * 60)
    print("  ► Native Android APK system active.")
    print("  ► Mobile alert topic:", NTFY_TOPIC)
    print()
    print("  To install the App to your phone, open:")
    print("  http://localhost:5000/download-app")
    print("=" * 60)
    print()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)