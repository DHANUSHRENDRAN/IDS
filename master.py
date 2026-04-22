import sys, time, json, threading
from pathlib import Path

BASE          = r"D:\Final year project\intrusion_system\Rough\intrusion_system"
OUTPUT_FOLDER = BASE + r"\output"
TARGET_SR     = 16000   # YAMNet needs 16kHz


def extract_audio(video_path, out_wav):
    """
    Extract audio from video, PROPERLY resample to 16kHz, save as wav.
    Uses av to decode + librosa to resample — fixes the duration mismatch bug.
    """
    try:
        import av, numpy as np, soundfile as sf

        container   = av.open(video_path)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)

        if audio_stream is None:
            print("[master] No audio stream found in video")
            return False

        orig_sr = audio_stream.codec_context.sample_rate
        print(f"[master] Audio stream found — original SR: {orig_sr}Hz")

        samples = []
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SR)

        for frame in container.decode(audio_stream):
            resampled = resampler.resample(frame)
            for rf in resampled:
                arr = rf.to_ndarray()[0]   # mono → 1D
                samples.append(arr.astype(np.float32))

        container.close()

        if not samples:
            print("[master] No audio samples decoded")
            return False

        audio = np.concatenate(samples)

        # normalize
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio = audio / peak

        sf.write(out_wav, audio, TARGET_SR)
        duration = len(audio) / TARGET_SR
        print(f"[master] Audio extracted OK — {duration:.1f}s at {TARGET_SR}Hz")
        return True

    except Exception as e:
        print(f"[master] Audio extract failed: {e}")
        return False


def run_module(script, extra_args):
    import subprocess
    cmd = [sys.executable, script] + extra_args
    subprocess.run(cmd, check=False)


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def main():
    print("\n" + "="*55)
    print("  MULTI-MODAL THREAT DETECTION  —  master.py")
    print("="*55)

    video_path = input("\nEnter video path  : ").strip().strip('"')
    geo_input  = input("Enter geo CSV path (leave blank to skip) : ").strip().strip('"')

    if not Path(video_path).exists():
        print(f"[master] Video not found: {video_path}")
        return

    Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

    raw  = Path(video_path).stem
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)[:20].strip("_") or "output"

    out_video = str(Path(OUTPUT_FOLDER) / f"{stem}_result.mp4")
    out_wav   = str(Path(OUTPUT_FOLDER) / f"{stem}_audio.wav")
    v_json    = str(Path(OUTPUT_FOLDER) / "_vision_result.json")
    a_json    = str(Path(OUTPUT_FOLDER) / "_audio_result.json")
    g_json    = str(Path(OUTPUT_FOLDER) / "_geo_result.json")

    print(f"\n[master] Video : {Path(video_path).name}")
    audio_ok = extract_audio(video_path, out_wav)

    print(f"\n[master] Starting all modules in parallel ...\n")
    t_start  = time.time()
    v_result = {}
    a_result = {}
    g_result = {}

    def _vision():
        nonlocal v_result
        run_module("run_vision.py", [
            "--input",  video_path,
            "--output", out_video,
            "--result", v_json
        ])
        v_result = _read_json(v_json, {"detected":[],"weapon_found":False,"frames":0,"time":0})

    def _audio():
        nonlocal a_result
        if not audio_ok or not Path(out_wav).exists():
            a_result = {"events":[],"alarm":False}
            return
        run_module("audio.py", ["--input", out_wav, "--result", a_json])
        a_result = _read_json(a_json, {"events":[],"alarm":False})

    def _geo():
        nonlocal g_result
        if not geo_input or not Path(geo_input).exists():
            g_result = {"events":[],"alarm":False}
            return
        run_module("geo.py", ["--input", geo_input, "--result", g_json])
        g_result = _read_json(g_json, {"events":[],"alarm":False})

    threads = [threading.Thread(target=f) for f in (_vision, _audio, _geo)]
    for t in threads: t.start()
    for t in threads: t.join()

    elapsed = time.time() - t_start

    print("\n" + "="*55)
    print("  DETECTION SUMMARY")
    print("="*55)
    print(f"  Total time       : {elapsed:.1f}s")
    print(f"  Frames processed : {v_result.get('frames','?')}")

    labels = v_result.get("detected", [])
    print(f"  Vision detected  : {', '.join(sorted(labels)) if labels else 'nothing'}")
    print(f"  Vision weapons   : {'detected' if v_result.get('weapon_found') else 'none'}")

    a_events = a_result.get("events", [])
    print(f"  Audio events     : {', '.join(a_events) if a_events else 'none'}")

    g_events = g_result.get("events", [])
    print(f"  Geo events       : {', '.join(g_events) if g_events else 'none'}")

    alarm = (v_result.get("weapon_found") or
    a_result.get("alarm")        or
    g_result.get("alarm"))

    print("="*55)
    if alarm:
        print("\n  *** HIGH RISK ALARM — MULTI-MODAL THREAT CONFIRMED ***")
    else:
        print("\n  No high-risk threats detected.")

    print(f"\n[master] Video saved : {out_video}\n")


if __name__ == "__main__":
    main()