"""
audio.py  —  YAMNet audio classifier
======================================
Downloads YAMNet once (~13MB), cached forever.

Install:
    py -3.12 -m pip install tensorflow tensorflow-hub soundfile librosa requests pandas setuptools numpy

Run standalone:
    py -3.12 audio.py --input audio.wav
"""

import os, argparse, json
from pathlib import Path
import numpy as np

os.environ["TF_ENABLE_ONEDNN_OPTS"]   = "0"
os.environ["TFHUB_CACHE_DIR"]         = r"C:\Users\dhanu\yamnet_cache"
os.environ["TFHUB_DOWNLOAD_PROGRESS"] = "1"

SAMPLE_RATE = 16000

TARGETS = {
    "GunFire": [
        "Gunshot, gunfire", "Machine gun", "Fusillade",
        "Artillery fire", "Cap gun"
    ],
    "Explosion": [
        "Explosion", "Fireworks", "Burst, pop", "Boom"
    ],
    "Drone": [
        "Engine", "Vehicle", "Car", "Truck", "Motorcycle",
        "Bus", "Train", "Emergency vehicle", "Siren"
    ],
    "HumanSpeech": [
        "Speech", "Conversation", "Shout", "Screaming", "Whispering"
    ],
    "Drone sound": [
        "Helicopter", "Aircraft", "Fixed-wing aircraft, airplane",
        "Propeller, airscrew", "Buzz"
    ],
}

ALARM_GROUPS = {"GunFire", "Explosion"}


def _load_yamnet():
    import tensorflow_hub as hub
    print("[audio] Loading YAMNet (first run downloads ~13MB, cached after) ...")
    model = hub.load("https://tfhub.dev/google/yamnet/1")
    print("[audio] YAMNet ready")
    return model


def _load_class_names():
    try:
        import requests, pandas as pd
        from io import StringIO
        url  = ("https://raw.githubusercontent.com/tensorflow/models"
                "/master/research/audioset/yamnet/yamnet_class_map.csv")
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        df   = pd.read_csv(StringIO(resp.text))
        names = list(df["display_name"])
        print(f"[audio] {len(names)} class names loaded")
        return names
    except Exception as e:
        print(f"[audio] Class names unavailable: {e}")
        return []


def predict(wav_path, yamnet, class_names):
    import librosa
    wav, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    wav    = wav.astype(np.float32)
    if len(wav) == 0:
        return "Others", 0.0, {}
    mx = np.max(np.abs(wav))
    if mx > 0:
        wav = wav / mx

    scores, _, _ = yamnet(wav)
    mean_scores  = scores.numpy().mean(axis=0)   # (521,)

    name_to_idx = {n: i for i, n in enumerate(class_names)}

    agg = {}
    for grp, names in TARGETS.items():
        idxs = [name_to_idx[n] for n in names if n in name_to_idx]
        agg[grp] = float(np.max(mean_scores[np.array(idxs)])) if idxs else 0.0

    sorted_groups       = sorted(agg.items(), key=lambda x: -x[1])
    best_label, best_sc = sorted_groups[0]
    second_sc           = sorted_groups[1][1] if len(sorted_groups) > 1 else 0.0
    gap                 = best_sc - second_sc

    if best_sc < 0.10:
        final_label = "Others"
    elif gap >= 0.05:
        final_label = best_label
    elif best_sc >= 0.12:
        final_label = best_label
    else:
        final_label = "Others"

    return final_label, best_sc, agg


def run(args):
    if not Path(args.input).exists():
        print(f"[audio] Input not found: {args.input}")
        _save(args.result, [], False)
        return

    yamnet      = _load_yamnet()
    class_names = _load_class_names()
    
    # Warm up YAMNet
    yamnet(np.zeros(SAMPLE_RATE, dtype=np.float32))

    print(f"[audio] Analyzing {Path(args.input).name} in real-time chunks ...")
    
    import av
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    
    # Track overall best scores
    overall_best_label = "Others"
    overall_best_sc = 0.0
    all_events = set()
    alarm_triggered = False

    try:
        container = av.open(str(args.input))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        
        if not audio_stream:
            print("[audio] No audio track found.")
            _save(args.result, [], False)
            container.close()
            return

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        
        chunk_samples = []
        samples_needed = SAMPLE_RATE  # 1-second chunk
        
        for frame in container.decode(audio_stream):
            for rf in resampler.resample(frame):
                chunk_samples.append(rf.to_ndarray()[0].astype("float32"))
                
            # Flatten buffer
            if chunk_samples:
                flat_buffer = np.concatenate(chunk_samples)
            else:
                continue

            if len(flat_buffer) >= samples_needed:
                # We have a 1-second chunk, evaluate it
                wav = flat_buffer[:samples_needed]
                chunk_samples = [flat_buffer[samples_needed:]] # Keep remainder
                
                # Normalize chunk
                mx = np.max(np.abs(wav))
                if mx > 0.001:  # Only if it's not silent
                    wav = wav / mx
                else:
                    continue
                    
                scores, _, _ = yamnet(wav)
                mean_scores  = scores.numpy().mean(axis=0)

                agg = {}
                for grp, names in TARGETS.items():
                    idxs = [name_to_idx[n] for n in names if n in name_to_idx]
                    agg[grp] = float(np.max(mean_scores[np.array(idxs)])) if idxs else 0.0

                sorted_groups = sorted(agg.items(), key=lambda x: -x[1])
                best_label, best_sc = sorted_groups[0]
                second_sc = sorted_groups[1][1] if len(sorted_groups) > 1 else 0.0
                gap = best_sc - second_sc

                final_label = "Others"
                if best_sc >= 0.12 or gap >= 0.05:
                    final_label = best_label
                if best_sc < 0.10:
                    final_label = "Others"
                
                if final_label != "Others":
                    print(f"[audio] Chunk detected: {final_label}  (score {best_sc:.4f})", flush=True)
                    all_events.add(final_label)
                    
                    if best_sc > overall_best_sc:
                        overall_best_label = final_label
                        overall_best_sc = best_sc
                    
                    if final_label in ALARM_GROUPS and not alarm_triggered:
                        alarm_triggered = True
                        print(f"[audio] *** ALARM — {final_label} detected ***", flush=True)

        container.close()
    except Exception as e:
        print(f"[audio] Stream error: {e}")

    events = list(all_events)
    print(f"[audio] Final detection : {overall_best_label} (peak score {overall_best_sc:.4f})")
    _save(args.result, events, alarm_triggered)


def _save(path, events, alarm):
    if path:
        with open(path, "w") as f:
            json.dump({"events": events, "alarm": alarm}, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True)
    ap.add_argument("--result", default=None)
    run(ap.parse_args())












# """
# audio.py  —  YAMNet audio classifier via tensorflow_hub
# =========================================================
# Downloads YAMNet once (~13MB), cached forever at yamnet_cache folder.
# Your local audio_model.pb is incomplete (no weights) — hub version is correct.

# Install:
#     py -3.12 -m pip install tensorflow tensorflow-hub soundfile librosa requests pandas setuptools numpy
# """

# import os, argparse, json
# from pathlib import Path
# import numpy as np

# os.environ["TF_ENABLE_ONEDNN_OPTS"]   = "0"
# os.environ["TFHUB_CACHE_DIR"]         = r"C:\Users\dhanu\yamnet_cache"
# os.environ["TFHUB_DOWNLOAD_PROGRESS"] = "1"

# SAMPLE_RATE = 16000

# TARGETS = {
#     "GunFire": [
#         "Gunshot, gunfire", "Machine gun", "Fusillade",
#         "Artillery fire", "Cap gun"
#     ],
#     "Explosion": [
#         "Explosion", "Fireworks", "Burst, pop", "Boom"
#     ],
#     "Vehicle": [
#         "Engine", "Vehicle", "Car", "Truck", "Motorcycle",
#         "Bus", "Train", "Emergency vehicle", "Siren"
#     ],
#     "HumanSpeech": [
#         "Speech", "Conversation", "Shout", "Screaming", "Whispering"
#     ],
#     "DroneLike": [
#         "Helicopter", "Aircraft", "Fixed-wing aircraft, airplane",
#         "Propeller, airscrew", "Buzz"
#     ],
# }

# ALARM_GROUPS = {"GunFire", "Explosion"}


# def _load_yamnet():
#     import tensorflow_hub as hub
#     print("[audio] Loading YAMNet (downloads once ~13MB, cached after) ...")
#     model = hub.load("https://tfhub.dev/google/yamnet/1")
#     print("[audio] YAMNet ready")
#     return model


# def _load_class_names():
#     try:
#         import requests, pandas as pd
#         from io import StringIO
#         url  = ("https://raw.githubusercontent.com/tensorflow/models"
#                 "/master/research/audioset/yamnet/yamnet_class_map.csv")
#         resp = requests.get(url, timeout=10)
#         resp.raise_for_status()
#         df   = pd.read_csv(StringIO(resp.text))
#         names = list(df["display_name"])
#         print(f"[audio] {len(names)} class names loaded")
#         return names
#     except Exception as e:
#         print(f"[audio] Class names unavailable: {e}")
#         return []


# def predict(wav_path, yamnet, class_names):
#     import librosa

#     wav, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
#     wav    = wav.astype(np.float32)
#     if len(wav) == 0:
#         return "Others", 0.0, {}

#     mx = np.max(np.abs(wav))
#     if mx > 0:
#         wav = wav / mx

#     scores, _, _ = yamnet(wav)
#     mean_scores  = scores.numpy().mean(axis=0)   # (521,)

#     name_to_idx = {n: i for i, n in enumerate(class_names)}

#     agg = {}
#     for grp, names in TARGETS.items():
#         idxs = [name_to_idx[n] for n in names if n in name_to_idx]
#         agg[grp] = float(np.max(mean_scores[np.array(idxs)])) if idxs else 0.0

#     sorted_groups       = sorted(agg.items(), key=lambda x: -x[1])
#     best_label, best_sc = sorted_groups[0]
#     second_sc           = sorted_groups[1][1] if len(sorted_groups) > 1 else 0.0
#     gap                 = best_sc - second_sc

#     if best_sc < 0.10:
#         final_label = "Others"
#     elif gap >= 0.05:
#         final_label = best_label
#     elif best_sc >= 0.12:
#         final_label = best_label
#     else:
#         final_label = "Others"

#     return final_label, best_sc, agg


# def run(args):
#     if not Path(args.input).exists():
#         print(f"[audio] WAV not found: {args.input}")
#         _save(args.result, [], False)
#         return

#     yamnet      = _load_yamnet()
#     class_names = _load_class_names()

#     # warm up
#     yamnet(np.zeros(SAMPLE_RATE, dtype=np.float32))

#     print(f"[audio] Analyzing {Path(args.input).name} ...")
#     label, score, group_scores = predict(args.input, yamnet, class_names)

#     print(f"[audio] Detected : {label}  (score {score:.4f})")
#     print("[audio] All groups:")
#     for grp, sc in sorted(group_scores.items(), key=lambda x: -x[1]):
#         marker = "  <-- detected" if grp == label else ""
#         print(f"         {grp:<15}  {sc:.4f}{marker}")

#     events = [label] if label != "Others" else []
#     alarm  = label in ALARM_GROUPS
#     _save(args.result, events, alarm)

#     if alarm:
#         print(f"[audio] *** ALARM — {label} detected ***")


# def _save(path, events, alarm):
#     if path:
#         with open(path, "w") as f:
#             json.dump({"events": events, "alarm": alarm}, f)


# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--input",  required=True)
#     ap.add_argument("--result", default=None)
#     run(ap.parse_args())
# # audio.py  —  YAMNet audio classifier  (Python 3.12 + TensorFlow 2.x)
# # =====================================================================
# # Run standalone:
# #     python audio.py --input audio.wav

# # Called by master.py automatically.

# # Install:
# #     pip install tensorflow soundfile numpy librosa av
# # """

# # import argparse, json
# # from pathlib import Path
# # import numpy as np

# # BASE             = r"D:\Final year project\intrusion_system\Rough\intrusion_system"
# # AUDIO_MODEL_PATH = BASE + r"\models\audio_model.pb"

# # THREAT_LABELS = {
# #     "Gunshot, gunfire":      "gunshot",
# #     "Machine gun":           "gunshot",
# #     "Artillery fire":        "explosion",
# #     "Explosion":             "explosion",
# #     "Burst, pop":            "explosion",
# #     "Car":                   "vehicle",
# #     "Truck":                 "vehicle",
# #     "Engine":                "vehicle",
# #     "Motor vehicle (road)":  "vehicle",
# #     "Motorcycle":            "vehicle",
# #     "Footsteps":             "footstep",
# #     "Walk, footsteps":       "footstep",
# #     "Run":                   "footstep",
# #     "Screaming":             "human_distress",
# #     "Helicopter":            "aircraft",
# # }

# # ALARM_LABELS   = {"gunshot", "explosion"}
# # CONF_THRESHOLD = 0.25
# # SAMPLE_RATE    = 16000


# # def run(args):
# #     import tensorflow as tf
# #     import soundfile as sf

# #     if not Path(AUDIO_MODEL_PATH).exists():
# #         print(f"[audio] Model not found: {AUDIO_MODEL_PATH}")
# #         _save(args.result, [], False)
# #         return

# #     if not Path(args.input).exists():
# #         print(f"[audio] WAV not found: {args.input}")
# #         _save(args.result, [], False)
# #         return

# #     print("[audio] Loading YAMNet model ...")
# #     model = tf.saved_model.load(AUDIO_MODEL_PATH)

# #     # get inference function
# #     if hasattr(model, "signatures") and "serving_default" in model.signatures:
# #         infer = model.signatures["serving_default"]
# #         use_signature = True
# #     else:
# #         infer = model
# #         use_signature = False

# #     # get class names
# #     class_names = _get_class_names(model)

# #     # load audio
# #     print(f"[audio] Reading {Path(args.input).name} ...")
# #     audio, sr = sf.read(args.input, dtype="float32")
# #     if audio.ndim > 1:
# #         audio = audio.mean(axis=1)
# #     if sr != SAMPLE_RATE:
# #         audio = _resample(audio, sr, SAMPLE_RATE)

# #     waveform = tf.constant(audio, dtype=tf.float32)

# #     # run inference
# #     if use_signature:
# #         output = infer(waveform=waveform)
# #         # find scores tensor — largest last dim
# #         scores = None
# #         for key, val in output.items():
# #             if val.shape[-1] > 100:
# #                 scores = val.numpy()
# #                 break
# #         if scores is None:
# #             scores = list(output.values())[0].numpy()
# #     else:
# #         result = model(waveform)
# #         if isinstance(result, (list, tuple)):
# #             scores = result[0].numpy()
# #         else:
# #             scores = result.numpy()

# #     # scores: [frames, 521]
# #     if scores.ndim == 1:
# #         scores = scores[np.newaxis, :]

# #     event_set = set()
# #     for frame_scores in scores:
# #         top_idx  = int(np.argmax(frame_scores))
# #         top_conf = float(frame_scores[top_idx])
# #         if top_conf < CONF_THRESHOLD:
# #             continue
# #         label = class_names[top_idx] if top_idx < len(class_names) else ""
# #         for yl, tl in THREAT_LABELS.items():
# #             if yl.lower() in label.lower() or label.lower() in yl.lower():
# #                 event_set.add(tl)
# #                 break

# #     all_events = sorted(event_set)
# #     alarm      = bool(event_set & ALARM_LABELS)
# #     _save(args.result, all_events, alarm)

# #     print(f"[audio] Events : {', '.join(all_events) if all_events else 'none'}")
# #     if alarm:
# #         print(f"[audio] *** ALARM — {', '.join(event_set & ALARM_LABELS)} ***")


# # def _get_class_names(model):
# #     # try model's own class map
# #     try:
# #         path = model.class_map_path().numpy().decode()
# #         names = _read_csv(path)
# #         if names:
# #             return names
# #     except Exception:
# #         pass
# #     # fallback — download from GitHub
# #     try:
# #         import urllib.request, csv, io
# #         url = ("https://raw.githubusercontent.com/tensorflow/models"
# #                "/master/research/audioset/yamnet/yamnet_class_map.csv")
# #         with urllib.request.urlopen(url, timeout=10) as r:
# #             content = r.read().decode()
# #         reader = csv.reader(io.StringIO(content))
# #         next(reader)
# #         return [row[2] for row in reader]
# #     except Exception:
# #         return []


# # def _read_csv(path):
# #     import csv
# #     try:
# #         with open(path) as f:
# #             reader = csv.reader(f)
# #             next(reader)
# #             return [row[2] for row in reader]
# #     except Exception:
# #         return []


# # def _resample(audio, orig_sr, target_sr):
# #     try:
# #         import librosa
# #         return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
# #     except ImportError:
# #         x_old = np.linspace(0, 1, len(audio))
# #         x_new = np.linspace(0, 1, int(len(audio) * target_sr / orig_sr))
# #         return np.interp(x_new, x_old, audio).astype(np.float32)


# # def _save(path, events, alarm):
# #     if path:
# #         with open(path, "w") as f:
# #             json.dump({"events": events, "alarm": alarm}, f)


# # if __name__ == "__main__":
# #     ap = argparse.ArgumentParser()
# #     ap.add_argument("--input",  required=True)
# #     ap.add_argument("--result", default=None)
# #     run(ap.parse_args())