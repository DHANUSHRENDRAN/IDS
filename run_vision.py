"""
run_vision.py  —  Vision pipeline
RGB (.pt)  |  IR (.onnx)  |  Weapon (.pt)

Run standalone:
    python run_vision.py

Or called by master.py automatically.

Install:
    pip install ultralytics opencv-python numpy onnxruntime
"""

import argparse, json, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import cv2, numpy as np
from ultralytics import YOLO
import onnxruntime as ort

import os
# ── Paths ─────────────────────────────────────────────────────────────────────

BASE          = str(Path(__file__).parent)
RGB_MODEL     = os.path.join(BASE, "models", "rgb_model.pt")
WEAPON_MODEL  = os.path.join(BASE, "models", "weapon_model.pt")
IR_MODEL      = os.path.join(BASE, "models", "best_ir.onnx")
OUTPUT_FOLDER = os.path.join(BASE, "output")

# ── Classes ───────────────────────────────────────────────────────────────────

RGB_CLASSES    = ["soldier","camouflage_soldier","military_vehicle",
                "military_artillery","drone","animal"]

IR_CLASSES     = ["military_vehicle", "animal", "soldier"]  # 0=car,1=dog,2=human

WEAPON_CLASSES = ["knife","rifle","pistol","grenade","person"]

RGB_WEAPON_CHECK = {"soldier","camouflage_soldier","animal"}
IR_WEAPON_CHECK  = {"soldier"}

RGB_CONF    = 0.45
IR_CONF     = 0.45
WEAPON_CONF = 0.50
NIGHT_THR   = 60
IR_RATIO    = 1.8

# ── Data ──────────────────────────────────────────────────────────────────────

class ThreatLevel(Enum):
    CLEAR=0; LOW=1; MEDIUM=2; HIGH=3; CRITICAL=4

@dataclass
class Box:
    x1:float; y1:float; x2:float; y2:float
    @property
    def area(self): return max(0,self.x2-self.x1)*max(0,self.y2-self.y1)

@dataclass
class Det:
    cls:str; conf:float; box:Box
    tid:Optional[int]=None; src:str="rgb"
    meta:Dict=field(default_factory=dict)

# ── Mode detector ─────────────────────────────────────────────────────────────

def get_mode(frame):
    b = float(np.mean(frame[:,:,0]))
    g = float(np.mean(frame[:,:,1]))
    r = float(np.mean(frame[:,:,2]))
    
    # Check for full red / thermal
    if (r > 80) and (r > b + 35) and (r > g + 35):
        return "ir"
        
    # Check for Black and White / Grayscale (typical for IR)
    # If the mean of all colors is very close, it's a grayscale image
    if abs(r - g) < 15 and abs(r - b) < 15 and abs(g - b) < 15:
        return "ir"

    if (b+g+r)/3 < NIGHT_THR: 
        return "night"
    
    return "day"

# ── ONNX IR inference ─────────────────────────────────────────────────────────

def ir_infer(session, frame, conf_thres=IR_CONF):
    inp_name = session.get_inputs()[0].name
    img = cv2.resize(frame,(640,640))[:,:,::-1].astype(np.float32)/255.0
    img = np.expand_dims(np.transpose(img,(2,0,1)),0)
    raw = session.run(None,{inp_name: img})[0]
    pred = raw[0]
    if pred.shape[0] < pred.shape[1]: pred = pred.T
    dets = []
    for row in pred:
        cx,cy,w,h = row[:4]
        scores = row[4:]
        cid = int(np.argmax(scores)); conf = float(scores[cid])
        if conf < conf_thres: continue
        name = IR_CLASSES[cid] if cid < len(IR_CLASSES) else str(cid)
        
        # Stricter thresholds for high false-positive classes
        if name == "military_vehicle" and conf < 0.70: continue
        if name == "drone" and conf < 0.60: continue
        
        dets.append(Det(cls=name,conf=conf,
                        box=Box(cx-w/2,cy-h/2,cx+w/2,cy+h/2),src="ir"))
    return dets

# ── Tracker ───────────────────────────────────────────────────────────────────

class Tracker:
    def __init__(self):
        self.tracks:Dict[int,Box]={}; self.lost:Dict[int,int]={}; self._n=1
    def update(self,dets):
        matched,unmatched,used=[],[],set()
        for det in dets:
            best,btid=0.0,None
            for tid,tb in self.tracks.items():
                if tid in used: continue
                xi1=max(det.box.x1,tb.x1); yi1=max(det.box.y1,tb.y1)
                xi2=min(det.box.x2,tb.x2); yi2=min(det.box.y2,tb.y2)
                inter=max(0,xi2-xi1)*max(0,yi2-yi1)
                iou=inter/(det.box.area+tb.area-inter+1e-6)
                if iou>best: best,btid=iou,tid
            if best>=0.35 and btid:
                det.tid=btid; self.tracks[btid]=det.box; self.lost[btid]=0
                matched.append(btid); used.add(btid)
            else: unmatched.append(det)
        for det in unmatched:
            det.tid=self._n; self.tracks[self._n]=det.box; self.lost[self._n]=0; self._n+=1
        for tid in list(self.lost):
            if tid not in matched:
                self.lost[tid]=self.lost.get(tid,0)+1
                if self.lost[tid]>30: del self.tracks[tid]; del self.lost[tid]
        return dets

# ── Threat ────────────────────────────────────────────────────────────────────

COLORS={ThreatLevel.CLEAR:(50,200,50),ThreatLevel.LOW:(200,200,50),
        ThreatLevel.MEDIUM:(50,165,255),ThreatLevel.HIGH:(50,80,255),
        ThreatLevel.CRITICAL:(30,30,255)}

def assess(vision,weapons):
    if not vision and not weapons: return ThreatLevel.CLEAR
    classes={d.cls for d in vision}
    soldiers=classes&{"soldier","camouflage_soldier"}
    vehicles=classes&{"military_vehicle","military_artillery"}
    level=ThreatLevel.LOW
    if soldiers or classes&{"drone"}: level=ThreatLevel.MEDIUM
    if soldiers and vehicles:          level=ThreatLevel.HIGH
    if weapons: level=ThreatLevel.CRITICAL if soldiers else ThreatLevel.HIGH
    return level

# ── Renderer ──────────────────────────────────────────────────────────────────

def render(frame,vision,weapons,level,mode,ts):
    out=frame.copy(); fh,fw=out.shape[:2]; col=COLORS[level]
    armed_tids={w.meta.get("tid") for w in weapons}
    for d in vision:
        x1,y1,x2,y2=int(d.box.x1),int(d.box.y1),int(d.box.x2),int(d.box.y2)
        if d.tid in armed_tids:
            cv2.rectangle(out,(x1-4,y1-4),(x2+4,y2+4),(0,140,255),3)
        cv2.rectangle(out,(x1,y1),(x2,y2),col,2)
        ly=max(y1-8,16)
        cv2.rectangle(out,(x1,ly-15),(x1+len(d.cls)*9,ly+2),(15,15,15),-1)
        cv2.putText(out,d.cls,(x1,ly),cv2.FONT_HERSHEY_SIMPLEX,0.50,col,1)
    for w in weapons:
        x1,y1,x2,y2=int(w.box.x1),int(w.box.y1),int(w.box.x2),int(w.box.y2)
        cv2.rectangle(out,(x1,y1),(x2,y2),(0,140,255),2)
        ly=max(y1-8,16)
        cv2.rectangle(out,(x1,ly-15),(x1+72,ly+2),(0,80,180),-1)
        cv2.putText(out,"WEAPON",(x1,ly),cv2.FONT_HERSHEY_SIMPLEX,0.50,(255,255,255),1)
    cv2.rectangle(out,(0,0),(fw,44),(18,18,18),-1)
    pw=max(110,len(level.name)*14+20)
    cv2.rectangle(out,(0,0),(pw,44),col,-1)
    cv2.putText(out,level.name,(8,30),cv2.FONT_HERSHEY_SIMPLEX,0.80,(15,15,15),2)
    ml={"day":"DAY","night":"NIGHT","ir":"IR/NIR"}[mode]
    cv2.putText(out,f"{ml} | {ts:.1f}s",(fw-160,28),cv2.FONT_HERSHEY_SIMPLEX,0.48,(180,180,100),1)
    return out

# ── Main ──────────────────────────────────────────────────────────────────────

def run(args):
    print("\n[vision] Loading models ...")
    for p,n in [(RGB_MODEL,"rgb"),(WEAPON_MODEL,"weapon"),(IR_MODEL,"ir")]:
        if not Path(p).exists():
            raise FileNotFoundError(f"[vision] {n} model not found: {p}")

    rgb_model    = YOLO(RGB_MODEL)
    weapon_model = YOLO(WEAPON_MODEL)
    ir_session   = ort.InferenceSession(IR_MODEL,
                       providers=["CUDAExecutionProvider","CPUExecutionProvider"])
    tracker      = Tracker()
    print("[vision] Models loaded.")

    if args.live is None:
        if not hasattr(args,"input") or not args.input:
            args.input = input("\nEnter video path : ").strip().strip('"')

    cap = cv2.VideoCapture(args.live if args.live is not None else args.input)
    if not cap.isOpened(): raise IOError("[vision] Cannot open source")

    if args.live is None and not args.output:
        Path(OUTPUT_FOLDER).mkdir(parents=True,exist_ok=True)
        args.output = str(Path(OUTPUT_FOLDER)/f"{Path(args.input).stem}_result.mp4")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer=None
    if args.output:
        writer=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*"mp4v"),fps,(fw,fh))

    src=Path(args.input).name if args.live is None else "live camera"
    print(f"[vision] Processing {src} ({total} frames) ...")

    all_labels:set=set(); weapon_found=False; frame_idx=0; t_start=time.time()
    weapon_notified_realtime = False

    while cap.isOpened():
        ret,frame=cap.read()
        if not ret: break
        ts=frame_idx/fps
        mode=get_mode(frame)
        print(f"[DEBUG] Frame {frame_idx}: Mode={mode}")

        # choose model
        if mode=="ir":
            dets=ir_infer(ir_session,frame)
            wpn_check=IR_WEAPON_CHECK
        else:
            res=rgb_model.predict(frame,conf=RGB_CONF,verbose=False)[0]
            dets=[]
            for box in res.boxes:
                cid=int(box.cls[0]); x1,y1,x2,y2=box.xyxy[0].tolist()
                conf=float(box.conf[0])
                name=RGB_CLASSES[cid] if cid<len(RGB_CLASSES) else str(cid)
                
                # Stricter thresholds to prevent background confusion
                if name == "military_vehicle" and conf < 0.70: continue
                if name == "drone" and conf < 0.60: continue
                
                dets.append(Det(cls=name,conf=conf,box=Box(x1,y1,x2,y2)))
            wpn_check=RGB_WEAPON_CHECK

        dets=tracker.update(dets)

        # weapon crop pass (skip night)
        weapon_dets=[]
        if mode!="night":
            for d in dets:
                if d.cls not in wpn_check: continue
                x1c=max(0,int(d.box.x1)); y1c=max(0,int(d.box.y1))
                x2c=min(fw,int(d.box.x2)); y2c=min(fh,int(d.box.y2))
                crop=frame[y1c:y2c,x1c:x2c]
                if crop.size==0: continue
                wr=weapon_model.predict(crop,conf=WEAPON_CONF,verbose=False)[0]
                for wb in wr.boxes:
                    wcid=int(wb.cls[0])
                    wx1,wy1,wx2,wy2=wb.xyxy[0].tolist()
                    wx1+=x1c; wy1+=y1c; wx2+=x1c; wy2+=y1c
                    wn=WEAPON_CLASSES[wcid] if wcid<len(WEAPON_CLASSES) else str(wcid)
                    weapon_dets.append(Det(cls=wn,conf=float(wb.conf[0]),
                        box=Box(wx1,wy1,wx2,wy2),src="weapon",meta={"tid":d.tid}))

        for d in dets:       all_labels.add(d.cls)
        if weapon_dets:
            weapon_found=True
            if not weapon_notified_realtime:
                print("[vision] *** REALTIME WEAPON DETECTED ***", flush=True)
                weapon_notified_realtime = True

        level=assess(dets,weapon_dets)
        annotated=render(frame,dets,weapon_dets,level,mode,ts)
        if writer:   writer.write(annotated)
        if args.show:
            cv2.imshow("Threat Monitor [Q quit]",annotated)
            if cv2.waitKey(1)&0xFF==ord("q"): break
        frame_idx+=1

    elapsed=time.time()-t_start
    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()

    print(f"\n[vision] Frames processed : {frame_idx}  ({elapsed:.1f}s)")
    print(f"[vision] Detected         : {', '.join(sorted(all_labels)) if all_labels else 'nothing'}")
    if weapon_found: print("[vision] Weapons          : detected")
    else:            print("[vision] Weapons          : none")
    if args.output:  print(f"[vision] Saved            : {args.output}")

    # sidecar for master.py
    if hasattr(args,"result") and args.result:
        with open(args.result,"w") as f:
            json.dump({"detected":sorted(all_labels),
                       "weapon_found":weapon_found,
                       "frames":frame_idx,
                       "time":round(elapsed,1)},f)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",  default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--show",   action="store_true")
    ap.add_argument("--live",   type=int,default=None)
    ap.add_argument("--result", default=None)
    run(ap.parse_args())
