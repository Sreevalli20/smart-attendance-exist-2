# main_model.py - Full integrated Model-B
import os, time, math, sys, collections
from datetime import datetime
import cv2
import numpy as np
import pandas as pd

# utils
from utils.storage import ensure_dir, timestamped_filename, save_csv, save_evidence_clip
from utils.logger import get_logger

logger = get_logger()

# try DeepFace
USE_DEEPFACE = False
try:
    from deepface import DeepFace
    USE_DEEPFACE = True
    logger.info("DeepFace available.")
except Exception as e:
    logger.warning("DeepFace not available: %s", e); USE_DEEPFACE = False

# optional face-recognition
USE_FR = False
try:
    import face_recognition
    USE_FR = True
    logger.info("face_recognition available.")
except Exception:
    USE_FR = False

# mediapipe
try:
    import mediapipe as mp
    mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    mp_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=10, refine_landmarks=True,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
    logger.info("MediaPipe available.")
except Exception as e:
    logger.error("MediaPipe import failed: %s", e)
    sys.exit(1)

# Vosk voice (optional)
USE_VOSK = False
try:
    from vosk import Model, KaldiRecognizer
    import sounddevice as sd
    import queue
    audio_q = queue.Queue()
    vosk_model = None
    if os.path.exists("model"):
        vosk_model = Model("model")
        rec = KaldiRecognizer(vosk_model, 16000)
        USE_VOSK = True
        logger.info("Vosk voice model loaded.")
    else:
        logger.info("Vosk model not found in ./model (voice disabled).")
except Exception as e:
    logger.warning("Vosk not available: %s", e)
    USE_VOSK = False

# Paths
ensure_dir("registered"); ensure_dir("data"); ensure_dir("evidence")

# Parameters
FRAME_W, FRAME_H = 960, 720
MIN_FACE_PIX = 48
MIN_PRESENT_SECONDS = 6.0
MIN_ETS_FOR_PRESENT = 30.0
PHONE_SUSTAIN = 12
EVIDENCE_LEN = 120

# load registered embeddings (DeepFace) if available
registered_db = {}   # label -> embedding vector
def build_registered_db():
    global registered_db
    registered_db = {}
    files = [f for f in os.listdir("registered") if f.lower().endswith((".jpg",".png",".jpeg"))]
    for f in files:
        label = os.path.splitext(f)[0]
        path = os.path.join("registered", f)
        try:
            if USE_DEEPFACE:
                emb = DeepFace.represent(path, model_name='Facenet', enforce_detection=False)
                if isinstance(emb, list) and isinstance(emb[0], dict) and 'embedding' in emb[0]:
                    registered_db[label] = np.array(emb[0]['embedding'], dtype=float)
                else:
                    registered_db[label] = np.array(emb, dtype=float)
            elif USE_FR:
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    registered_db[label] = encs[0]
        except Exception as e:
            logger.warning("Registered load fail %s: %s", f, e)

build_registered_db()
logger.info("Registered DB size: %d", len(registered_db))

# embedding compare
def compare_embedding(vec, db, thresh=0.38):
    if vec is None or len(db)==0: return None, 0.0
    best_label=None; best_score=-1.0
    v = vec / (np.linalg.norm(vec)+1e-8)
    for label, emb in db.items():
        e = emb / (np.linalg.norm(emb)+1e-8)
        score = float(np.dot(v,e))
        if score > best_score:
            best_score = score; best_label = label
    if best_score >= thresh:
        return best_label, best_score
    return None, best_score

# helper - deepface embedding
def deep_embedding_from_bgr(img):
    if not USE_DEEPFACE or img is None: return None
    try:
        emb = DeepFace.represent(img, model_name='Facenet', enforce_detection=False)
        if isinstance(emb, list) and isinstance(emb[0], dict) and 'embedding' in emb[0]:
            return np.array(emb[0]['embedding'], dtype=float)
        return np.array(emb, dtype=float)
    except Exception as e:
        return None

# ETS and emotion heuristic using MediaPipe mesh
def compute_ets_and_emotion(face_bgr, hist_gray, centroid, frame_shape):
    FIX_W, FIX_H = 64,64
    if face_bgr is None or face_bgr.size==0:
        gray_small = np.zeros((FIX_H, FIX_W), dtype=np.uint8)
    else:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        try:
            gray_small = cv2.resize(gray, (FIX_W, FIX_H))
        except:
            gray_small = cv2.resize(gray, (FIX_W, FIX_H), interpolation=cv2.INTER_AREA)
    prev = hist_gray[-1] if len(hist_gray)>0 else gray_small
    motion = float(np.mean(np.abs(gray_small.astype(float)-prev.astype(float))))
    motion_norm = min(1.0, motion/12.0)
    # proxies
    eye_var = float(np.std(gray_small[0:int(FIX_H*0.28), :])) if gray_small.size>0 else 0.0
    eye_p = np.clip((eye_var-6.0)/18.0, 0.0, 1.0)
    mouth_var = float(np.std(gray_small[int(FIX_H*0.55):, :])) if gray_small.size>0 else 0.0
    mouth_p = np.clip((mouth_var-4.0)/14.0, 0.0, 1.0)
    yaw_frac = 0.0
    if centroid is not None:
        yaw_frac = abs((centroid[0] - frame_shape[1]/2.0) / frame_shape[1])
    yaw_w = 1.0 - np.clip(yaw_frac * 3.5, 0.0, 1.0)
    raw = 0.45*motion_norm + 0.30*eye_p + 0.10*mouth_p + 0.15*yaw_w
    ets = float(np.clip(raw,0.0,1.0) * 100.0)
    # emotion heuristic
    if eye_p < 0.08 and mouth_p < 0.06 and motion_norm < 0.03:
        emo = "sleepy"
    elif mouth_p > 0.45 and motion_norm > 0.25:
        emo = "surprised"
    elif mouth_p > 0.33:
        emo = "happy"
    elif motion_norm > 0.45:
        emo = "attentive"
    elif motion_norm < 0.05:
        emo = "neutral"
    else:
        emo = "listening"
    return emo, ets, mouth_p, eye_p, motion, gray_small

# simple liveness (static-photo) detection
def is_static_photo(diff_list, static_thresh=1.6, frames_required=12):
    if len(diff_list) < frames_required: return False
    avg = np.mean(diff_list[-frames_required:])
    return avg < static_thresh

# main runtime
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        logger.error("Camera open failed."); sys.exit(1)
    logger.info("Camera opened.")

    ct_next_id = 0
    records = {}
    frame_buffer = collections.deque(maxlen=EVIDENCE_LEN)
    prev_gray_full = None
    attendance_active = False
    period_id = 1

    # voice thread (non-blocking)
    if USE_VOSK:
        import threading
        def audio_callback(indata, frames, time_info, status):
            if status: pass
            audio_q.put(bytes(indata))
        def voice_thread():
            import sounddevice as sd
            with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16', channels=1, callback=audio_callback):
                logger.info("Voice listener running.")
                while True:
                    time.sleep(0.1)
        vt = threading.Thread(target=voice_thread, daemon=True); vt.start()

    logger.info("Starting main loop.")
    frame_cnt = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01); continue
        frame = cv2.flip(frame, 1)
        frame_cnt += 1
        frame_buffer.append(frame.copy())
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # detect faces via MediaPipe
        detections = mp_face.process(rgb)
        bboxes = []
        if detections.detections:
            for det in detections.detections:
                rbox = det.location_data.relative_bounding_box
                x = int(rbox.xmin * frame.shape[1]); y = int(rbox.ymin * frame.shape[0])
                w = int(rbox.width * frame.shape[1]); h = int(rbox.height * frame.shape[0])
                if w>=MIN_FACE_PIX and h>=MIN_FACE_PIX:
                    x1,y1 = max(0,x), max(0,y)
                    x2,y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
                    bboxes.append((x1,y1,x2-x1,y2-y1))

        # simple tracking by centroid matching
        id_to_bbox = {}
        # naive assignment: new id per bounding box (good enough for demo)
        for bb in bboxes:
            ct_next_id += 1
            id_to_bbox[ct_next_id] = bb

        # process each
        for fid, bbox in id_to_bbox.items():
            x,y,w,h = bbox
            cx, cy = x + w//2, y + h//2
            face = frame[y:y+h, x:x+w].copy() if h>0 and w>0 else None
            if fid not in records:
                records[fid] = {
                    "first_seen": time.time(), "last_seen": time.time(), "seen_seconds": 0.0,
                    "attendance":"Absent", "ets_history": collections.deque(maxlen=60),
                    "emo_history": collections.deque(maxlen=60), "role":"Unknown",
                    "phone_counter":0, "prev_face_gray": None, "static_diffs": collections.deque(maxlen=30),
                    "embedding": None, "name": None, "evidence_saved": False
                }
            rec = records[fid]
            rec['last_seen'] = time.time()
            rec['seen_seconds'] = rec['last_seen'] - rec['first_seen']
            # compute ets + emotion heuristics
            emo, ets, mouth_p, eye_p, motion_v, gray_small = compute_ets_and_emotion(face, rec.get('static_diffs', collections.deque(maxlen=30)), (cx,cy), frame.shape)
            rec['ets_history'].append(ets); rec['emo_history'].append(emo); rec['ets_avg'] = float(np.mean(rec['ets_history']))
            # role heuristic: larger face or more mouth activity => presenter/faculty
            if h > frame.shape[0]*0.40 or mouth_p > 0.14:
                rec['role'] = "Faculty"
            else:
                rec['role'] = "Student"
            # liveness / static diffs
            try:
                gface = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                if rec.get('prev_face_gray') is not None:
                    diff = float(np.mean(np.abs(gface.astype(float) - rec['prev_face_gray'].astype(float))))
                else:
                    diff = 10.0
                rec['static_diffs'].append(diff)
                rec['prev_face_gray'] = gface
                rec['is_static'] = is_static_photo(list(rec['static_diffs']), static_thresh=2.5, frames_required=10)
                if rec['is_static'] and not rec['evidence_saved']:
                    fn = timestamped_filename("evidence", f"spoof_f{fid}", "avi")
                    save_evidence_clip(list(frame_buffer)[-EVIDENCE_LEN:], fn)
                    rec['evidence_saved'] = True
                    rec['attendance'] = "Fraud-Flagged"
                    logger.warning("Spoof evidence saved for id %s -> %s", fid, fn)
            except Exception:
                pass
            # phone detection (simple lap region motion)
            try:
                lap_y = min(frame.shape[0], y + int(h*1.2))
                lap_region = gray_full[y+h:lap_y, x:x+w] if (y+h)<frame.shape[0] else None
                mv = float(np.std(lap_region)) if lap_region is not None and lap_region.size>0 else 0.0
                if mv > 28.0:
                    rec['phone_counter'] += 1
                else:
                    rec['phone_counter'] = max(0, rec['phone_counter'] - 1)
                rec['phone_sus'] = rec['phone_counter'] >= PHONE_SUSTAIN
                if rec.get('phone_sus', False) and not rec.get('evidence_saved', False):
                    fn = timestamped_filename("evidence", f"phone_f{fid}", "avi")
                    save_evidence_clip(list(frame_buffer)[-EVIDENCE_LEN:], fn); rec['evidence_saved']=True
                    logger.info("Phone evidence saved: %s", fn)
            except Exception:
                rec['phone_sus'] = False
            # identity via DeepFace (compute embedding rarely)
            if USE_DEEPFACE and rec.get('embedding') is None and face is not None:
                emb = deep_embedding_from_bgr(face)
                if emb is not None:
                    rec['embedding'] = emb
                    label, score = compare_embedding(emb, registered_db, thresh=0.38)
                    if label:
                        rec['name'] = label
            # attendance marking
            if attendance_active and rec['attendance']=="Absent" and rec['role']=="Student" and not rec.get('is_static', False):
                if rec['seen_seconds'] >= MIN_PRESENT_SECONDS and rec.get('ets_avg', 0) >= MIN_ETS_FOR_PRESENT:
                    rec.setdefault('present_confirm', 0); rec['present_confirm'] += 1
                    if rec['present_confirm'] >= 2:
                        rec['attendance'] = "Present"; logger.info("Marked present id %s", fid)
            else:
                rec['present_confirm'] = 0
            # drawing
            box_col = (0,200,0) if rec['role']=="Student" else (200,120,40)
            cv2.rectangle(frame, (x,y), (x+w,y+h), box_col, 2)
            name_disp = rec.get('name') or f"ID:{fid}"
            cv2.putText(frame, f"{name_disp} {rec['role']}", (x, max(12,y-18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 2)
            cv2.putText(frame, f"EMO:{emo} ETS:{int(rec.get('ets_avg',0))}", (x, max(12,y-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 2)
            fx = x + w + 6; fy = y
            if rec.get('phone_sus', False): cv2.putText(frame, "PHONE", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2); fy += 22
            if rec.get('is_static', False): cv2.putText(frame, "SPOOF", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,200), 2); fy += 22
            if rec.get('attendance')=="Present": cv2.putText(frame, "PRESENT", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2); fy += 22

        # small dashboard overlay
        total_students = sum(1 for r in records.values() if r.get('role')=='Student')
        present_students = sum(1 for r in records.values() if r.get('role')=='Student' and r.get('attendance')=='Present')
        cv2.rectangle(frame, (0,0), (frame.shape[1], 36), (12,12,12), -1)
        cv2.putText(frame, f"Faces:{len(records)} Students:{total_students} Present:{present_students} ATT:{'ON' if attendance_active else 'OFF'}", (8,24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,255,200), 2)
        cv2.imshow("Smart Attendance - Model-B", frame)

        # voice (simple)
        if USE_VOSK:
            try:
                while not audio_q.empty():
                    d = audio_q.get_nowait()
                    if rec.AcceptWaveform(d):
                        res = rec.Result()
                        if "start" in res.lower(): attendance_active=True
                        if "stop" in res.lower(): attendance_active=False
            except Exception:
                pass

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            attendance_active = True; logger.info("Attendance START")
        elif key == ord('e'):
            attendance_active = False; logger.info("Attendance STOP - saving")
            rows=[]
            for fid, r in records.items():
                rows.append({
                    "face_id": fid,
                    "name": r.get('name',''),
                    "role": r.get('role','Unknown'),
                    "first_seen": r.get('first_seen',0),
                    "last_seen": r.get('last_seen',0),
                    "attendance": r.get('attendance','Absent'),
                    "ets_avg": float(r.get('ets_avg',0)),
                    "phone_sus": bool(r.get('phone_sus',False)),
                    "fraud": bool(r.get('is_static', False))
                })
            csvp = os.path.join("data", f"attendance_period_{int(time.time())}.csv")
            save_csv(rows, csvp); logger.info("Saved %s", csvp)
        elif key == ord('f'):
            fn = timestamped_filename("evidence", "manual", "jpg"); cv2.imwrite(fn, frame); logger.info("Manual saved %s", fn)

    cap.release(); cv2.destroyAllWindows()
    logger.info("Exited cleanly.")

if __name__ == "__main__":
    main()
