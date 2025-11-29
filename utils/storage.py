# utils/storage.py
import csv, os, cv2, time
from datetime import datetime

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def timestamped_filename(folder, prefix, ext):
    ensure_dir(folder)
    fn = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"
    return os.path.join(folder, fn)

def save_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline='', encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def save_evidence_clip(frames, path, fps=12):
    if not frames: return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for fr in frames:
        out.write(fr)
    out.release()
