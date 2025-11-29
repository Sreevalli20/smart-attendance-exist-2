# register.py
import cv2, os, sys, time
from utils.storage import ensure_dir

ensure_dir("registered")

def run_capture():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera"); return
    name = input("Enter rollname (e.g. roll123_John): ").strip()
    if not name:
        print("Name required"); return
    count = 0
    print("Press SPACE to capture a photo (capture 3 images, then ESC to exit).")
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        cv2.imshow("Register - Press SPACE to save", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27: break
        if k == 32:
            fname = os.path.join("registered", f"{name}_{count}.jpg")
            cv2.imwrite(fname, frame)
            print("Saved", fname)
            count += 1
            if count >= 3:
                print("Captured 3 images. Done.")
                break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    run_capture()
