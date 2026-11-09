"""Extract IMG_2309.MOV 1:20-2:20 as cropped, mono 1440x1080 BMPs for the In-Sight 3801M emulator."""
import glob
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "IMG_2309.MOV")
DST = os.path.join(HERE, "frames", "IMG_2309_1m20-2m20_mono_15fps")
START_S, DUR_S = 80.0, 60.0
STEP = 4                          # 60 fps -> 15 fps
CROP = (240, 0, 1800, 2400)       # x, y, w, h in the 2160x3840 portrait frame (4:3 once rotated)
OUT_SIZE = (1440, 1080)           # 3801M sensor

os.makedirs(DST, exist_ok=True)
for old in glob.glob(os.path.join(DST, "frame_*.bmp")):
    os.remove(old)

cap = cv2.VideoCapture(SRC)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_MSEC, START_S * 1000)
total = int(round(DUR_S * fps))

x, y, w, h = CROP
written = 0
for i in range(total):
    ok, frame = cap.read()
    if not ok:
        print(f"video ended early at frame {i}", flush=True)
        break
    if i % STEP:
        continue
    gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    out = cv2.resize(cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), OUT_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(DST, f"frame_{written:04d}.bmp"), out)
    written += 1
    if written % 100 == 0:
        print(f"{written} frames written", flush=True)

print(f"done: {written} frames in {DST}", flush=True)
sys.exit(0 if written else 1)
