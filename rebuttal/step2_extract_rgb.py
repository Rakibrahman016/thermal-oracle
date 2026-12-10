"""Step 2.1: RGB ROI signals for the iBVP positive control.

For each of the 96 recordings used in the paper:
- read the first 2400 RGB frames (80 s at 30 fps, as the thermal cache: 4 chunks x 600),
- detect the face every 30 frames (OpenCV Haar, largest face; keep the last box if none found),
  enlarge the box 1.5x around its centre (rPPG-Toolbox LARGE_BOX_COEF), crop, resize to 72x72,
- store the mean R, G, B of each of the paper's 6 ROI boxes per frame.
Output: rgb_signals/<video>.npz with rgb (2400, 6, 3) float32 [ROI order = ROIS], boxes, n_frames.
Resumable: recordings already written are skipped.
"""
import os, sys, time
import numpy as np
import pandas as pd
import cv2
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(HERE, "pipeline"))
from stage2_estimates import ROIS  # the paper's ROI boxes inside the 72x72 crop

DATA = ""  # root of iBVP_Dataset_ready, one folder per session
if not DATA:
    sys.exit("Set DATA at the top of this script.")
OUT = os.path.join(HERE, "data/rgb_signals")
N_FRAMES = 2400
DET_EVERY = 30
BOX_COEF = 1.5
SIZE = 72
WORKERS = 4
CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def detect(cc, img, prev):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = cc.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(f) == 0:
        return prev, False
    x, y, w, h = max(f, key=lambda r: r[2] * r[3])
    return (x, y, w, h), True


def crop_box(box, H, W):
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * BOX_COEF
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = int(round(cx + s / 2)), int(round(cy + s / 2))
    return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)


def process(vid):
    out_path = os.path.join(OUT, f"{vid}.npz")
    if os.path.isfile(out_path):
        return vid, "exists"
    sess = f"{vid[:-1]}_{vid[-1]}"
    d = os.path.join(DATA, sess, f"{sess}_rgb")
    files = sorted((f for f in os.listdir(d) if f.endswith(".bmp")), key=lambda f: int(f[:-4]))[:N_FRAMES]
    cc = cv2.CascadeClassifier(CASCADE)
    rgb = np.full((len(files), len(ROIS), 3), np.nan, np.float32)
    boxes = np.zeros((len(files), 4), np.int32)
    box, n_det, n_miss = None, 0, 0
    for i, f in enumerate(files):
        img = cv2.imread(os.path.join(d, f))
        if img is None:
            continue
        H, W = img.shape[:2]
        if i % DET_EVERY == 0 or box is None:
            box, ok = detect(cc, img, box)
            n_det += 1
            n_miss += int(not ok)
            if box is None:              # no face yet: use a centred default box
                box = (W // 2 - 110, H // 2 - 110, 220, 220)
        x0, y0, x1, y1 = crop_box(box, H, W)
        boxes[i] = (x0, y0, x1, y1)
        face = cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        face = face[:, :, ::-1].astype(np.float32)          # BGR -> RGB
        for j, (r0, r1, c0, c1) in enumerate(ROIS.values()):
            rgb[i, j] = face[r0:r1, c0:c1].reshape(-1, 3).mean(0)
    np.savez_compressed(out_path, rgb=rgb, boxes=boxes, n_frames=len(files),
                        roi_names=np.array(list(ROIS.keys())), det_miss=n_miss, det_total=n_det)
    return vid, f"{len(files)} frames, face missed {n_miss}/{n_det} detections"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    vids = sorted(pd.read_csv(os.path.join(HERE, "data/stage2_estimates.csv"), usecols=["video"]).video.unique())
    if len(sys.argv) > 1:
        vids = [v for v in vids if v in sys.argv[1:]]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, (vid, msg) in enumerate(ex.map(process, vids), 1):
            print(f"[{k:3d}/{len(vids)}] {vid}: {msg}  ({(time.time()-t0)/60:.1f} min)", flush=True)
