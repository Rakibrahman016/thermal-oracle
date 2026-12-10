"""Step 2.2: RGB candidate table, built with the paper's own stage-2 functions.

Signals per recording (from rgb_signals/<video>.npz, 2400 frames = 80 s at 30 fps):
  rgb_green_<roi>  green-channel mean of each of the paper's 6 ROI boxes
  rgb_pos_<roi>    POS (Wang et al. 2017, 1.6 s window) on the RGB means of each ROI
Main RGB bank (K = 168) = 6 green ROIs + POS on full face  (mirrors 6 thermal ROIs + 1 model).
Sensitivity bank (K = 144) = POS on the 6 ROIs.

Same windows (10 s, 1 s hop, 71 per recording), same 2 detrends x 3 bands x 4 estimators,
same validity rule (finite and 45-180 bpm). Two references per window:
  gt_hr      the paper's reference, copied from stage2_estimates.csv (identical to thermal)
  gt_hr_rgb  same rule (detrend 1, 0.75-3 Hz, Welch) applied to the BVP csv on the RGB frame clock
Quality indices are not computed (not needed for the oracle / null analysis).
"""
import os, sys, time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(HERE, "pipeline"))
from stage2_estimates import (ROIS, BANDS, DETRENDS, ESTIMATORS, FS, WIN_SEC, STEP_SEC,
                              HR_MIN, HR_MAX, detrend_poly, bandpass, hr_welch)

DATA = ""  # root of iBVP_Dataset_ready, one folder per session
if not DATA:
    sys.exit("Set DATA at the top of this script.")
SIG = os.path.join(HERE, "data/rgb_signals")
OUT = os.path.join(HERE, "data/rgb_stage2_estimates.csv")
WORKERS = 6


def pos(rgb, fs=FS, wl=1.6):
    """POS (plane-orthogonal-to-skin), overlap-add over sliding windows. rgb: (T, 3)."""
    n, L = len(rgb), int(round(wl * fs))
    h = np.zeros(n)
    P = np.array([[0, 1, -1], [-2, 1, 1]], float)
    for i in range(n - L + 1):
        C = rgb[i:i + L].T
        m = C.mean(1, keepdims=True)
        if np.any(m <= 0):
            continue
        S = P @ (C / m)
        sd1 = S[1].std()
        hh = S[0] + (S[0].std() / sd1 if sd1 > 0 else 0.0) * S[1]
        h[i:i + L] += hh - hh.mean()
    return h


def process(args):
    vid, gt_paper = args
    z = np.load(os.path.join(SIG, f"{vid}.npz"))
    rgb = z["rgb"].astype(float)                        # (T, 6, 3)
    names = [str(s) for s in z["roi_names"]]
    sess = f"{vid[:-1]}_{vid[-1]}"
    bvp = pd.read_csv(os.path.join(DATA, sess, f"{sess}_bvp.csv"))["BVP"].values.astype(float)

    bank = {}
    for j, name in enumerate(names):
        bank[f"rgb_green_{name}"] = rgb[:, j, 1]
        bank[f"rgb_pos_{name}"] = pos(rgb[:, j, :])

    win, step = int(WIN_SEC * FS), int(STEP_SEC * FS)
    rows = []
    for w in range(71):
        s0, s1 = w * step, w * step + win
        g_rgb = hr_welch(bandpass(detrend_poly(bvp[s0:s1], 1), 0.75, 3.0))
        if not (np.isfinite(g_rgb) and HR_MIN <= g_rgb <= HR_MAX):
            g_rgb = np.nan
        for sig_name, sig in bank.items():
            seg = sig[s0:s1]
            degenerate = int(len(seg) < win or not np.all(np.isfinite(seg)) or np.std(seg) == 0)
            for dt_name, dt_order in DETRENDS.items():
                seg_dt = detrend_poly(seg, dt_order) if not degenerate else seg
                for band_name, (lo, hi) in BANDS.items():
                    seg_bp = bandpass(seg_dt, lo, hi) if not degenerate else seg_dt
                    for est_name, est in ESTIMATORS.items():
                        hr = est(seg_bp, lo=lo, hi=hi) if not degenerate else np.nan
                        valid = int(np.isfinite(hr) and HR_MIN <= hr <= HR_MAX)
                        rows.append((vid, vid[:-1], vid[-1], float(w), sig_name, dt_name, band_name,
                                     est_name, gt_paper[w], g_rgb, hr if np.isfinite(hr) else np.nan, valid))
    return vid, rows


if __name__ == "__main__":
    tab = pd.read_csv(os.path.join(HERE, "data/stage2_estimates.csv"),
                      usecols=["video", "win_start_s", "gt_hr"]).drop_duplicates()
    gt = {v: g.sort_values("win_start_s").gt_hr.values for v, g in tab.groupby("video")}
    vids = [v for v in sorted(gt) if os.path.isfile(os.path.join(SIG, f"{v}.npz"))]
    print(f"{len(vids)} recordings with RGB signals", flush=True)
    t0, allrows = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, (vid, rows) in enumerate(ex.map(process, [(v, gt[v]) for v in vids]), 1):
            allrows += rows
            print(f"[{k:3d}/{len(vids)}] {vid}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    cols = ["video", "subject", "condition", "win_start_s", "signal", "detrend", "band", "estimator",
            "gt_hr", "gt_hr_rgb", "pred_hr", "valid"]
    df = pd.DataFrame(allrows, columns=cols)
    df["pred_hr"] = df.pred_hr.round(3)
    df.to_csv(OUT, index=False)
    print(f"{len(df):,} rows -> {OUT}")
