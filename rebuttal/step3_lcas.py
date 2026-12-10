"""Step 3: LCAS second thermal dataset (5 people), same oracle + cross-person donor protocol.

Data: the LCAS root folder (set R below)
  npy/<p>_frames.npy  (T, 288, 382) uint16 raw; deg C = (raw - 1000) / 10  (matches the crops' range)
  npy/<p>_stamps.npy  (T,) unix seconds (UTC)
  crops/<p>.npy       (N, 96, 96) float16 deg C face crops, no timestamps (N != T), used only as
                      face templates to find the face box in the timestamped frames
  gt/*_heartbeat.csv  pulse-oximeter heart rate (bpm) with UTC wall-clock timestamps

Pipeline (mirrors the paper where possible):
  face box every 30 frames by multi-scale template matching of the time-matched supplied crop,
  crop -> 72x72 -> the paper's 6 ROI boxes -> mean temperature per frame,
  resample to a uniform 30 Hz grid (the paper's FS), 10 s windows, 1 s hop,
  2 detrends x 3 bands x 4 estimators from the paper's stage2_estimates.py -> 6 x 24 = 144 candidates
  (no EfficientPhys: no thermal model exists for LCAS).
Reference per window: mean oximeter HR inside the window (LCAS ships HR, not a PPG waveform).
Null: each person's bank replaced by another person's bank at the same window index; with 5 people
every assignment (4^5 = 1024) is enumerated, so the null distribution is exact.
"""
import os, sys, json, itertools, re
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import cv2

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(HERE, "pipeline"))
from stage2_estimates import (ROIS, BANDS, DETRENDS, ESTIMATORS, FS, WIN_SEC, STEP_SEC, HR_MIN, HR_MAX,
                              detrend_poly, bandpass)

R = ""  # LCAS root holding npy/, crops/ and gt/
if not R:
    sys.exit("Set R at the top of this script.")
OUT = os.path.join(HERE, "data/lcas_out")
PEOPLE = sorted(f[:-len("_frames.npy")].lower() for f in os.listdir(os.path.join(R, "npy")) if f.endswith("_frames.npy"))
DET_EVERY = 30
SCALES = range(120, 232, 4)


def find_box(frame_c, template, prev_size=None):
    sizes = SCALES if prev_size is None else range(max(90, prev_size - 16), prev_size + 17, 4)
    best = (-1, None, None)
    for s in sizes:
        if s >= frame_c.shape[0]:
            break
        r = cv2.matchTemplate(frame_c, cv2.resize(template, (s, s)), cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (mx, s, loc)
    return best


def roi_signals(p):
    F = np.load(os.path.join(R, "npy", f"{p}_frames.npy"), mmap_mode="r")
    ts = np.load(os.path.join(R, "npy", f"{p}_stamps.npy")).astype(float)
    C = np.load(os.path.join(R, "crops", f"{p}.npy"), mmap_mode="r")
    T = len(F)
    sig = np.zeros((T, len(ROIS)), np.float64)
    box, scores = None, []
    for j in range(T):
        fr = (np.asarray(F[j], np.float32) - 1000.0) / 10.0
        if j % DET_EVERY == 0 or box is None:
            i = int(round(j * (len(C) - 1) / max(T - 1, 1)))        # time-matched supplied crop
            sc, s, (x, y) = find_box(fr, np.asarray(C[i], np.float32), None if box is None else box[2])
            scores.append(sc)
            if sc > 0.8 or box is None:
                box = (x, y, s)
        x, y, s = box
        face = cv2.resize(fr[y:y + s, x:x + s], (72, 72), interpolation=cv2.INTER_AREA)
        for k, (r0, r1, c0, c1) in enumerate(ROIS.values()):
            sig[j, k] = face[r0:r1, c0:c1].mean()
    return ts, sig, np.array(scores)


def load_hr(p):
    f = [x for x in os.listdir(os.path.join(R, "gt")) if x.lower().endswith(f"{p}_heartbeat.csv")][0]
    df = pd.read_csv(os.path.join(R, "gt", f), header=None, names=["t", "hr"])
    t = np.array([datetime.strptime(s, "%Y%m%d-%H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
                  for s in df.t])
    return t, df.hr.values.astype(float)


def build(p):
    ts, sig, scores = roi_signals(p)
    t_hr, hr = load_hr(p)
    t0, t1 = max(ts[0], t_hr[0]), min(ts[-1], t_hr[-1])
    grid = np.arange(t0, t1, 1.0 / FS)
    U = np.stack([np.interp(grid, ts, sig[:, k]) for k in range(sig.shape[1])], 1)
    win, step = int(WIN_SEC * FS), int(STEP_SEC * FS)
    rows = []
    for w, s0 in enumerate(range(0, len(grid) - win + 1, step)):
        a, b = grid[s0], grid[s0] + WIN_SEC
        m = (t_hr >= a) & (t_hr < b)
        gt = float(hr[m].mean()) if m.sum() >= 5 else np.nan
        for k, name in enumerate(ROIS):
            seg = U[s0:s0 + win, k]
            for dn, do in DETRENDS.items():
                sd = detrend_poly(seg, do)
                for bn, (lo, hi) in BANDS.items():
                    sb = bandpass(sd, lo, hi)
                    for en, est in ESTIMATORS.items():
                        h = est(sb, lo=lo, hi=hi)
                        rows.append((p, w, f"roi_{name}", dn, bn, en, gt, h,
                                     int(np.isfinite(h) and HR_MIN <= h <= HR_MAX)))
    df = pd.DataFrame(rows, columns=["person", "window", "signal", "detrend", "band", "estimator",
                                     "gt_hr", "pred_hr", "valid"])
    info = dict(person=p, frames=len(ts), fps=round(float((len(ts) - 1) / (ts[-1] - ts[0])), 2),
                overlap_s=round(float(t1 - t0), 1), windows=int(df.window.nunique()),
                match_score_min=round(float(scores.min()), 3), match_score_median=round(float(np.median(scores)), 3),
                gt_hr_mean=round(float(np.nanmean(hr)), 1))
    return df, info, (grid, U)


def oracle(P, Y):
    e = np.abs(P - Y[..., None])
    e = np.where(np.isfinite(e), e, np.inf).min(-1)
    return np.where(np.isfinite(e), e, np.nan)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    frames, infos = [], []
    for p in PEOPLE:
        df, info, (grid, U) = build(p)
        np.savez_compressed(os.path.join(OUT, f"{p}_roi.npz"), grid=grid, signals=U, roi_names=list(ROIS))
        frames.append(df); infos.append(info)
        print(json.dumps(info), flush=True)
    tab = pd.concat(frames, ignore_index=True)
    tab.to_csv(os.path.join(OUT, "lcas_estimates.csv"), index=False)

    # ---- arrays on common window indices
    nW = min(i["windows"] for i in infos)
    tab = tab[tab.window < nW].copy()
    tab["cand"] = tab.signal + "|" + tab.detrend + "|" + tab.band + "|" + tab.estimator
    cands = sorted(tab.cand.unique())
    P = np.full((5, nW, len(cands)), np.nan)
    Y = np.full((5, nW), np.nan)
    pi = {p: i for i, p in enumerate(PEOPLE)}
    ci = {c: i for i, c in enumerate(cands)}
    v = tab[tab.valid == 1]
    P[v.person.map(pi), v.window, v.cand.map(ci)] = v.pred_hr
    g = tab.drop_duplicates(["person", "window"])
    Y[g.person.map(pi), g.window] = g.gt_hr

    sig_of = np.array([c.split("|")[0] for c in cands])
    banks = {"all144": np.arange(len(cands))}
    banks.update({s: np.where(sig_of == s)[0] for s in sorted(set(sig_of))})
    assigns = list(itertools.product(*[[d for d in range(5) if d != r] for r in range(5)]))  # 4^5
    res = dict(windows_per_person=nW, n_assignments=len(assigns), people=infos, banks={})
    const = float(np.nanmean(np.abs(Y - np.nanmean(Y))))
    for name, idx in banks.items():
        Pb = P[:, :, idx]
        Er = oracle(Pb, Y)
        L_real = float(np.nanmean(Er))
        L_null = np.array([np.nanmean(oracle(Pb[list(a)], Y)) for a in assigns])
        per_real = np.nanmean(Er, 1)
        per_null = np.array([np.mean([np.nanmean(oracle(Pb[d][None], Y[r][None])) for d in range(5) if d != r])
                             for r in range(5)])
        with np.errstate(all="ignore"):
            fixed = np.nanmean(np.abs(Pb - Y[..., None]), axis=(0, 1))
        res["banks"][name] = dict(
            K=len(idx), L_real=round(L_real, 3), L_null_mean=round(float(L_null.mean()), 3),
            L_null_min=round(float(L_null.min()), 3), L_null_max=round(float(L_null.max()), 3),
            Delta=round(float(L_null.mean() - L_real), 3),
            exact_p_null_le_real=round(float(np.mean(L_null <= L_real)), 4),
            people_real_better=int((per_real < per_null).sum()),
            per_person_real=[round(float(x), 3) for x in per_real],
            per_person_null=[round(float(x), 3) for x in per_null],
            best_fixed=round(float(np.nanmin(fixed)), 3), constant_pred=round(const, 3))
        print(name, json.dumps(res["banks"][name]), flush=True)
    with open(os.path.join(HERE, "results/step3_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("saved step3_results.json")
