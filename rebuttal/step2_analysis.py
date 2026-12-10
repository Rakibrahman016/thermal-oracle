"""Step 2.3: RGB positive control vs thermal, same null protocol as Step 1.

For each bank: real oracle MAE, cross-participant same-condition donor null (200 assignments),
Delta = L_null - L_real, participant-clustered bootstrap CI (2000 reps over subjects),
subject-level Wilcoxon, best fixed setting, Ku, and the oracle at matched k valid candidates.
Thermal banks are recomputed with the same code, so the comparison is like for like.
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run from the repository root: inputs in data/, outputs in results/
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

N_DONOR, N_BOOT, SEED = 200, 2000, 2027
LO, HI = 45.0, 180.0


def to_array(df, ref_col):
    df = df.copy()
    df["cand"] = df.signal + "|" + df.detrend + "|" + df.band + "|" + df.estimator
    videos, wins, cands = sorted(df.video.unique()), sorted(df.win_start_s.unique()), sorted(df.cand.unique())
    iv = df.video.map({v: i for i, v in enumerate(videos)}).values
    iw = df.win_start_s.map({w: i for i, w in enumerate(wins)}).values
    ic = df.cand.map({c: i for i, c in enumerate(cands)}).values
    P = np.full((len(videos), len(wins), len(cands)), np.nan)
    pred = df.pred_hr.values.astype(float).copy()
    pred[df.valid.values != 1] = np.nan
    P[iv, iw, ic] = pred
    Y = np.full((len(videos), len(wins)), np.nan)
    Y[iv, iw] = df[ref_col].values
    meta = df.drop_duplicates("video").set_index("video").loc[videos]
    return P, Y, meta.subject.values, meta.condition.values, np.array(cands)


def oracle(bank, ref):
    e = np.abs(bank - ref[..., None])
    e = np.where(np.isfinite(e), e, np.inf).min(-1)
    return np.where(np.isfinite(e), e, np.nan)


def ku(L, y):
    t = np.linspace(0, HI - LO, 2001)
    y = y[np.isfinite(y)]
    frac = np.clip((np.minimum(y[:, None] + t, HI) - np.maximum(y[:, None] - t, LO)) / (HI - LO), 0, 1)
    lo, hi = 0.01, 1e5
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if np.trapezoid((1 - frac) ** mid, t, axis=1).mean() > L:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def analyse(P, Y, subj, cond, label, do_k=False):
    rng = np.random.default_rng(SEED)
    V = len(subj)
    pool = [np.where((cond == cond[r]) & (subj != subj[r]))[0] for r in range(V)]
    donors = np.array([[rng.choice(pool[r]) for r in range(V)] for _ in range(N_DONOR)])
    E_real = oracle(P, Y)
    E_null = np.stack([oracle(P[d], Y) for d in donors])
    ok = np.isfinite(Y)
    L_real = np.nanmean(E_real[ok])
    L_null = np.array([np.nanmean(E[ok]) for E in E_null])

    with np.errstate(all="ignore"):
        fixed = np.nanmean(np.abs(P - Y[..., None]), axis=(0, 1))
    bf = int(np.nanargmin(fixed))

    # participant-clustered bootstrap: per-recording window sums
    n_r = np.isfinite(E_real).sum(1)
    s_real = np.nansum(E_real, 1)
    with np.errstate(all="ignore"):
        pv_null = np.nanmean(np.nanmean(E_null, 2), 0)
    s_null = pv_null * n_r
    subjects = sorted(set(subj))
    idx = {s: np.where(subj == s)[0] for s in subjects}
    D = []
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))])
        D.append((np.nansum(s_null[rows]) - np.nansum(s_real[rows])) / n_r[rows].sum())
    sr = np.array([np.nansum(s_real[idx[s]]) / n_r[idx[s]].sum() for s in subjects])
    sn = np.array([np.nansum(s_null[idx[s]]) / n_r[idx[s]].sum() for s in subjects])
    good = np.isfinite(sr) & np.isfinite(sn)

    # matched number of valid candidates k per window (real and donor drawn alike)
    km = {}
    for k in ((5, 10, 24) if do_k else ()):
        Lr, Ln = [], []
        for rep in range(10):
            d = donors[rep]
            er, en = [], []
            for v in range(V):
                for w in range(P.shape[1]):
                    if not ok[v, w]:
                        continue
                    a = np.flatnonzero(np.isfinite(P[v, w]))
                    b = np.flatnonzero(np.isfinite(P[d[v], w]))
                    if len(a) >= k and len(b) >= k:
                        er.append(np.abs(P[v, w, rng.choice(a, k, replace=False)] - Y[v, w]).min())
                        en.append(np.abs(P[d[v], w, rng.choice(b, k, replace=False)] - Y[v, w]).min())
            Lr.append(np.mean(er)); Ln.append(np.mean(en))
        km[k] = dict(L_real=round(float(np.mean(Lr)), 3), L_null=round(float(np.mean(Ln)), 3),
                     Delta=round(float(np.mean(Ln) - np.mean(Lr)), 3))

    y = Y[ok & np.isfinite(E_real)]
    res = dict(bank=label, K=P.shape[2], windows=int((ok & np.isfinite(E_real)).sum()),
               L_real=round(float(L_real), 3), L_null=round(float(L_null.mean()), 3),
               L_null_2_5_97_5=[round(float(x), 3) for x in np.percentile(L_null, [2.5, 97.5])],
               Delta=round(float(L_null.mean() - L_real), 3),
               Delta_CI_participant=[round(float(x), 3) for x in np.percentile(D, [2.5, 97.5])],
               donor_assignments_null_le_real=int((L_null <= L_real).sum()),
               subjects_real_better=int((sr[good] < sn[good]).sum()), n_subjects=int(good.sum()),
               wilcoxon_p=float(wilcoxon(sn[good], sr[good]).pvalue),
               best_fixed=str(bf), L_fixed_best=round(float(fixed[bf]), 3),
               Ku_real=round(ku(L_real, y), 1), Ku_null=round(ku(L_null.mean(), y), 1),
               matched_k=km)
    print(json.dumps(res), flush=True)
    return res


def banks_from(df, sig_groups, ref_col, prefix):
    out = []
    for name, sigs in sig_groups.items():
        sub = df[df.signal.isin(sigs)]
        P, Y, subj, cond, cands = to_array(sub, ref_col)
        r = analyse(P, Y, subj, cond, f"{prefix}:{name}", do_k=P.shape[2] >= 144)
        r["best_fixed"] = cands[int(r["best_fixed"])]
        out.append(r)
    return out


if __name__ == "__main__":
    rgb = pd.read_csv("data/rgb_stage2_estimates.csv")
    th = pd.read_csv("data/stage2_estimates.csv", usecols=["video", "subject", "condition", "win_start_s", "signal",
                                                     "detrend", "band", "estimator", "gt_hr", "pred_hr", "valid"])
    rois = ["forehead", "periorbital", "perinasal", "cheek_left", "cheek_right", "full_face"]
    rgb_groups = {"main168": [f"rgb_green_{r}" for r in rois] + ["rgb_pos_full_face"],
                  "pos144": [f"rgb_pos_{r}" for r in rois]}
    rgb_groups.update({f"green_{r}": [f"rgb_green_{r}"] for r in rois})
    rgb_groups.update({"pos_full_face": ["rgb_pos_full_face"], "pos_perinasal": ["rgb_pos_perinasal"]})
    th_groups = {"all168": sorted(th.signal.unique())}
    th_groups.update({f"{r}": [f"roi_{r}"] for r in rois})

    results = {"thermal_paper_ref": banks_from(th, th_groups, "gt_hr", "thermal"),
               "rgb_paper_ref": banks_from(rgb, rgb_groups, "gt_hr", "rgb"),
               "rgb_rgbclock_ref": banks_from(rgb, {k: rgb_groups[k] for k in ("main168", "pos144", "pos_full_face")},
                                              "gt_hr_rgb", "rgb_rgbref")}
    with open("results/step2_results.json", "w") as f:
        json.dump(results, f, indent=1)
    print("saved step2_results.json")
