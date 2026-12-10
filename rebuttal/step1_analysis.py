"""Step 1 quick wins on stage2_estimates.csv.

1. Cross-participant donor null (same condition, different subject) at K=168 and per signal (K=24),
   repeated over many random donor assignments.
   Also the paper's original donor ("next recording in sorted order") for reference.
2. Participant-clustered bootstrap CIs (resample the 24 subjects).
3. Matched windows / matched candidate masks (coverage check).
4. Ku (uniform-equivalent count) per bank, real and donor.

Delta_K = L_or(null) - L_or(real). Positive = the real bank beats the donor bank.
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run from the repository root: inputs in data/, outputs in results/
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RNG = np.random.default_rng(2027)
N_DONOR = 200       # random cross-participant donor assignments
N_BOOT = 2000       # participant bootstrap reps
LO, HI = 45.0, 180.0

# ---------------------------------------------------------------- load
COLS = ["video", "subject", "condition", "win_start_s", "signal", "detrend",
        "band", "estimator", "gt_hr", "pred_hr", "valid"]
df = pd.read_csv("data/stage2_estimates.csv", usecols=COLS)
df["cand"] = df["signal"] + "|" + df["detrend"] + "|" + df["band"] + "|" + df["estimator"]

videos = sorted(df["video"].unique())
wins = sorted(df["win_start_s"].unique())
cands = sorted(df["cand"].unique())            # sorted -> grouped by signal
signals = sorted(df["signal"].unique())
vi = {v: i for i, v in enumerate(videos)}
wi = {w: i for i, w in enumerate(wins)}
ci = {c: i for i, c in enumerate(cands)}
V, W, K = len(videos), len(wins), len(cands)

P = np.full((V, W, K), np.nan)
iv, iw, ic = df["video"].map(vi).values, df["win_start_s"].map(wi).values, df["cand"].map(ci).values
pred = df["pred_hr"].values.astype(float)
pred[df["valid"].values != 1] = np.nan          # paper rule: invalid rows dropped
P[iv, iw, ic] = pred
Y = np.full((V, W), np.nan)
Y[iv, iw] = df["gt_hr"].values

meta = df.drop_duplicates("video").set_index("video").loc[videos, ["subject", "condition"]]
subj = meta["subject"].values
cond = meta["condition"].values
subjects = sorted(set(subj))
sig_of_cand = np.array([c.split("|")[0] for c in cands])
banks = {"all168": np.arange(K)}
for s in signals:
    banks[s] = np.where(sig_of_cand == s)[0]

# ---------------------------------------------------------------- helpers
def oracle_err(Pb, Yb):
    """Per-window oracle abs error. Pb: (..., W, k), Yb: (..., W). NaN if no valid candidate."""
    e = np.abs(Pb - Yb[..., None])
    with np.errstate(all="ignore"):
        out = np.nanmin(e, axis=-1)
    return out


def ku_from_L(L, y):
    """Uniform-equivalent count: K such that E[min_i |U_i - y|] (U ~ U[45,180], averaged over the
    observed y) equals L. Exact edge-aware version, solved by bisection on continuous K."""
    t = np.linspace(0, HI - LO, 4001)
    y = y[np.isfinite(y)]
    # length of [y-t, y+t] ∩ [LO, HI], per y and t
    cover = np.minimum(y[:, None] + t[None], HI) - np.maximum(y[:, None] - t[None], LO)
    frac = np.clip(cover / (HI - LO), 0, 1)

    def expected(k):
        surv = (1 - frac) ** k
        return np.trapezoid(surv, t, axis=1).mean()

    lo, hi = 0.01, 1e5
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if expected(mid) > L:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def ku_simple(L):
    """Interior approximation of Eq. (4): L = (HI-LO) / (2 (K+1))."""
    return (HI - LO) / (2 * L) - 1


# ---------------------------------------------------------------- donor assignments
same_cond_other_subj = [np.where((cond == cond[r]) & (subj != subj[r]))[0] for r in range(V)]
donor_reps = np.stack([np.array([RNG.choice(same_cond_other_subj[r]) for r in range(V)])
                       for _ in range(N_DONOR)])                       # (N_DONOR, V)
next_rec = np.array([(r + 1) % V for r in range(V)])                    # paper's original donor
print("paper donor same subject:", np.mean(subj[next_rec] == subj), "of recordings")

# ---------------------------------------------------------------- core computation per bank
results = {}
per_video = {}   # bank -> dict of per-video arrays, for bootstrap
for bname, idx in banks.items():
    Pr = P[:, :, idx]
    E_real = oracle_err(Pr, Y)                                          # (V, W)
    # donor: donor's predictions scored against the receiver's reference
    E_null = np.stack([oracle_err(Pr[d], Y) for d in donor_reps])       # (N_DONOR, V, W)
    E_next = oracle_err(Pr[next_rec], Y)

    # matched-mask variant: per window, keep only candidate slots valid in both banks
    E_real_m, E_null_m = [], []
    for d in donor_reps[:50]:
        both = np.isfinite(Pr) & np.isfinite(Pr[d])
        E_real_m.append(oracle_err(np.where(both, Pr, np.nan), Y))
        E_null_m.append(oracle_err(np.where(both, Pr[d], np.nan), Y))
    E_real_m, E_null_m = np.stack(E_real_m), np.stack(E_null_m)

    # window set: real has a valid candidate; donor windows with none are dropped per rep
    L_real = np.nanmean(E_real)
    L_null_reps = np.nanmean(E_null, axis=(1, 2))
    L_next = np.nanmean(E_next)
    # per-video means (for bootstrap / subject tests)
    with np.errstate(all="ignore"):
        pv_real = np.nanmean(E_real, axis=1)                             # (V,)
        pv_null = np.nanmean(np.nanmean(E_null, axis=2), axis=0)         # (V,) averaged over donor reps
        pv_next = np.nanmean(E_next, axis=1)
    per_video[bname] = dict(real=pv_real, null=pv_null, next=pv_next,
                            nwin_real=np.isfinite(E_real).sum(1))

    yy = Y[np.isfinite(E_real)]
    results[bname] = dict(
        K=len(idx),
        windows_real=int(np.isfinite(E_real).sum()),
        L_real=float(L_real),
        L_null_mean=float(L_null_reps.mean()),
        L_null_p2_5=float(np.percentile(L_null_reps, 2.5)),
        L_null_p97_5=float(np.percentile(L_null_reps, 97.5)),
        L_null_min=float(L_null_reps.min()),
        frac_donor_reps_null_le_real=float(np.mean(L_null_reps <= L_real)),
        Delta_mean=float(L_null_reps.mean() - L_real),
        L_paper_donor=float(L_next),
        Delta_paper_donor=float(L_next - L_real),
        L_real_matchedmask=float(np.nanmean(E_real_m)),
        L_null_matchedmask=float(np.nanmean(E_null_m)),
        Delta_matchedmask=float(np.nanmean(E_null_m) - np.nanmean(E_real_m)),
        mean_valid_cands_real=float(np.isfinite(Pr).sum(-1).mean()),
        Ku_real=ku_from_L(L_real, yy),
        Ku_null=ku_from_L(L_null_reps.mean(), yy),
        Ku_real_simple=float(ku_simple(L_real)),
    )
    print(bname, {k: round(v, 3) if isinstance(v, float) else v for k, v in results[bname].items()})

# ---------------------------------------------------------------- participant-clustered bootstrap
subj_idx = {s: np.where(subj == s)[0] for s in subjects}

# best fixed setting (chosen on full data, as in the paper)
with np.errstate(all="ignore"):
    fixed_mae = np.nanmean(np.abs(P - Y[..., None]), axis=(0, 1))
best_fixed = int(np.nanargmin(fixed_mae))
E_fix = np.abs(P[:, :, best_fixed] - Y)
pv_fix_sum = np.nansum(E_fix, axis=1)
pv_fix_n = np.isfinite(E_fix).sum(1)

boot = {}
for bname in banks:
    pv = per_video[bname]
    n = pv["nwin_real"]
    # window-weighted sums so bootstrap estimate equals the pooled MAE on the full sample
    sums = {k: pv[k] * n for k in ("real", "null", "next")}
    stats = []
    for _ in range(N_BOOT):
        draw = RNG.choice(subjects, size=len(subjects), replace=True)
        rows = np.concatenate([subj_idx[s] for s in draw])
        nn = n[rows].sum()
        Lr = np.nansum(sums["real"][rows]) / nn
        Ln = np.nansum(sums["null"][rows]) / nn
        Lx = np.nansum(sums["next"][rows]) / nn
        Lf = np.nansum(pv_fix_sum[rows]) / pv_fix_n[rows].sum()
        stats.append((Lr, Ln, Ln - Lr, Lx - Lr, Lf))
    stats = np.array(stats)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    # subject-level paired test: real vs cross-subject null
    s_real = np.array([np.nanmean(pv["real"][subj_idx[s]]) for s in subjects])
    s_null = np.array([np.nanmean(pv["null"][subj_idx[s]]) for s in subjects])
    w = wilcoxon(s_null, s_real)
    boot[bname] = dict(
        L_real_CI=ci(stats[:, 0]), L_null_CI=ci(stats[:, 1]),
        Delta_CI=ci(stats[:, 2]), Delta_paper_donor_CI=ci(stats[:, 3]),
        L_fix_CI=ci(stats[:, 4]),
        subjects_real_better=int((s_real < s_null).sum()), n_subjects=len(subjects),
        wilcoxon_p=float(w.pvalue),
    )
    print(bname, boot[bname])

# ---------------------------------------------------------------- matched windows (coverage)
# windows where every K=24 bank has >=1 valid candidate AND the best fixed setting is valid
ok = np.isfinite(P[:, :, best_fixed])
for s in signals:
    ok &= np.isfinite(P[:, :, banks[s]]).any(-1)
matched = {"n_windows": int(ok.sum()), "of": int(V * W),
           "best_fixed": cands[best_fixed],
           "L_fix_best": float(np.nanmean(E_fix[ok])),
           "L_fix_best_all_windows": float(np.nanmean(E_fix)),
           "constant_pred": float(np.abs(Y[ok] - Y.mean()).mean())}
for bname, idx in banks.items():
    Er = oracle_err(P[:, :, idx], Y)
    En = np.stack([oracle_err(P[:, :, idx][d], Y) for d in donor_reps[:50]])
    fm = np.nanmean(np.abs(P[:, :, idx] - Y[..., None])[ok], axis=0)
    matched[bname] = dict(L_or_real=float(np.nanmean(Er[ok])),
                          L_or_null=float(np.nanmean(En[:, ok])),
                          Delta=float(np.nanmean(En[:, ok]) - np.nanmean(Er[ok])),
                          L_fix_best_in_bank=float(np.nanmin(fm)))
print("matched windows:", json.dumps(matched, indent=1))

# matched number of valid candidates: subsample the full bank to k valid per window
k_match = []
for k in (5, 10, 24, 50):
    Lr, Ln = [], []
    for rep in range(20):
        d = donor_reps[rep]
        Pr, Pn = P, P[d]
        er, en = np.full((V, W), np.nan), np.full((V, W), np.nan)
        for v in range(V):
            for w_ in range(W):
                a = np.where(np.isfinite(Pr[v, w_]))[0]
                b = np.where(np.isfinite(Pn[v, w_]))[0]
                if len(a) >= k and len(b) >= k:
                    er[v, w_] = np.abs(Pr[v, w_, RNG.choice(a, k, replace=False)] - Y[v, w_]).min()
                    en[v, w_] = np.abs(Pn[v, w_, RNG.choice(b, k, replace=False)] - Y[v, w_]).min()
        Lr.append(np.nanmean(er)); Ln.append(np.nanmean(en))
    k_match.append(dict(k=k, L_real=float(np.mean(Lr)), L_null=float(np.mean(Ln)),
                        Delta=float(np.mean(Ln) - np.mean(Lr))))
    print("matched valid count", k_match[-1])

out = dict(settings=dict(N_DONOR=N_DONOR, N_BOOT=N_BOOT, seed=2027),
           paper_donor_same_subject_frac=float(np.mean(subj[next_rec] == subj)),
           banks=results, bootstrap=boot, matched_windows=matched, matched_valid_count=k_match)
with open("results/step1_results.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved step1_results.json")
