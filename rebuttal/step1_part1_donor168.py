"""Step 1, part 1: cross-participant donor null at K = 168.

For each recording r (participant p, condition c), pick a donor recording from a different
participant, same condition. The donor's 168 candidate estimates at the same window index are
scored against r's reference. Oracle MAE of the donor bank = L_or(null).
Delta_168 = L_or(null) - L_or(real). Repeated over 100 random donor assignments.
Invalid candidates (not finite, or outside 45-180 bpm) are dropped, as in the paper.
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run from the repository root: inputs in data/, outputs in results/
import json
import numpy as np
import pandas as pd

N_ASSIGN = 100
rng = np.random.default_rng(2027)

cols = ["video", "subject", "condition", "win_start_s", "signal", "detrend", "band",
        "estimator", "gt_hr", "pred_hr", "valid"]
df = pd.read_csv("data/stage2_estimates.csv", usecols=cols)
df["cand"] = df.signal + "|" + df.detrend + "|" + df.band + "|" + df.estimator

videos = sorted(df.video.unique())
wins = sorted(df.win_start_s.unique())
cands = sorted(df.cand.unique())
V, W, K = len(videos), len(wins), len(cands)
iv = df.video.map({v: i for i, v in enumerate(videos)}).values
iw = df.win_start_s.map({w: i for i, w in enumerate(wins)}).values
ic = df.cand.map({c: i for i, c in enumerate(cands)}).values

P = np.full((V, W, K), np.nan)                       # predictions, NaN = invalid
pred = df.pred_hr.values.astype(float)
pred[df.valid.values != 1] = np.nan
P[iv, iw, ic] = pred
Y = np.full((V, W), np.nan)                          # reference HR per window
Y[iv, iw] = df.gt_hr.values

meta = df.drop_duplicates("video").set_index("video").loc[videos]
subj, cond = meta.subject.values, meta.condition.values


def oracle(bank, ref):
    """Per-window oracle error: min over valid candidates of |pred - ref|. NaN if none valid."""
    e = np.abs(bank - ref[..., None])
    e = np.where(np.isfinite(e), e, np.inf).min(-1)
    return np.where(np.isfinite(e), e, np.nan)


E_real = oracle(P, Y)
L_real = np.nanmean(E_real)

# paper's original donor (next recording in sorted order), for contrast
nxt = np.array([(i + 1) % V for i in range(V)])
L_paper = np.nanmean(oracle(P[nxt], Y))

pool = [np.where((cond == cond[r]) & (subj != subj[r]))[0] for r in range(V)]
L_null, n_win, per_video_null = [], [], []
for a in range(N_ASSIGN):
    donor = np.array([rng.choice(pool[r]) for r in range(V)])
    assert not np.any(subj[donor] == subj) and np.all(cond[donor] == cond)
    E = oracle(P[donor], Y)
    L_null.append(np.nanmean(E))
    n_win.append(int(np.isfinite(E).sum()))
    per_video_null.append(np.nanmean(E, axis=1))
L_null = np.array(L_null)
pv_null = np.mean(per_video_null, axis=0)
pv_real = np.nanmean(E_real, axis=1)
delta = L_null - L_real

res = dict(
    K=K, n_assignments=N_ASSIGN, windows_real=int(np.isfinite(E_real).sum()),
    donor_windows_min=min(n_win), donor_windows_max=max(n_win),
    L_real=round(float(L_real), 3),
    L_null_mean=round(float(L_null.mean()), 3),
    L_null_sd=round(float(L_null.std(ddof=1)), 3),
    L_null_min=round(float(L_null.min()), 3),
    L_null_max=round(float(L_null.max()), 3),
    L_null_2_5_97_5=[round(float(x), 3) for x in np.percentile(L_null, [2.5, 97.5])],
    Delta_mean=round(float(delta.mean()), 3),
    Delta_2_5_97_5=[round(float(x), 3) for x in np.percentile(delta, [2.5, 97.5])],
    assignments_null_le_real=int((L_null <= L_real).sum()),
    L_paper_donor_same_person=round(float(L_paper), 3),
    recordings_real_better_than_avg_null=int((pv_real < pv_null).sum()),
    n_recordings=V,
)
print(json.dumps(res, indent=1))
with open("results/step1_part1_results.json", "w") as f:
    json.dump(res, f, indent=1)
np.savetxt("results/step1_part1_null_L.csv", L_null, fmt="%.4f", header="L_or(null) per assignment, K=168")
