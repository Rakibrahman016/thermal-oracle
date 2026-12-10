# Oracle-inflation

Code and result tables for:

**How Much Does Oracle Selection Inflate? Realistic Search Sizes and a
Perfusion-Based Thermal Cardiac Null**


Two things are measured here. First, how much a ground-truth oracle bound
is inflated by the act of selecting among candidate configurations, as a
function of how many candidates are searched. Second, a null result on
facial thermal video that provides the substrate for that measurement:
because the cardiac signal is demonstrably absent, any apparent skill the
oracle shows must come from the selection itself.

## Headline numbers

| Quantity | Value |
|---|---|
| Constant predictor (always 74.6 bpm) | 8.61 bpm MAE |
| Best fixed configuration of 168 | 10.74 bpm |
| Best quality index (zero-crossing rate) | 18.03 bpm |
| Oracle over all 168 candidates | 0.91 bpm |
| Oracle on a **different subject's** thermal signal | 4.62 bpm (vs 4.61 for the correct subject) |

Oracle score against candidate-set size K:

| K | 1 | 5 | 10 | 20 | 168 |
|---|---|---|---|---|---|
| Oracle | 27.38 | 7.85 | 4.65 | 2.82 | 0.91 |
| Best fixed | 27.38 | 15.77 | 14.08 | 12.50 | 10.74 |

Five candidates are enough for a signal-free estimator to beat the
constant predictor. Ten recover 96% of the inflation available at 168.

![Oracle inflation against candidate-set size](figures/fig_candidates.png)

*Nothing about the data changes along the horizontal axis. Only the
number of candidates searched changes, and the oracle drops below the
constant predictor at K = 5.*

## Reproducing the headline result without the dataset

The inflation measurement needs only the per-window estimate table, not
the video. Point `BASE` at the directory holding `stage2/stage2_estimates.csv`
and run:

```
python pipeline/stage4_candidate_count.py
```

This regenerates the candidate-count table, the split-half check and the
figure above in a few minutes.

## Requirements

Python 3.10 or newer, with numpy, scipy, pandas and matplotlib.

```
pip install numpy scipy pandas matplotlib
```

The RGB and LCAS scripts in `rebuttal/` also need `opencv-python`.

The dataset is [iBVP](https://doi.org/10.3390/electronics13071334) (Joshi
and Cho, 2024), which must be obtained from its authors. Some scripts
additionally need an rPPG-Toolbox preprocessed cache; see below.

## Configuration

Every script has a configuration block at the top with empty path
strings. Fill these in before running; a script exits with a message if
they are left blank.

| Name | What it points at |
|---|---|
| `DATASET` | root of `iBVP_Dataset_ready`, one folder per session |
| `CACHE` | rPPG-Toolbox preprocessed cache for the fold being analysed, holding `<video>_input<N>.npy` and `<video>_label<N>.npy` |
| `ROOT` / `BASE` | working directory holding stage outputs |
| `OUTDIR` / `OUT` | where a script writes its tables and figures |

## Order of execution

The stage scripts build on each other and should be run in order. The
check scripts are independent and can be run at any point.

### Pipeline

| Script | What it does |
|---|---|
| `stage0_inventory.py` | verifies the dataset: 96 sessions, 24 subjects, frame counts, reference quality columns |
| `stage1_build_signals.py` | assembles the per-recording signal store from the cache and the model predictions |
| `stage2_estimates.py` | the main table: 7 signals x 3 bands x 2 detrends x 4 estimators, 10 s windows at 1 s hop, giving 6,816 windows and 1,145,088 rows |
| `stage3_oracle.py` | performance levels, quality-index ranking, rejection curves |
| `stage2b_controls.py` | the same estimation over permutation controls (white, pink, shuffled, different subject) |
| `stage3b_oracle_controls.py` | oracle and deployable scores for real signals against controls |
| `stage4_candidate_count.py` | inflation against candidate-set size, and the split-half transfer check |

### Checks

| Script | Question it answers |
|---|---|
| `check_cache.py` | are the training labels intact? (yes: sharp cardiac peaks, 81–99% band power) |
| `check_crops.py` | are the face crops correctly placed and unsaturated? |
| `check_raw_pulse.py` | is quantisation the limiting factor at 16 bits? (no) |
| `check_roi_pulse.py` | does any facial region track heart rate? (no: \|r\| ≤ 0.20 across six regions) |
| `check_lag_sweep.py` | does a delayed thermal response recover the correlation? (no, at any lag from −30 to +30 s) |

![Thermal heart rate against the reference](figures/fig1_scatter.png)

*No facial region tracks heart rate. Estimates concentrate at 45–55 bpm
regardless of a reference spanning 53–97 bpm.*

![Real signals against permutation controls](figures/fig2_controls.png)

*Under oracle selection, a thermal signal taken from a different subject
scores as well as the correct one.*

### Comparison against prior work

| Script | What it does |
|---|---|
| `omit_hr_ibvp.py` | reimplements the OMIT + Welch cardiac pipeline and runs it on iBVP at 30 Hz and at 7.5 Hz, with wrong-subject controls |
| `omit_resp_ibvp.py` | the identical pipeline in the respiratory band, as a positive control |

`stage4_candidate_count.py` reads the table written by
`stage2_estimates.py` and needs no video access, so the headline
inflation result can be reproduced in minutes once that table exists.

## Additional analyses (review stage)

Three further analyses test the null more strictly and check that the
protocol detects a pulse when one is present. Scripts are in `rebuttal/`.

| Analysis | Result |
|---|---|
| Cross-participant donor null, full bank (K = 168, 200 random same-condition donor assignments) | oracle 0.914 bpm with own candidates, 0.908 bpm with donor candidates; Δ168 = −0.006 bpm, participant-clustered bootstrap 95% CI [−0.074, 0.060]; own bank better for 11 of 24 participants (Wilcoxon p = 0.86) |
| RGB positive control (same recordings, regional green means and POS, K = 168) | 0.413 against 0.756 bpm; Δ168 = 0.343 [0.227, 0.472]; own bank better for all 24 participants (p = 1.2e-7); no donor assignment reaches the own bank in RGB, against 124 of 200 in thermal |
| Identical windows and coverage | on the 4,335 windows valid for all banks, Δ168 = −0.001 bpm; with 5, 10 or 24 valid candidates per window, Δ stays below 0.10 bpm in thermal and reaches 0.73 to 1.32 bpm in RGB |
| Second thermal dataset (LCAS, five participants, oximeter reference, K = 144) | exact null over all 1,024 cross-participant assignments: 1.186 against 1.091 bpm (p = 0.78) |

The thermal oracle gain is matched by candidates from other participants,
while the same test separates real from donor candidates in RGB.

| Script | What it does |
|---|---|
| `step1_part1_donor168.py` | cross-participant donor null at K = 168 |
| `step1_analysis.py` | donor null at K = 168 and per signal (K = 24), participant-clustered bootstrap intervals, matched windows, Ku per bank |
| `step2_extract_rgb.py` | RGB means of the paper's six regions from the iBVP RGB frames |
| `step2_estimates_rgb.py` | RGB candidate table with the paper's own stage-2 settings and validity rule |
| `step2_analysis.py` | RGB positive control against thermal with the same null protocol |
| `step3_lcas.py` | the same protocol on the LCAS thermal dataset, with an exact null |

Run them from the repository root. They read the stage-2 table from
`data/stage2_estimates.csv` (copy it there from the pipeline output) and
write to `data/` and `results/`. Set `DATA` (iBVP root) in the two RGB
scripts and `R` (LCAS root) in `step3_lcas.py` before running.

## Repository layout

```
figures/            the three figures reproduced above
pipeline/           stage0 to stage4, run in numerical order
checks/             independent verification scripts
OMIT_comparison/    comparison against prior work
rebuttal/           additional analyses: cross-participant null, RGB control, LCAS
```

Run the pipeline scripts from inside `pipeline/`. `stage2b_controls.py`
imports its filters, estimators and region definitions directly from
`stage2_estimates.py`, so control processing is identical to the main
path by construction rather than by assertion.

Per-recording diagnostic plots are not included; the check scripts
regenerate them.

## Notes on two of the scripts

**`omit_hr_ibvp.py`** is a reimplementation from the method description
in Álvarez Casado et al. (arXiv:2602.12361), not the authors' own code:
the released repository contains the region front end but not the
estimator. It is verified on synthetic signals; it recovers a 72 bpm
pulse buried under noise and drift to within 0.02 bpm, and returns
scattered values when no pulse is present.

**`omit_resp_ibvp.py`** derives its respiration reference from the ear
PPG, because iBVP ships no respiration sensor. Note that the released
reference is high-pass filtered: on a representative recording, 99.36% of
its power lies in the cardiac band and 0.00% in the respiratory band, so
methods based on slow baseline wander cannot work on this dataset. Two
derivations that survive that filtering are used instead: amplitude
modulation of the pulse peaks, and respiratory sinus arrhythmia from the
interbeat-interval series. A recording is retained only where the two
agree to within 3 rpm, which holds for 20 of 96.

## Limitations

One dataset, one long-wave sensor class, 24 subjects. Regions are fixed
rectangles inside an aligned crop rather than landmark-driven. The
respiration control covers 20 of 96 recordings, and reference quality
labels do not predict which recordings fail the agreement check
(r = 0.02), so the cause is unresolved. The learned-model row comes from
runs whose validation loss sat at 1.0 from the first epoch in all eight
folds; under a negative-Pearson objective that denotes zero correlation
rather than divergence, but the original training environment could not
be reproduced to test lower learning rates directly. No conclusion in the
paper depends on it: the analysis is otherwise model-free.

## Citation

Bibliographic details will be added once the paper's status is known.

## License

MIT
