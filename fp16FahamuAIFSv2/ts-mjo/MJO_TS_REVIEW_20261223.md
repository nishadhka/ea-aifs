# MJO and TS: why Fahamu's AIFS-ENS entries fail, what was fixed, and where to go next

Brief for an independent reviewer (e.g. a stronger model). It states what is known, what is
assumed, and what still needs checking. Written 2026-12-23, after DJF 2026 competition week 1
(init Thu 12 Nov 2026) was published. Team **Fahamu**; entries **`fp16FahamuAIFSv2`** (raw 51-member
AIFS-ENS v2, fp16 inference on Colab) and **`bcfp16FahamuAIFSv2`** (the same members bias-corrected
with a same-date 20-year × 11-member hindcast).

**Asks for the reviewer** (section 8 has details):
1. Check that the MJO correction and the TS binning in section 6 are free of errors.
2. Judge whether the MJO and TS problems are in our post-processing or in running AIFS-ENS v2 at
   O96/fp16, using the comparison with other teams (section 2).
3. Advise whether to explore NeuralGCM (section 7), and how, given the constraints in section 9.

---

## 1. DJF 2026 week 1: published scores

These are period RPSS values (MJO is a Brier skill score). The leaderboard JSON is at
`https://aiweatherquest.ecmwf.int/wp-content/uploads/leaderboards/DJF%202026.json`.

| Variable | Window | fp16 (rank) | bcfp16 (rank) | Median | Best |
|---|---|---|---|---|---|
| MJO | 1 (+21 d) | −0.516 (#47/51) | −0.604 (#48) | 0.103 | 0.881 |
| MJO | 2 (+28 d) | +0.145 (#28) | −0.429 (#48) | 0.154 | 0.852 |
| TS, SWIO+SEIO average | 1 | 0.000 (#33/48) | 0.000 (#34) | 0.552 | 1.000 |
| TS, SWIO+SEIO average | 2 | −0.457 (#32) | −0.703 (#40) | −0.392 | 0.407 |
| tas/mslp/pr average | 1 | 0.205 (#15/73) | 0.197 (#27) | 0.180 | 0.256 |
| tas/mslp/pr average | 2 | 0.077 (#55) | 0.100 (#53) | 0.131 | 0.211 |

**Replication.** `replicate_leaderboard.py` re-scores our 18 submitted files, taken from ECBox
`forecast_submissions/20261112/`. It uses AI-WQ's own functions, observations, climatologies and
land-sea mask. It reproduced **every** number above exactly, for both models and both windows.
MJO window 1 is the +21-day valid date and window 2 the +28-day. The published TS scores were
made with the package-3.35 tercile rule (see section 5).

## 2. Same model, very different MJO and TS results

Other teams' entries in week 1:

| Entry | Model | MJO w1 | MJO w2 | TS w1 | TS w2 |
|---|---|---|---|---|---|
| AIFS / AIFSgaia | AIFS (ECMWF team) | **+0.776** (#4) | +0.481 | −0.311 | **+0.351** (#4) |
| AIFS / AIFSmultimodel | AIFS | +0.739 | +0.529 | −0.375 | +0.170 |
| AIFS / AIFSthalassa | AIFS | +0.723 | **+0.832** (#2) | −0.490 | −0.379 |
| AIFS / AIFShera | AIFS | +0.664 | +0.106 | −0.451 | **+0.352** (#3) |
| AIFS / AIFSens | AIFS-ENS | +0.175 | +0.741 (#3) | n/a | n/a |
| NeuralGCM2 / NeuralGCM2debiased | NeuralGCM (hybrid) | **+0.815** (#2) | +0.213 | **+1.000** | −0.380 |
| NeuralGCM2 / NeuralGCMRaw | NeuralGCM | +0.812 (#3) | +0.254 | +1.000 | −0.317 |
| NeuralGCM2 / NeuralGCM2PC | NeuralGCM | +0.763 | +0.154 | +1.000 | −0.400 |
| **Fahamu / fp16FahamuAIFSv2** | AIFS-ENS v2, O96 fp16, 51 members | −0.516 | +0.145 | 0.000 | −0.457 |

What this shows:
- **MJO:** the AIFS family scores +0.66 to +0.78 in window 1 and we score −0.52. With the same
  model, that gap points at our MJO *index processing* more than at AIFS. Section 3 confirms it.
- **TS:** AIFS entries also do badly in window 1 (all four scored between −0.31 and −0.49). The
  week-1 Indian Ocean storms seem hard for AIFS in general. NeuralGCM put everything on "above"
  and scored 1.0.
- **Not known:** how the AIFS-team entries are built (resolution, members, index method, storm
  detection). This would be the most useful comparison to get.

## 3. MJO diagnosis

**Pipeline.**
- Model: AIFS-ENS v2 at O96, fp16, 51 members, 6-hourly to day 33. Stores are icechunk on Colab
  and are **not kept**; only per-member products go to source.coop.
- Index (`vpm_index.py`): a VPM-style index from chi200 (from divergence via a Poisson solve on a
  regular 1.5° grid), u850 and u200. Steps:
  - subtract a calendar-day ERA5 1991–2020 climatology (`vpm_clim_1991_2020.npz`);
  - average over the 15°S–15°N band;
  - normalise;
  - project on `rmm_basis.npz`, which is a **regression onto PSL's published VPM**, not
    WH04 EOFs.
- The truth is AI-WQ's RMM (BoM; OLR + winds). Category = inactive if amplitude < 1, else phase
  1–8. AI-WQ scores the Brier skill score over 9 categories against its 20-year daily
  climatology (`MJO_20yrCLIM_DAILYprobs_<date>.nc`).

**Finding: the preceding 120-day mean is not removed.** The products' attributes say
`lowfreq_removed = none`, so a low-frequency, ENSO-like background stays in the principal
components (PCs). On day 0, the member-mean PCs minus the observed RMM were:

| Init | Offset (PC1, PC2) |
|---|---|
| 12 Nov | (−2.0, +1.7) |
| 19 Nov | (−1.5, +1.5) |
| 26 Nov | (−1.3, +2.6) |
| 17 Dec | (−1.8, +1.5) |

So every member is pushed toward phase 8/1 and P(inactive) ≈ 0. The day-0 *amplitude* matched
the observation (2.26 on 12 Nov), so the first suspicion, an inflated amplitude, was wrong.

The hindcast (ERA5 starts, 2006–2025, inits 1112/1119/1126) shows the same thing year by year:
- per-year offsets have |d| up to 1.97;
- El Niño 2015 is (−1.56, +1.21), the same direction as 2026;
- El Niño 2009 is (−0.24, +1.11); La Niña 2010 is the opposite, (+0.54, −1.37);
- the mean over all years is ≈ 0, which is why the hindcast looked calibrated on average.

**Fix (`bc-fp16FahamuAIFSv2/mjo_anchor.py`).** The projection is linear, so removing the
background is the same as subtracting the day-0 offset (member mean − observed RMM at the init
date) from every member and lead. Then blend: P = 0.7·P_model + 0.3·P_clim, with
P_clim = [0.37, 0.63/8 × 8]. The observed RMM at init comes from BoM
(`https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt`, about 2 days behind), or
`--rmm` by hand. Both entries now use it (`hc_raw_entry.sh`, `hc_cycle_eval.sh`,
`hc_fallback_entry.sh` via `hc_mjo_anchored.sh`). The hindcast-mapped MJO (`hc_bc15`) is kept
only as a file.

**Evidence** (`score_mjo_blend.py`; 240 hindcast cases; BSS against the AI-WQ 20-year reference;
leave-one-year-out):

| Method | Hindcast BSS (cross-validated) |
|---|---|
| raw | +0.08 |
| raw + blend 0.4 | +0.150 |
| anchored + blend 0.25–0.3 | **+0.234 to +0.241** |
| hindcast-mapped (hc_bc15) | −0.14 |

At +7 d, anchoring takes BSS from 0.25 to 0.47.

**2026 check** (`regrade_20261112.py`; official climatology and observations):

| Lead (valid) | Submitted fp16 | Submitted bc | Anchored + blend 0.3 |
|---|---|---|---|
| +7 d (19 Nov) | −0.661 | −0.249 | +0.753 |
| +14 d (26 Nov) | −1.056 | −0.663 | −0.340 |
| **+21 d (3 Dec), window 1** | −0.516 | −0.604 | **+0.469** |
| **+28 d (10 Dec), window 2** | +0.145 | −0.429 | −0.091 |

Over 9 real-time cases from 3 inits, against a fixed climatology: raw −0.50 → anchored +0.30.

**Open MJO questions:**
- Whether a proper 120-day mean removal would be better. It needs 120 days of analysed
  u850/u200/chi200 before each init. The anchor is a stand-in for it, and it also absorbs any
  real difference between the VPM and RMM definitions at day 0.
- **The basis.** A regression onto PSL VPM, scored against RMM. The products carry a stale
  attribute: "phases in VPM convention, ~4 octants from RMM". The hindcast day-0 correlation
  with RMM is r = 0.85/0.81 with no rotation. Would projecting directly on WH04 EOFs, with an
  OLR proxy, be better?
- The anchor uses BoM's real-time RMM, which differs from AI-WQ's obs by 0.2–0.4 per component.
- Lead dependence. The offset is low-frequency, so it is applied constant to day 33, but that is
  not verified per lead. Window 2 (+28 d) got slightly worse on 12 Nov.
- Amplitude. Anchored members still drift to large amplitude by +14 to +21 d; P(inactive) is
  still low at long leads.

## 4. TS diagnosis

**Pipeline** (`ts_days.py`, `ts_tracks.py`). At each 6-hourly step on the O96 fields, a storm
centre needs:
- relative vorticity at 850 hPa ≥ 1e-4 s⁻¹;
- MSL at least 5 hPa below the latitude-band median, and a closed low 5 hPa below its annulus;
- a warm core: the 200–500 hPa temperature within 200 km exceeds the 800 km annulus by 1 K.

Centres are linked into tracks (500 km separation, at most 25 m/s translation, at least 24 h
duration). A (track, day) pair counts if max |V10| within 300 km is ≥ 17 m/s, the IBTrACS
33.0454 kt threshold. Counts are per basin box, as in AI-WQ's `count_nstormdays`. Member counts
are then binned against the official terciles.

**Undercount** (`score_ts_calib.py`; 704 hindcast basin-weeks; IBTrACS from NCEI; our rebuild of
AI-WQ's observations and bounds matches the official 2026 files exactly):

| Basin | Obs storm days (wk 1 / wk 2) | Model storm days | Obs P(0) | Member P(0) |
|---|---|---|---|---|
| SWIO | 1.61 / 1.90 | 1.15 / 1.31 | 0.62 / 0.56 | 0.67 / 0.64 |
| SEIO | 1.39 / 1.70 | 0.79 / 1.25 | 0.61 / 0.52 | 0.68 / 0.58 |
| ATL (out of season) | 0.09 | 0.57 | 0.97 | 0.72 |

- Storm *days* are about 30–45% low in SWIO/SEIO, but the *frequency* of any storm is about
  right.
- ATL has false out-of-season storms.
- 12 Nov 2026 was a whole-ensemble miss: 84–94% of members had 0 storm days in SWIO/SEIO, while
  4 and 1 (week 1) and 7 and 0 (week 2) were observed. That is inside the hindcast's
  year-to-year range, so it is a forecast miss, not a fixed bias.
- One hypothesis to test: 17 m/s on O96 fields at 6-hourly steps is strict for a ~1° model
  whose cyclones are too weak.

## 5. TS scoring changed three times. This mattered more than calibration.

| Package | Rule for the *observation* (lower, upper = official terciles) |
|---|---|
| 3.34 | below x < lower; near lower ≤ x < upper (only if lower ≠ upper); above x ≥ upper; lower = upper masked as unscored |
| 3.35 (published DJF wk-1 board) | as 3.34, but **every zero → below** |
| **3.37 DJF26** (inits 20261112–20270204) | 3.34 base, **lower = upper is scored**: x = lower → near; zero with [0, n] stays **near** |
| **3.37 MAM27** (inits from 20270211) | as DJF26, but zero with lower = 0 → near if upper ≤ 1, **below** if upper > 1 |

Source: the forum post "Update to tropical storm day verification – AI-WQ package v3.37",
https://forum.ecmwf.int/t/update-to-tropical-storm-day-verification-ai-wq-package-v3-37/15795,
and `AI_WQ_package.forecast_evaluation.conditional_obs_probs(obs, bounds, TS_DJF26=...)` in 3.37.

Consequences for 12 Nov:
- **Week 1:** SWIO/SEIO bounds were [0, 0] and we sent a flat ⅓. Under every rule that scores
  0.000.
- **Week 2:** bounds [0, 1], observed SWIO 7 (above) and SEIO 0. Under 3.35, SEIO 0 is "below",
  which gave the published −0.457. **Under 3.37 DJF26, SEIO 0 is "near". Our submitted file then
  scores +0.439** (fp16; bc +0.189), above the published best of 0.407. If AI-WQ re-scores
  DJF26 with 3.37, as the post implies, the week-2 TS picture changes completely.

**Our binning history:**
- `e658754` (22 Dec) implemented the 3.35 rule (zero → below). That is **wrong for DJF26** and
  was replaced on 23 Dec.
- `ts_days.tercile_category` / `tercile_probs(..., scheme)` and the copy in
  `submit_ts_mjo_cli.py` now follow 3.37. `ts_scheme(init)` picks DJF26 or MAM27 by init date.
- `test_tercile_binning.py` checks both schemes against the installed 3.37 package: 22 of 22
  cases pass, including [0, 0], [0, 1], [0, 2] and [2, 2].
- The submit script's `--fill-rule` now defaults to `all`: every basin is forecast and none is
  filled with ⅓, because 3.37 scores equal bounds.

**Calibration under DJF26 scoring** (`score_ts_calib.py`, SCHEME = DJF26; SWIO+SEIO average,
pooled RPSS, leave-one-year-out weights):

| Method | All inits | DJF-like inits (1203, 1210) | 12 Nov 2026 wk 1 / wk 2 |
|---|---|---|---|
| raw members | +0.350 | +0.334 | −0.437 / +0.189 |
| climatological frequency (100 IBTrACS samples behind the bounds) | +0.317 | +0.328 | **+0.079 / +0.323** |
| raw + clim, one weight (0.3 raw) | +0.351 | +0.355 | −0.062 / +0.340 |
| raw + clim per basin (raw weight ATL 0, NWP 0.5, SWIO 0.9, SEIO 0.3) | **+0.369** | +0.360 | −0.160 / +0.073 |

- Year-block bootstrap of the per-basin blend against raw: +0.020 [−0.009, +0.044].
- **Nothing beats raw clearly on the hindcast.** In 2026 climatology wins.
- A TS blend is **not yet wired in**. Submissions currently use raw binning.

**Unexplained.** The submitted 12 Nov fp16 TS file (week 2 SWIO P = [0, 0.78, 0.22]) does not
match the 51 member `ts_days.nc` files on source.coop (raw binning [0, 0.94, 0.06]). Which member
set or code produced the 12 Nov submission needs tracing.

## 6. Correctness checklist (please verify)

| # | Item | Evidence | Risk |
|---|---|---|---|
| 1 | Leaderboard replication | exact match for all 36 numbers | low |
| 2 | MJO lag mapping (w1 = +21 d, w2 = +28 d; file valid times +7/14/21/28) | replicated | low |
| 3 | `mjo_anchor.py`: offset sign (subtract model − obs), phase from the shifted PCs, blend sums to 1, day 0 = init check | read the code; 17 Dec dry-run clean | medium: not cross-checked against an independent RMM implementation |
| 4 | Is the PC space comparable to RMM (RMM1, RMM2) without rotation or scaling? | hindcast r = 0.85/0.81, no rotation | **medium-high**: the regression basis targets VPM; offsets also absorb VPM-vs-RMM differences |
| 5 | BoM RMM as an AI-WQ proxy at init | differences of 0.2–0.4 | medium |
| 6 | TS binning = 3.37 DJF26 / MAM27 | conformance test, 22/22 | low |
| 7 | `ts_scheme` dates (DJF26 20261112–20270204) | from the forum post | low; **switches automatically 20270211** |
| 8 | `hc_bc15.py` calls `tercile_probs(...)` with the default scheme (DJF26) | — | must pass the scheme from Feb 2027 |
| 9 | Our IBTrACS rebuild of observations and bounds | matches official 20261130/20261207 | low (2 dates only) |
| 10 | TS blend weights | 20 independent years; weights flat | high variance |
| 11 | Submitted 12 Nov TS vs the source.coop members | do not match | **open** |
| 12 | `replicate_leaderboard.py` uses package-default TS binning | 3.37 default = MAM27 | pass `TS_DJF26=True` for DJF26 |

## 7. Should we explore NeuralGCM?

**Why.** NeuralGCM2 entries are top-3 in MJO week 1 (+0.81) and scored 1.0 on TS week 1. They are
hybrid models: a dynamical core plus learned physics. They may hold the MJO and tropical
cyclones better than a pure ML emulator at ~1°.

**Caution.** The AIFS-team entries reached a similar MJO skill (+0.66 to +0.78) with AIFS. So the
MJO gap is mostly our index processing, which section 3 fixes, not the model. On TS, NeuralGCM's
1.0 in week 1 may be "always forecast above in an active basin". Its week 2 was −0.32 to −0.40,
worse than the AIFS-team entries' +0.35. One week is not evidence of a better storm model.

**What we know (public NeuralGCM; verify before planning):**
- Open source: `google-research/neuralgcm`, JAX.
- Checkpoints: deterministic 0.7°, 1.4° and 2.8°, and stochastic 1.4° (the one suited to
  ensembles).
- It needs ERA5-like initial states on its pressure levels and **prescribed SST/sea ice** as
  forcing. Demos read ERA5 from WeatherBench2 ARCO zarr.
- Runs are on TPU/GPU.
- "NeuralGCM2" on the board may be a newer or non-public version.

**Open questions for a plan:**
1. Can stochastic 1.4° NeuralGCM run 46 days × ≥ 11–51 members on a Colab L4 (24 GB) or A100
   within ~50–100 CU per week? What is the per-member time?
2. Real-time initial states: ERA5 lags ~5 days. Would IFS open-data analyses or ERA5T work, and
   with what bias? What SST forcing over 46 days (persisted anomaly or climatology)?
3. Does a NeuralGCM run reproduce the published NeuralGCM2 MJO/TS skill for 12 Nov? This is a
   test that needs no hindcast, and observations for 12 Nov – 10 Dec are already in hand.
4. Our MJO (VPM) and TS (`ts_tracks`) code expects AIFS O96 icechunk fields. A NeuralGCM output
   adapter is needed: u/v at 850/200, MSL, ζ850, T 200–500, 10 m wind.
5. A cheaper first test: rerun only the 12 Nov init with 11 members and score it with
   `regrade_20261112.py`-style code.

## 8. Questions for the reviewer

1. Is the day-0 anchor a sound stand-in for the 120-day removal, or should we implement the
   removal (data: ERA5T/IFS analyses for 120 days before each init)?
2. Should MJO use WH04 RMM EOFs (with OLR from AIFS's `ttr` if available, or a wind-only
   projection) instead of the VPM-regression basis, given that the target is RMM?
3. Which TS strategy should we use: raw, climatological frequency, or a blend? Or should storm
   detection be retuned (threshold, step, resolution)? What is the best use of 20 years × 11
   members?
4. Is NeuralGCM worth a test cycle, given section 7? Or should we first understand the
   AIFS-team pipeline that scores +0.7 on MJO with the same model?
5. Is anything in section 6 wrong?

## 9. Constraints

- Compute: Google Colab only. L4 ~2.7 CU/h; ~110–135 CU per week for 271 members. The balance
  was ~364 CU on 20 Dec. `colab ssh` is broken (403), so exec transport only.
- Data: one MARS/CDS request at a time. MARS stalled for days on 17 Dec, so the hindcast pkls are
  not guaranteed weekly.
- Schedule: inits on Thursdays; upload deadline Sunday 23:59 UTC. GPUs only after all pkls are
  on source.coop.
- Storage: per-member products on source.coop
  (`s3://us-west-2.opendata.source.coop/e4drr-project/forecasts/fp16FahamuAIFSv2/hc-products/<MMDD>/<YYYY>/mNNN/`).
  Raw O96 icechunk stores are **not** kept.

## 10. Files and commits (branch `bc-fp16fav2`)

| What | Path |
|---|---|
| This brief | `fp16FahamuAIFSv2/ts-mjo/MJO_TS_REVIEW_20261223.md` |
| Leaderboard replication | `fp16FahamuAIFSv2/ts-mjo/replicate_leaderboard.py` |
| 12 Nov regrade (new MJO + TS, 3.37) | `fp16FahamuAIFSv2/ts-mjo/regrade_20261112.py` |
| MJO blend-weight study | `fp16FahamuAIFSv2/ts-mjo/score_mjo_blend.py` |
| TS calibration study (DJF26) | `fp16FahamuAIFSv2/ts-mjo/score_ts_calib.py` |
| TS binning (3.37) + test | `fp16FahamuAIFSv2/ts-mjo/ts_days.py`, `test_tercile_binning.py` |
| Submission CLI (TS fill/scheme, MJO blend option) | `fp16FahamuAIFSv2/submit_ts_mjo_cli.py` |
| MJO anchor | `bc-fp16FahamuAIFSv2/mjo_anchor.py`, `colab/hc_mjo_anchored.sh` |

Commits: `d3c28a9` (TS fill rule, MJO blend option), `e26b181` (MJO anchor), `ca01d08` (bc uses
the anchored MJO), `e658754` (3.35 binning, superseded), and this commit (3.37 binning, regrade,
brief).

The working data used by the scripts was ECBox submissions/observations/climatologies, member
products, IBTrACS and BoM RMM. It is in the session scratchpad and can be re-fetched; the
scripts' docstrings say how.

---

## 11. Evaluation (2026-12-25)

This section answers sections 6 and 8. Every number here comes from the scripts in
`review_checks/`, run on the stored member products, AI-WQ observations and IBTrACS. No model
was rerun.

### 11.1 MJO: one methodological error, now identified exactly

**The error.** The deployed basis `rmm_basis.npz` was fitted to the **official RMM** on ERA5
band anomalies **with the 120-day trailing mean removed** (file attributes: `target =
official_RMM`, `lowfreq_removed = True`). The forecast is projected **without** that removal;
`vpm_index.py --lowfreq` is never passed. So the regression weights are applied to input they
were never trained on: the slow background projects straight into the PCs. This is a train/apply
mismatch, not a model problem. `MJO_METHOD.md` §6 listed it as a "secondary gap"; it is the
primary one.

**Evidence** (`mjo_method_check.py`; 60 hindcast cases, ERA5 starts):

| Check | Result | Meaning |
|---|---|---|
| Day-0 offset, between-year sd | 0.47 / 0.63 (PC1 / PC2) | the offset is a property of the year |
| Day-0 offset, within-year sd (inits 2 weeks apart) | 0.23 / 0.27 | small transient part |
| Correlation of yearly offset with OND ONI | −0.83 / +0.86 | the background is ENSO |
| ONI in SON 2026 | **+2.73** (2015: about +2.5) | 2026 is a very strong El Niño, so the largest offset on record is expected |
| 2026 day-0 offsets, six cycles (12 Nov – 17 Dec) | PC1 −1.6 to −2.4, PC2 +1.2 to +2.6 | stable from week to week |
| Increments PC(L) − PC(0) against RMM(L) − RMM(0), L = 5–10 d | matrix ≈ identity (diagonal 0.86–0.99, off-diagonal ≤ 0.19), r = 0.92–0.95 | **the basis is oriented and scaled like RMM; no rotation is needed** |

So checklist item 4 (basis comparable to RMM) is cleared. The "VPM convention, ~4 octants from
RMM" attribute and `kind = regression_onto_published_VPM` are stale labels.

**Is the day-0 anchor sound?** Yes as an interim fix, with two measured weaknesses:
- The day-0 offset is background plus a transient index error. Only 0.6–0.8 of it persists
  beyond day 3 (regression slope by lead).
- A smoother background estimate is better. Hindcast BSS, 240 cases, blend weight 0.25–0.30:

| Background estimate | BSS all | +7 d | +14 d | +21 d | +28 d |
|---|---|---|---|---|---|
| none (raw) | +0.157 | 0.250 | 0.130 | 0.129 | 0.118 |
| single day-0 anchor (deployed) | +0.235 | 0.470 | 0.188 | 0.141 | 0.138 |
| year-mean offset (stand-in for the 120-day removal) | +0.262 | 0.448 | 0.277 | 0.154 | 0.164 |
| year-mean + own-day transient decaying exp(−L/7 d) | +0.266 | 0.472 | 0.268 | 0.156 | 0.165 |
| same + hindcast lead drift removed | +0.281 | 0.556 | 0.282 | 0.164 | 0.118 |

On the 1126 inits only (80 cases), a causal version, the mean of the last three weekly cycles'
day-0 offsets, gives +0.276 against +0.257 for the single anchor.

**Other checks:**
- Blending toward AI-WQ's official daily climatology instead of the fixed vector: no gain
  (−0.004). Keep the fixed vector.
- Inflating the ensemble spread: worse. Scaling the PCs by 0.9: no gain.
- BoM real-time RMM against AI-WQ's observation at init: RMM1 is +0.09 to +0.36 higher in BoM
  (six dates), RMM2 within ±0.2. This is small against offsets of about 2.
- AI-WQ's own MJO observations appear more than a week late, so they cannot be the anchor.

**2026 real-time verification** (`mjo_rt2026.py`; 14 scoreable cases from inits 12 Nov – 10 Dec;
BSS against the official climatology):

| Method | BSS |
|---|---|
| raw (what `fp16` submitted through 17 Dec) | **−0.596** |
| single anchor, blend 0.30 (deployed 22 Dec) | **+0.272** |
| three-cycle mean + decaying transient, blend 0.25 | **+0.307** |

**Limit to expect.** The leaderboard scores only the +21 d and +28 d valid dates. Hindcast skill
there is about +0.15 after the fix. That is a move from the bottom of the table to around or
above the median, not to the +0.8 that single-week leaders show.

### 11.2 TS: no remaining method error; skill is limited by the forecast

- **Binning:** matches AI-WQ 3.37 for both schemes (22/22 conformance cases).
- **The submitted 12 Nov `fp16` TS file is explained.** `bcfp16`'s file equals the Colab
  members' binning exactly ([0, 0.94, 0.06] for SWIO week 2). `fp16`'s does not, because that
  entry came from the separate operational 51-member run, not from the Colab members.
- **What the score measures in DJF.** Bounds are [0, 0] to [0, 4], so the forecast is mostly
  "any storm day or none", and from late December "at least 2–4 storm days or fewer".
- **Reliability of the member fraction with ≥ 1 storm day** (hindcast, SWIO+SEIO, 352 cases):

| Forecast fraction | n | Mean forecast | Observed frequency |
|---|---|---|---|
| 0.00–0.05 | 19 | 0.00 | 0.11 |
| 0.05–0.25 | 82 | 0.14 | 0.28 |
| 0.25–0.50 | 160 | 0.35 | 0.43 |
| 0.50–0.75 | 84 | 0.61 | 0.57 |
| 0.75–1.00 | 7 | 0.92 | 0.86 |

  The ensemble under-forecasts storms when it shows few. Mixing with the climatological
  frequency corrects exactly that.
- **Where the model has skill.** Yearly storm frequency, model against observed: SWIO r = +0.72,
  SEIO r = +0.11. Hindcast RPSS: SWIO raw 0.42 against climatology 0.31; SEIO raw 0.28 against
  climatology 0.33.
- **2026.** The real-time members show storms about 40% less often than the hindcast average
  (SWIO 0.21 against 0.35; SEIO 0.24 against 0.39). The hindcast does the same in strong El Niño
  years (2015: 0.28, 2023: 0.19 in SWIO), and those years really were quiet. In 2026 the SWIO was
  active instead (4, 7 and 3 storm days in three weeks). This is a forecast bust on a plausible
  signal, not a processing error. There is no sign that IFS-based initial states behave
  differently from ERA5 ones, though that cannot be excluded.
- **Scores on the 10 basin-weeks observed so far** (inits 12–26 Nov, DJF26 rule):

| Method | Mean RPSS |
|---|---|
| raw | +0.180 |
| climatological frequency | +0.274 |
| 0.5 raw + 0.5 climatology | +0.271 |

- **MJO-conditioned climatology, no model** (832 cases per basin, 2001–2025): SWIO 0.200 →
  0.214, SEIO 0.256 → 0.285. A small gain.

### 11.3 Way forward with AIFS-ENS v2

**MJO.** No model change and no GPU are needed.
1. *This week.* Replace the single-day anchor by the mean of the last three weekly cycles'
   day-0 offsets, plus the own-day transient decaying with exp(−L/7 d), and blend 0.25. The
   offsets for 3, 10 and 17 Dec are already known.
2. *Proper fix.* Apply the 120-day trailing mean the basis was trained with
   (`vpm_index.py --lowfreq`). It needs 120 days of analysed u850, u200 and chi200 before each
   init. ECMWF open data on AWS has these without MARS. The trailing window then slides into the
   forecast, using each member's own bands. Because `mjo_bands.npz` is stored for every member,
   this can be applied offline to all past cycles and checked before use.
3. *Optional.* Remove the lead-dependent drift measured on the hindcast (about +0.02).
4. Fix the stale attributes (`basis_kind`, `rmm_rotation`).

**TS.**
1. *This week.* Submit 0.5 × member binning + 0.5 × climatological frequency for SWIO and SEIO.
   The climatological frequency is the 100 IBTrACS samples behind the official bounds, binned
   the same way. It needs the current IBTrACS file (23 MB) at run time.
2. From 11 Feb 2027 the MAM27 rule applies; `hc_bc15.py` must pass the scheme.
3. *To improve the model part.* Save a small per-member track table (position, maximum wind,
   minimum pressure, warm-core value per step). The detection thresholds can then be retuned
   offline against IBTrACS on the weekly hindcast, which is not possible today because the
   stores are not kept.
4. Optionally add the MJO-conditioned climatology to the climatological half.

**NeuralGCM.** Not justified for MJO: the cause is in our index, and AIFS entries reach +0.7.
For TS the evidence is one week. A 12 Nov rerun with 11 members remains the cheapest test if
wanted later.
