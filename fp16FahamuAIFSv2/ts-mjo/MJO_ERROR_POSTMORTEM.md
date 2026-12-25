# MJO and TS errors in the Fahamu AI-WQ entries: why they persisted, how they were found, how they were fixed

Written 2026-12-25. Covers the entries `fp16FahamuAIFSv2` and `bcfp16FahamuAIFSv2` (AIFS-ENS v2,
O96, fp16, 51 members) from the first MJO/TS submission in September 2026 to the 24 Dec 2026
cycle. The companion file `MJO_TS_REVIEW_20261223.md` holds the full evidence tables; this file
is the account of the error itself.

**In one paragraph.** The MJO index was computed with projection weights that had been fitted on
data with the 120-day trailing mean removed, while the forecasts were projected without that
removal. The slow (ENSO) background therefore entered the index as a near-constant offset. In
the 2026 El Niño (ONI +2.7) the offset was about 2.5 index units, every ensemble member sat in
phase 8/1, and the first scored week ranked 47th of 51 (skill −0.52). The model was not at
fault: with the background removed, the same members score +0.27 to +0.31 on the 2026 cases.
Three smaller errors affected TS; they are listed in section 5.

---

## 1. What the error was

The MJO pipeline (`vpm_index.py`) has ten steps. Step 6 is "remove the mean of the preceding
120 days", which takes out interannual variability such as ENSO. Step 8 projects the result on
a basis.

| Part | How it was built | Step 6 applied? |
|---|---|---|
| Basis `rmm_basis.npz` | regression of the **official RMM** on ERA5 band anomalies (`vpm_basis_fit.py --target-rmm --lowfreq`) | **yes** (`lowfreq_removed = True` in the file) |
| Forecast index (every cycle) | `vpm_index.py --clim ... --eofs rmm_basis.npz`, no `--lowfreq` | **no** (`lowfreq_removed = none` in every product) |

A regression only learns to ignore what it sees. These weights never saw a slow background, so
they pass it through. The result is an offset in the two index components that:

- is nearly the same for every member and every lead day of one forecast;
- is nearly the same for cycles a week or two apart (within-year sd 0.23 / 0.27);
- differs from year to year (between-year sd 0.47 / 0.63);
- follows ENSO: the correlation of the yearly offset with the OND ONI is −0.83 (component 1)
  and +0.86 (component 2).

| Year | OND ONI | Day-0 offset (component 1, component 2) |
|---|---|---|
| 2015 | +2.5 | (−1.56, +1.21) |
| 2010 | −1.6 | (+0.54, −1.37) |
| 20-year mean | ≈ 0 | (−0.07, +0.02) |
| **2026**, six cycles | **+2.7** (SON) | (−1.6 to −2.4, +1.2 to +2.6) |

An offset of this size moves the whole ensemble about 2.5 units toward phases 8 and 1. The
"inactive" category (amplitude below 1) then gets a probability near zero, and the observed
phase gets none either.

## 2. Why it persisted for three months

Seven things kept it in place. None is exotic; together they made a wrong product look like a
known limitation.

1. **It was documented as a minor gap.** `MJO_METHOD.md` §6 lists the missing 120-day step as a
   "secondary gap" worth "7–11% of variance", "deferred". That figure was measured on ERA5 over
   all years, where the background averages out. It says nothing about a single strong ENSO
   year.
2. **The main blame went elsewhere.** `MJO_METHOD.md` §5 attributed the miscalibration to the
   model's mean-state bias (an observed climatology removed from a model field) and prescribed
   a model-climate hindcast as the fix. That was a reasonable hypothesis and it was never
   tested against the simpler one.
3. **The validation that was run could not see it.** The basis was checked on ERA5 with the
   120-day mean removed: 98.4% correct octants. That is the condition the forecast path does
   not meet. The forecast itself was never verified against observations
   (`MJO_METHOD.md` §7b: "not yet possible").
4. **The metadata was wrong.** The basis was refitted to the official RMM on 22 Sep
   (commit `8686828`), but the file kept `kind = regression_onto_published_VPM`, and every
   product kept the attribute "phases are in VPM convention, ~4 octants from RMM". Anyone
   reading the products was pointed at a phase-convention problem that no longer existed. The
   one attribute that named the fault, `lowfreq_removed = none`, was correct and was not read
   against the basis's `lowfreq_removed = True`.
5. **Averaging over years hid it.** The bias-correction hindcast (20 years) has a mean offset
   near zero, so its raw skill was small but positive (+0.08). The offset is a property of the
   year, and an average over years removes exactly that.
6. **The correction that was tried made it worse and looked like a fix.** `hc_bc15.py` mapped
   model PCs to observed RMM by linear regression per lead bin. With a year-dependent offset as
   noise, the regression shrinks everything toward zero, so "inactive" went to 0.7–1.0. That
   scored −0.14 on the hindcast and −0.60 / −0.43 in week 1.
7. **A warning became routine.** The submission script printed "!! miscalibrated — see
   MJO_METHOD.md section 5" on every run. It was true, it was read every week, and the files
   were submitted anyway: on 20 Dec the same raw MJO was even copied to a third entry
   (`fiambFp16`). A standing warning with no threshold stops nothing.

And one piece of bad luck: 2026 is the strongest El Niño in the record used here, so the first
scored season was the worst possible case.

## 3. How it was found

| Date | Step | Outcome |
|---|---|---|
| 22 Dec | DJF week 1 published. Leaderboard JSON read directly. | MJO −0.52 (#47/51) and −0.60 (#48/51) |
| 22 Dec | First reading: over-confident probabilities. Blend weight scored on the hindcast. | Best weight 0.4, skill +0.08 → +0.15. **Not the cause**: the hindcast was only mildly over-confident. |
| 22 Dec | Second reading: "day-0 amplitude is inflated in real time". | **Wrong.** The observed amplitude on 12 Nov was 2.26, the same as the model's. |
| 22 Dec | Model day-0 index compared with the observed RMM, component by component. | A constant offset in **position**, the same direction on three cycles. Hindcast shows per-year offsets, largest in 2015. Day-0 anchor written. |
| 23 Dec | Our 18 submitted files re-scored with AI-WQ's own code. | Every leaderboard number reproduced exactly, so the scoring chain is understood. |
| 23 Dec | Other teams compared. | AIFS-team entries score +0.66 to +0.78 on MJO with the same model: the fault is in our processing. |
| 25 Dec | `rmm_basis.npz` attributes read. | `target = official_RMM`, `lowfreq_removed = True`: the train/apply mismatch of section 1. |
| 25 Dec | ONI fetched; offsets regressed on it. | r = −0.83 / +0.86; SON 2026 = +2.73. |
| 25 Dec | Increment test: PC(L) − PC(0) against RMM(L) − RMM(0). | Matrix ≈ identity, r = 0.92–0.95. The basis needs no rotation or rescaling. |
| 25 Dec | 2026 verification on five cycles, 14 cases. | raw −0.596, single anchor +0.272, three-cycle background +0.307. |

What made the difference was comparing the index with the observation **at day 0, in the plane
of the two components**, instead of looking at probabilities or amplitudes. Two wrong readings
came before it because they were inferred from summary statistics.

## 4. How it was fixed

The projection is linear, so a background in the input is an offset in the index. It can be
removed after the fact, on the stored member values, with no model rerun.

**Deployed 22 Dec (`e26b181`, `ca01d08`): single-day anchor.** Subtract (member mean − observed
RMM at the start date) from every member and day; blend 0.30 toward climatology. Both entries
use it; the regression mapping of `hc_bc15.py` is no longer submitted.

**Deployed 25 Dec, used from the 24 Dec cycle: smoother background** (`mjo_anchor.py`).

```
own    = member-mean PC(day 0) − observed RMM(init)            this cycle
bg     = mean of own and the day-0 offsets of the previous ≤ 2 weekly cycles
PC'(L) = PC(L) − bg − exp(−L / 7 d) · (own − bg)
P      = 0.75 · member fractions + 0.25 · climatology
```

The single-day offset contains a transient index error as well as the background; only 0.6–0.8
of it persists past day 3. Averaging three cycles estimates the background better, and the
decaying term keeps the exact match at day 0.

| Method | Hindcast, 240 cases | 2026, 14 cases |
|---|---|---|
| raw | +0.157 (with blend) | −0.596 |
| single-day anchor | +0.235 | +0.272 |
| smooth background + decaying transient | +0.266 | +0.307 |

The observed RMM comes from the Bureau of Meteorology daily feed, about two days behind.
AI-WQ's own observations arrive more than a week late.

**Still to do: the real step 6.** Compute the 120-day trailing mean from analysed fields and pass
it to `vpm_index.py --lowfreq`, as the basis expects. ECMWF open data supplies the fields
without MARS, and the stored `mjo_bands.npz` of every member allows an offline test on all past
cycles first. The anchor is a stand-in until then.

**What to expect.** Only the +21 and +28 day dates are scored. Hindcast skill there is about
+0.15 after the fix: around or above the median, not the top.

## 5. The TS errors

| # | Error | Effect | Fix |
|---|---|---|---|
| 1 | Basins with equal tercile bounds ([0, 0]) were filled with a flat ⅓. Under AI-WQ 3.34 they were unscored; from 3.35 they are scored. | 12 Nov week 1: 0.000 while the median was 0.55 | every basin is forecast (`--fill-rule all`) |
| 2 | AI-WQ changed the rule for zero storm days twice (3.35 without notice, then 3.37 with a DJF26 and a MAM27 scheme). Our binning followed the old rule; my first fix (`e658754`) followed the short-lived 3.35 rule. | forecast binned against a different partition than the observation | `ts_days.tercile_category` follows 3.37, scheme chosen by start date; conformance test against the installed package, 22/22 |
| 3 | The tercile bounds were recomputed from the current IBTrACS instead of taken from AI-WQ. | for week 20270111 SEIO ours were 0/2, official 0/1 | `colab/hc_fetch_inputs.py` downloads the official files |
| 4 | Member fractions were submitted as probabilities, though the ensemble under-forecasts storms when few members have one (0.14 forecast → 0.28 observed). | over-confident "no storm" forecasts; SWIO busts in Nov–Dec 2026 | 0.5 × members + 0.5 × climatological frequency (`submit_ts_mjo_cli.py --ts-clim-weight`) |

Why they persisted: the same reasons as items 3 and 7 of section 2. Nothing compared a
submitted TS file with the observation, and the conformance test for the binning was pinned to
an old package version, so a rule change upstream could not fail it.

TS skill itself is limited by the forecast, not by these errors. In 2026 the members showed
about 40% fewer Indian Ocean storms than the hindcast average, which is what the model does in
strong El Niño years, and the season was active anyway.

## 6. What changes in the routine

1. **Verify every scored week.** `replicate_leaderboard.py` re-scores our files with AI-WQ's code
   when a week is published; `review_checks/mjo_rt2026.py` and `ts_method_check.py` score all
   cycles that have observations.
2. **Check day 0.** `mjo_anchor.py` prints the day-0 offset and the background each cycle. An
   offset that jumps by more than about 0.5 from the previous cycle is a signal to stop.
3. **Keep training and application conditions in one place.** The basis file records
   `lowfreq_removed`; the product now records how the background was handled. They must agree.
4. **No standing warnings.** The submission script now says either which correction was applied
   or that the index is raw, instead of "miscalibrated" every time.
5. **Track the scorer.** The binning test runs against the installed `AI_WQ_package`; update the
   package before each season and rerun it. The MAM27 rule starts with the 11 Feb 2027 cycle.

## 7. Commits

| Commit | What |
|---|---|
| `d3c28a9` | TS fill rule; MJO climatology blend option |
| `e26b181` | MJO single-day anchor |
| `ca01d08` | `bcfp16` uses the anchored MJO |
| `e658754` | TS binning to the 3.35 rule (superseded) |
| `f571aad` | TS binning to 3.37; 12 Nov regrade; review brief |
| `759c8d7` | `ts_clim.py`: IBTrACS climatology samples |
| `fdddf36` | TS forecast = 0.5 members + 0.5 climatological frequency |
| `a67b341` | MJO background from three weekly cycles, decaying transient, blend 0.25 |
| `4bbfbfc` | `hc_fetch_inputs.py`: previous MJO products, official terciles, IBTrACS |
| `b9a8509` | review section 11 and `review_checks/` |
