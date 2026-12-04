# East Africa 3-year 6 km WRF (ArWen) training set driven by ERA5: plan

Written 2026-11-24. This replaces the "156 weekly 10-day IFS forecasts" design in `../PLAN.md`
sections 8-10 for the purpose of training a downscaler, for example one applied to AIFS-ENS v2.
Memory and disk figures come from `gpuwm check` and gpuwm's disk estimator
(gpuwm 3.0.5, CPU-only install). Run times are scaled from timings on other cards: about
3.8 GPU-hours per simulated day at 6 km on the RTX 5000 Ada (range 3.1-4.6). Nothing here has been run on the GPU yet.

## 1. Why this design

A downscaler learns from pairs: (coarse field at time t, fine field at time t). The two must
show the same weather. A free-running 10-day forecast drifts away from its driver over a domain
4,000 km wide, so day 5-10 pairs teach the network blur. Two ways keep WRF matched to ERA5:

* **Re-initialise often.** Start a new run from ERA5 every 2 days, throw away the first 12 h
  (spin-up), keep the next 48 h. At most 60 h from a start, WRF's large scales still follow ERA5,
  and the lateral boundaries hold the edges.
* **Spectral nudging.** Pull wavelengths longer than about 1,200 km toward ERA5 above the
  boundary layer, leaving the smaller scales free. Runs can then be long (weekly segments).

Both use ERA5, which gpuwm downloads without an account from the public ARCO store
(`--era5-provider arco`, 6-hourly, cropped to the domain). ERA5 covers every year, unlike
IFS open data (0.25 deg from 2024, 0.1 deg from 2026-10-20).

The kept windows tile **2023-01-01 00Z to 2026-01-01 00Z (1,096 days)** with no gaps and no overlaps.

## 2. What fits this machine (RTX 5000 Ada, 30 GiB): measured by `gpuwm check`

| Design | Grid | Memory peak (budget 29.0 GiB) | Fits? |
|---|---|---|---|
| **A. 6 km, re-initialised every 2 days, 60 h runs** (`reinit`), updated: 56 levels, top 10 hPa | 612x772x56, dt 15 s | **25.86 GiB** (22.98 with 49 levels and a 50 hPa top) | **yes, 3.1 GiB spare** |
| B. 6 km, weekly 8-day runs, spectral nudging (`nudged6`) | 612x772x49 | **36.32 GiB** (nudging alone: 9.38 GiB) | **no**; fits a 48 GB card (10.7 GiB spare) |
| C. 7 km, weekly 8-day runs, spectral nudging (`nudged7`) | 526x662x49, dt 15 s | 27.69 GiB | yes, but only 1.3 GiB spare |
| (6.5 km nudged) | 566x712x49 | 31.50 GiB | no |
| (6 km, grid nudging instead of spectral) | 612x772x49 | 28.37 GiB | only just (0.6 GiB); nudges small scales too, so not suited to downscaling |

Spectral nudging cannot use tile streaming or a multi-GPU split: gpuwm refuses both, because they would change the
wavelengths kept. So a nudged 6 km run needs a single card with 48 GB or more.

**Recommendation:**
* On this machine, use **design A** (6 km, re-initialised): it keeps your 6 km and comfortable memory headroom, and needs no nudging.
* If you rent GPUs, use **design B** on 48 GB cards (RTX 6000 Ada, L40S, A6000, RTX PRO 6000).
* Run the two-week pilot in section 6 first. It decides between A and C on real numbers.

## 3. GPU time and cost

| Design | Segments | Simulated days (incl. spin-up) | GPU-h on RTX 5000 Ada | Wall time on this card |
|---|---|---|---|---|
| A. `reinit` 6 km, 56 levels | 548 x 60 h | 1,370 (25 % spin-up overhead) | about 5,900 (4,850-7,200; 49 levels: 5,200) | about 8 months (7-10) |
| C. `nudged7` 7 km | 157 x 192 h | 1,256 (15 % overhead) | about 3,750 (cells x 0.74, nudging about +7 %) | about 5 months |
| B. `nudged6` 6 km | 157 x 192 h | 1,256 | does not fit | |

Rented, all segments in parallel (the segments are independent):

| Design and card | GPU-h | Cost at list prices | 10 cards in parallel |
|---|---|---|---|
| B on RTX 6000 Ada / L40S 48 GB (about 1.5x the RTX 5000 Ada; $0.8-1.5/h) | about 3,400 | about $2,700-5,100 | about 2 weeks |
| B on RTX PRO 6000 96 GB (about 2.5x; $0.6-2.1/h) | about 2,000 | about $1,200-4,300 | about 9 days |
| A on RTX PRO 6000 | about 2,100 | about $1,300-4,400 | about 9 days |

Preparation (ERA5 decode, geography interpolation) runs on the CPU for about 10-20 min per segment.
For design A that is about 548 x 15 min, roughly 140 h. Overlap it with the previous segment's
forecast using `gpuwm go --prepare-only`, so it does not add to the GPU wall time.

## 4. Storage

Working space per segment, processed one at a time and deleted after export (the native
Icechunk copy is switched off in these templates, because the training store is built from the export, section 5):

| | A. `reinit` (60 h) | C. `nudged7` (192 h) | B. `nudged6` (192 h) |
|---|---|---|---|
| ERA5 download (gpuwm figure) | 0.7 GiB | 2.1 GiB | 2.1 GiB |
| Preparation (estimate) | about 9 GiB | about 17 GiB | about 22 GiB |
| Nudging analyses (`<prepared>-nudging/`, not priced) | none | about 7 GiB? | about 10 GiB? |
| netCDF history, every 3 h (gpuwm figure; A uses the AIFS-matched selection, B and C the lean one) | 14.7 GiB | 24.4 GiB | 33.1 GiB |
| **Total** | **about 25 GiB, so it fits `/tank`** | about 50 GiB, use `/var/tmp` | about 70 GiB |

**Training archive** (kept windows only, on the native 6 km Mercator grid, matched to AIFS):
92 fields (78 on pressure levels + 14 surface) x 612 x 772 x 4 bytes = 174 MB raw per time.

| Interval | Raw | Lossless zstd (about 0.7) | With mantissa bit-rounding, common for ML (about 0.35) |
|---|---|---|---|
| 3-hourly (8,768 times) | 1.5 TB | about 1.1 TB | about 0.55 TB |
| 6-hourly (4,384 times, the AIFS step) | 0.76 TB | about 0.53 TB | about 0.27 TB |

Add about 0.1-0.3 TB for the matching ERA5 coarse inputs (0.25 deg crop).
None of these fit `/tank` (58 GiB free). A 6-hourly bit-rounded archive fits in `/var/tmp` (407 GiB);
anything larger needs a 1-2 TB disk or a bucket. The native WRF history is not archived. Keep a few
segments in full for checks if wanted (about 11 GiB each).

## 5. From WRF output to AIFS-matched training targets

This is now covered in **`AIFS-WRF-VARIABLES.md`**: spectral nudging, why WRF has no pressure levels until post-processing,
the 10 hPa model top that makes 50 hPa usable, and a field-by-field mapping of the 119 AIFS-ENS v2 outputs.
In short:
* `gpuwm ml-export` makes 87 of them directly (z, t, u, v, q, w at 1000-50 hPa with ERA5 names and ERA5-style
  below-ground fill; sp, msl, 2t, 2d, 10u, 10v, skt, 100u, 100v), appended into one Zarr dataset by `run_segments.sh`;
* 17 more need a small extraction script from the native history (not written yet);
* 15 (waves, and the 10 hPa level) are not available from WRF and are passed through from AIFS.

## 6. Pilot before committing months of GPU time

Two weeks in the long rains, **2023-04-01 to 2023-04-15**:

| Pilot | GPU time | Purpose |
|---|---|---|
| A: 7 `reinit` segments | about 2.2 days | the recommended local design |
| C: 2 `nudged7` segments | about 1.8 days | the nudged alternative at 7 km |
| optional A with Grell-Freitas cumulus (`cu_physics = 3`) instead of KF | about 2.2 days | 6 km is in the convective grey zone; GF is scale-aware |

Score each against CHIRPS or IMERG (daily rain), station 2 m temperature and wind (GSOD, TAHMO),
and ERA5 itself (does the large scale stay matched at 36-60 h?). Look at precipitation over the
Ethiopian Highlands and night-time storms over Lake Victoria in particular. Then
fix the design and physics, and run the 3 years.

## 7. Files

| File | What it is |
|---|---|
| `ea6_era5_reinit_template.toml` + `.namelist.wps` | Design A template (6 km, 56 levels, top 10 hPa, 60 h, no nudging, AIFS-matched history fields) |
| `AIFS-WRF-VARIABLES.md` | Spectral nudging explained; WRF levels vs pressure levels; AIFS-ENS v2 variable mapping |
| `ea6_era5_nudged_weekly_template.toml` + `.namelist.wps` | Design B template (6 km, 192 h, spectral nudging, needs 48 GB) |
| `ea7_era5_nudged_weekly_template.toml` + `.namelist.wps` | Design C template (7 km, 192 h, spectral nudging) |
| `make_segments.py` | Writes `segments/<design>/<id>/{config.toml,namelist.wps}` and `index.csv` (already run: 548 / 157 / 157 segments) |
| `run_segments.sh` | Sequential runner: run, `ml-export` into one Zarr, clean up (not yet run; keeps native runs until the extraction script exists) |

Nudging settings (B and C): spectral, cutoff 3 waves in x and 4 in y (about 1,200 km), relaxation 1/3600 s^-1
(0.004 per 15 s step, under gpuwm's step-strength limit), above 1.5 km with a 1.5 km ramp,
no nudging inside the boundary layer, moisture not nudged.

## 8. Open points

* The run times are estimates. The pilot measures them.
* The preparation and nudging-analysis sizes are estimates, because gpuwm does not price them for this route.
* WRF is not observations. Its biases become the downscaler's truth, which is why the pilot's scoring step matters.
* Design A re-reads ERA5 soil moisture and SST at every start, so the land state never drifts
  from ERA5. That suits a downscaler applied to AIFS-ENS, which also starts from analysed land states.
* At inference, AIFS-ENS fields get smoother with lead time, while training sees ERA5. Evaluate the downscaler by lead time.
