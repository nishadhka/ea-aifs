# Ensemble forecasting of hourly land surface temperature over East Africa with DeepLST, AIFS-ENS v2 and HourGlass, IFS 9 km open data and WRF 4 km

**Evidence tags:**

| Tag | Meaning |
|---|---|
| **[M]** | measured on our own systems |
| **[V]** | verified from code or data listings |
| **[P]** | published elsewhere |
| **[E]** | estimate |
| **[C]** | to be checked |

---

## Abstract

Land surface temperature (LST) underpins heat-stress, drought and crop-water services. DeepLST is a light pixel-wise autoregressive network that forecasts hourly geostationary (SEVIRI) LST for up to 10 days, driven by hourly atmospheric and land forcing. Its published skill uses reanalysis forcing (ERA5, ERA5-Land).

This plan builds an **ensemble LST forecast system for East Africa** by driving DeepLST with forecast forcing from two ensemble systems:

| Route | Grid and steps | Members | How hourly forcing is made |
|---|---|---|---|
| (a) the **IFS ensemble** from ECMWF open data | 0.1 deg (9 km), 3-hourly | 50 | temporal interpolation |
| (b) **AIFS-ENS v2**, run in-house in the Anemoi framework | N320, 6-hourly | 51 | the **HourGlass** temporal downscaler |

Spatial downscaling to 9 km uses a U-Net trained on ERA5-Land. A WRF 4 km configuration on GPU provides a physics benchmark and training targets for higher-resolution downscaling.

The experiment measures:
* how much skill is lost when forecast forcing replaces reanalysis;
* whether hourly forcing improves the diurnal cycle;
* whether 9 km forcing helps over complex terrain;
* whether a two-model ensemble is more reliable;
* whether the WeatherGenerator foundation model, fine-tuned on SEVIRI LST, can match the pipeline.

The work starts at the WeatherGenerator hackathon (Jena, 26-28 January 2027) and leads to a real-time demonstration in the 2027 March-May long rains.

---

## 1. Components and current state

### 1.1 DeepLST (`EarthyScience/deep_lst`, BSD-3-Clause) [V]

| Item | Value |
|---|---|
| Model | autoregressive MLP (hidden 1024-512-256-256-128, residual, layer norm) or transformer; predicts hourly LST increments |
| Output type | deterministic. An ensemble comes from running each forcing member. |
| Lookback / horizon | 168 h of history; up to 240 h ahead; starts at 00, 06, 12 and 18 UTC |
| Atmospheric forcing (0.25 deg, hourly) | `sp, u10, v10, ssrd, strd, tp, tcwv, tcc`, solar zenith angle |
| Land forcing (0.1 deg, hourly) | `stl1, stl2, swvl1, swvl2, t2m, d2m` |
| Static and state (5 km pixels) | fractional vegetation cover, elevation, land-water mask, land cover; time encodings; **prognostic SEVIRI LST** with a cloud validity mask (cloudy targets excluded) |
| Data format | hourly `.eozarr` stores built with `eodata` (v0.3) |
| Training | one CUDA GPU and about 256 GB RAM for 3,000 sites |
| Releases | tags `DeepLST_v1.0.0` (paper) and `DeepLST_v2.0.0`; MTG configurations present |
| Published skill [P] | skill against climatology 44 % on day 1, 33 % on day 10; Nash-Sutcliffe efficiency 0.76 to 0.63; weaker in the tropics, rainy seasons and under cloud; diurnal amplitude about 1 K too low |
| Evaluation regions | southern, central and West Africa and Madagascar; none in the Greater Horn of Africa |

**What operational use requires:**
* hourly forecast forcing for all 14 variables;
* past forcing and past SEVIRI LST for the 7-day lookback at each start;
* trained weights and data stores, either from the authors or by retraining on an East Africa selection.

### 1.2 AIFS-ENS v2 in Anemoi [M]

* **Operational runs:** our 51-member run (`fp16FahamuAIFSv2`) goes on N320, 6-hourly, to 792 h. A bias-corrected entry (`bc-fp16FahamuAIFSv2`) uses 20-year, 220-member same-date hindcasts started from ERA5 with EDA perturbations.
* **Any start date:** the model can be started from ERA5 on any date, so forecast archives for past seasons can be produced.
* **Cost:** about 470 s per member for 132 steps on a Colab L4. A 51-member 240 h run is about 2 h on one L4 [M/E].

### 1.3 HourGlass temporal downscaler on AIFS-ENS v2 [M]

| Item | Value |
|---|---|
| Model | `met-no/Bris-HourGlass` N320 (Apache-2.0); Anemoi graph transformer; input states at t and t+6 h, output the hours t+1 to t+6 in one pass; noise gives temporally coherent samples |
| Environment | separate pinned environment (anemoi-core `feature/ens_interp`); runs as a second process after the AIFS rollout |
| Test, 10 December 2026, 51 members, 6-72 h | every input present in the AIFS-ENS v2 state; hour 6 equals the AIFS state to rounding in all windows; 16.5 s per window on an L4 (bf16, 32 encoder chunks), 14.6 GB peak |
| Physics (first member) | land 2 m temperature minimum at 03 UTC and maximum at 12 UTC; no jumps at the 6 h joins; 6 h rain sums within about 10 % of AIFS |
| Hourly fields | `2t 2d 10u 10v msl tp ssrd strd tcc skt` (East Africa crop) |
| Not produced | soil temperature and moisture |
| Still to do | verification against stations, IMERG and ERA5 hourly in East Africa |

### 1.4 ECMWF open data on AWS (`s3://ecmwf-forecasts`) [V]

| | IFS ensemble, `ifs/0p1/enfo` | AIFS-ENS, `aifs-ens/0p25/enfo` |
|---|---|---|
| Grid | 0.1 deg (9 km) | 0.25 deg (regridded from N320) |
| Members | 50 perturbed (control not seen at 0.1 deg [C]) | control + 50 perturbed |
| Steps | 3-hourly to 144 h, then 6-hourly to 360 h | 6-hourly to 360 h |
| Archive | from 20 October 2026 12 UTC; 00, 06, 12 and 18 UTC runs | recent cycles |
| DeepLST forcing variables | **all**, including `sot` and `vsw` (soil temperature and water, levels 1-4) and `skt` | all except hourly steps; soil levels 1-2 |
| Volume | about 1.4 GB per step for the 15 DeepLST fields, 50 members, global; **about 90 GB per 10-day cycle** [E] | smaller |

The IFS ensemble's land fields come from the same land model and soil layers as ERA5-Land, on the same 0.1 deg grid. **No spatial downscaling is needed for DeepLST's land group.**

### 1.5 WRF 4 km on GPU (`staggered-grid-wrf-gpu/`) [M]

| Item | Value |
|---|---|
| Domain | 12 km outer grid 402 x 482 over East Africa plus 500 km; 4 km nest 918 x 1,158 (15.7S-25.1N, 19.9-53.1E) |
| Speed | 6 km nest: 1.53 GPU-h per simulated day (RTX 5000 Ada). 4 km nest on a 30 GB card with streaming: about 20 min per simulated hour. 4 km resident on an 80-96 GB card: about 1.8-2 h per simulated day [E]. |
| 10-day run, 8-18 December 2026 | correct seasonal rain pattern; probable cumulus-scheme rain excess over northern Mozambique and Malawi at 6 km, so convection-permitting 4 km is preferred |
| LST-related output | `TSK` (skin temperature), `T2`, `SWDOWN`, `GLW`, Noah soil temperature and moisture, every 3 h |
| Downscaling target | ERA5-driven 4 km runs for MAM 2019-2026, for a residual U-Net trained with fair CRPS (CERRA-style target replaced by WRF): about 1,650-1,850 GPU-h on rented 80-96 GB cards, $1.0-3.9k [E] |

---

## 2. Objectives and hypotheses

**Objective.** An hourly, 10-day, ensemble LST forecast over one East African region, scored against SEVIRI LST. It should establish how much reanalysis-forced skill survives with forecast forcing, and which forcing chain to run operationally.

| No. | Hypothesis | Test |
|---|---|---|
| H1 | With ensemble forecast forcing, DeepLST keeps most of its reanalysis-forced skill on days 1-3, and the ensemble mean beats single-member forcing | arms R vs I9 and A1; skill and NSE by lead day |
| H2 | Hourly forcing from HourGlass reduces the diurnal-amplitude deficit and improves day-time LST CRPS over interpolated 6-hourly forcing | A1 vs A2; diurnal composites; day/night split |
| H3 | 9 km land forcing improves LST over complex terrain (highlands, Rift Valley, lake shores) | I9 and A3 vs A2 |
| H4 | A two-model ensemble (101 members) is more reliable than either system alone | CRPS, spread-error ratio, reliability |
| H5 | The WeatherGenerator, fine-tuned on SEVIRI LST, reaches DeepLST's skill | W vs R and the best forecast-forced arm |
| H6 | WRF 4 km skin temperature has a larger LST bias than DeepLST on days 1-3, but resolves terrain and lake gradients | WRF-T vs SEVIRI LST |

---

## 3. Roles of the forcing systems

| System | Role in LST forecasting | Other roles |
|---|---|---|
| **IFS ensemble 0.1 deg (open data)** | most direct real-time forcing: every DeepLST variable, 50 members, the land-forcing grid, 3-hourly steps | benchmark for AIFS-ENS |
| **AIFS-ENS v2 (in-house, Anemoi)** | forcing for past dates (hindcasts for training, calibration and evaluation in any season); native N320 full state for HourGlass; independent second model | sub-seasonal products to 33 days; bias-corrected hindcast entry |
| **HourGlass** | hourly forcing from 6-hourly AIFS-ENS | hourly operational products: daily Tmax/Tmin, rain intensity, wind peaks |
| **U-Net, ERA5 to ERA5-Land** | 9 km land forcing from AIFS-ENS | – |
| **U-Net, AIFS-ENS to WRF 4 km** | 4-5 km forcing, if DeepLST is retrained at that resolution | rain and temperature products for the long rains |
| **WRF 4 km** | physics benchmark (skin temperature vs SEVIRI); targets for the 4 km U-Net | convection-permitting rain studies |
| **WeatherGenerator** | alternative LST forecaster (arm W) | – |

**Why the in-house AIFS-ENS run remains necessary alongside the open data:**
1. **Hindcasts.** The 9 km archive begins on 20 October 2026, and open AIFS-ENS data covers only recent cycles. Training, calibrating or fine-tuning DeepLST on forecast forcing, and testing it in past seasons (for example MAM 2024 wet, MAM 2022 dry), needs forecasts for past dates. Only an in-house run can produce them, and the existing hindcast routine already does.
2. **HourGlass input.** HourGlass needs about 90 fields on the native N320 grid; the in-house rollout writes them directly.
3. **Independence.** A system independent of IFS is needed for the two-model ensemble (H4) and for continuity if a data feed fails.
4. **Control.** We choose start dates, perturbations, output fields and lead times (to 33 days for sub-seasonal work).
5. **Framework.** Anemoi is the common ground of HourGlass, the WeatherGenerator and current ECMWF-partner downscaling work: shared datasets, CRPS training and inference tooling.

For *real-time* 0-10 day forcing alone, the IFS ensemble at 0.1 deg is the closest match to DeepLST's training inputs. That is why it is a main arm, not only a benchmark.

---

## 4. Experimental design

### 4.1 Arms

| Arm | Forcing | Temporal | Spatial | Members | Dates |
|---|---|---|---|---|---|
| R | ERA5 + ERA5-Land | hourly (reanalysis) | native | 1 | any |
| **I9** | IFS ensemble 0.1 deg | 3-hourly to hourly (radiation scaled by solar zenith, others linear) | native 0.1 deg | 50 | from 20 October 2026 |
| A1 | AIFS-ENS v2 | 6-hourly to hourly (as I9) | N320 regridded | 51 | any |
| **A2** | AIFS-ENS v2 + HourGlass | hourly; soil guided by the skin-temperature cycle | N320 regridded | 51 | any |
| A3 | A2 + ERA5-Land U-Net for `t2m, d2m, stl, swvl` | hourly | 9 km | 51 | any |
| M | I9 + A2 | hourly | – | 101 | from 20 October 2026 |
| WRF-T | WRF 4 km skin temperature (no DeepLST) | 3-hourly | 4 km | 1 | 8-18 December 2026 |
| W | WeatherGenerator fine-tuned on SEVIRI LST | – | – | – | hackathon |
| B | climatology, persistence | – | – | – | any |

### 4.2 Region and periods

**Region:** a box of about 10 x 10 deg with frequent SEVIRI clear sky.
* Candidate: northern Kenya, southern Ethiopia and the Turkana-Rift area (0-10N, 34-44E). It is dry in December-February and has strong terrain and lake contrasts.
* Confirm it with DeepLST's monthly LST-validity climatology.
* This is also a spatial-extrapolation test, since DeepLST was not evaluated there.

**Periods:**
1. **Real-time common set:** weekly cycles since 20 October 2026, where both IFS ensemble 0.1 deg data and our 51-member AIFS-ENS runs exist. About 6 cycles to 10 December, more by January. Arms I9, A1, A2, A3, M, R.
2. **Hindcast set:** MAM 2024 and DJF 2024/25 starts with AIFS-ENS. Arms A1, A2, A3, R.
3. **WRF-T:** 8-18 December 2026.

### 4.3 Verification

| Kind | Measures |
|---|---|
| Deterministic | RMSE, bias, Nash-Sutcliffe efficiency, skill against climatology |
| Ensemble | CRPS, spread-error ratio, rank histograms, reliability and Brier score for local 90th and 95th percentile exceedances |
| Diurnal | LST amplitude and phase error; day and night separately |
| Stratification | lead day, cloud availability, land cover, elevation band |
| Truth | SEVIRI LST, clear sky only |
| Forcing checks | HourGlass `2t` and `ssrd` against stations and ERA5; forecast soil fields against ERA5-Land |

---

## 5. Work plan

### 5.1 December 2026 to 25 January 2027

| Task | Output | Compute |
|---|---|---|
| Agree access to DeepLST weights and data stores with the authors, or prepare an East Africa training selection with `eodata` | weights, or a retraining plan | – |
| Install DeepLST (`uv`, `eodata` v0.3 with GDAL) and pass its tests | environment | CPU |
| Download the IFS ensemble 0.1 deg for the common cycles: byte ranges for the 15 fields, cropped to the box | forcing stores | about 90 GB per cycle in, 1-2 GB kept [E] |
| Run AIFS-ENS v2 + HourGlass, 6-240 h, 51 members, for the common cycles | hourly forcing per member | about 2 h AIFS + 9.5 h HourGlass per cycle on one L4 (about 30 CU) [E]; or wall time on the local RTX 5000 Ada |
| Collect ERA5, ERA5-Land and SEVIRI LST for the box, 7 days before each start through day 10 | arm R and lookbacks | CPU |
| Write the forcing adapter: names, units, accumulations to hourly rates, `msl` to `sp`, `tcw` to `tcwv`, soil levels to `stl`/`swvl` | adapter | – |
| Score WRF skin temperature against SEVIRI LST, 8-18 December | first H6 result | CPU |

### 5.2 Hackathon, 26-28 January 2027

* **Day 1:** present the plan; run arm R.
* **Day 2:** run arms I9 and A2 (forcing prepared beforehand); start fine-tuning the WeatherGenerator (W).
* **Day 3:** score R, I9, A2 and W against SEVIRI with B as reference; present.

**Minimum result:** the R / I9 / A2 / W comparison table.

### 5.3 February to June 2027

1. Verify HourGlass in East Africa (stations, IMERG, ERA5 hourly).
2. Build the ERA5 to ERA5-Land U-Net (A3), for H3.
3. Run the hindcast set (MAM 2024, DJF) with AIFS-ENS.
4. **Real-time demonstration in MAM 2027:** daily I9 + A2 ensemble LST over the box, verified weekly.
5. Run the WRF 4 km MAM pilot (2024) and the WRF-target U-Net. Supply 4 km forcing to DeepLST only if it is retrained at matching resolution.

---

## 6. Compute and data

| Item | Amount | Basis |
|---|---|---|
| IFS ensemble 0.1 deg download (15 fields, 50 members, 0-240 h) | about 90 GB per cycle; 1-2 GB kept | [E]; faster inside AWS eu-central-1 |
| AIFS-ENS v2, 51 members to 240 h | about 2 h on one L4 (about 5.5 CU) | measured per-step time |
| HourGlass, 51 members, 39 windows (6-240 h) | about 9.5 h on one L4 (about 26 CU) | measured 16.5 s per window; fewer encoder chunks on a 30 GB card should be faster [C] |
| DeepLST inference, 51-101 members, about 40,000 pixels, 240 h | minutes on one GPU | small per-pixel MLP |
| DeepLST retraining for East Africa (if needed) | one GPU, 256 GB RAM node | repository recipe |
| ERA5 to ERA5-Land U-Net | 1-20 GPU-h, once | [E] |
| WRF 4 km MAM 2019-2026 | 1,650-1,850 GPU-h on rented 80-96 GB cards, $1.0-3.9k, once | [E] |

**Colab Pro+** (600 CU a month, $49.99): one weekly cycle with HourGlass is about 30 CU, so about 120 CU a month. That leaves room, as long as the local RTX 5000 Ada takes the long jobs.

---

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| DeepLST weights or data stores unavailable | delays the forecast-forced arms | retrain on an East Africa selection with the public code; keep the box small |
| Forecast forcing differs from reanalysis (biases, smoothness, drier operational soils) | lower skill | quantile-map forcing to ERA5-Land over the lookback; fine-tune DeepLST on AIFS-ENS hindcast forcing |
| DeepLST is deterministic | under-dispersive LST ensemble | report the spread-error ratio; later add noise or CRPS training |
| HourGlass not yet verified in the tropics | A2 gains uncertain | dedicated verification; keep A1 as control |
| Cloud cover limits SEVIRI truth | few scored samples in rainy seasons | dry-season box and dates; stratify by validity |
| Download volume of the 0.1 deg ensemble | slow at our site | byte ranges, crop at once, or process in AWS |
| Model version of the open AIFS-ENS unknown | mixing versions confuses comparisons | use the in-house v2 run as the reference [C] |
| WeatherGenerator weak on LST | arm W fails | the pipeline arms still answer H1-H4 |

---

## 8. References

* DeepLST: https://github.com/EarthyScience/deep_lst (BSD-3-Clause; `CITATION.cff`)
* HourGlass: Ingstad, Clare et al., arXiv:2607.11457; model `met-no/Bris-HourGlass` (Apache-2.0); implementation and test in `ea-aifs/hourglass-aifs-ens/` (`HOURGLASS_PLAN.md`, `RUNBOOK_20261210.md`)
* AIFS-ENS v2: `ecmwf/aifs-ens-2.0` model card; operational runs in `ea-aifs/fp16FahamuAIFSv2/` and `ea-aifs/bc-fp16FahamuAIFSv2/`
* ECMWF open data on AWS: `s3://ecmwf-forecasts` (`ifs/0p1/{oper,enfo}`, `aifs-ens/0p25/enfo`)
* WRF on GPU: `ea-aifs/staggered-grid-wrf-gpu/` (`test-12km-6km/RESULTS-10DAY.md`, `WRF-GPU-VS-CPU.md`, `downscaler/MAM-4KM-DOWNSCALER-PLAN.md`)
* Downscaling method: https://huggingface.co/blog/EmmaScharfmann/downscaling-a-weather-forecasting-model
* WeatherGenerator hackathon: https://events.ecmwf.int/event/582/
