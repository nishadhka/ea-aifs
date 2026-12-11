# From WRF 4 km output to an AIFS-ENS downscaler for East Africa, starting with MAM: plan and critical review

Written 2026-12-11.

**Goal:** replace CERRA, the target in the Hugging Face blog
["Downscaling a weather forecasting model"](https://huggingface.co/blog/EmmaScharfmann/downscaling-a-weather-forecasting-model),
with WRF runs at 4 km over East Africa. Then:
* train a probabilistic downscaler on (coarse, WRF) pairs;
* apply it to each AIFS-ENS member every day.

**Starting point:** the March-May long rains (MAM) of each year from 2019 to 2026.
**Grids:** the same as the tested setup: d01 at 12 km, 402 x 482; d02 at 4 km, 918 x 1,158 (15.7S-25.1N, 19.9-53.1E).

Status: speeds and memory below are measured where marked; everything else is an estimate.

## 1. Critical review of the existing plans

These are `PLAN.md` and `era5-6km/PLAN-ERA5-6KM.md`, section 9.

| Point in the existing plans | Assessment | Change |
|---|---|---|
| `PLAN.md` section 9: 156 IFS-driven free 10-day forecasts as training data | Already superseded, and rightly so. Over a 4,000 km domain a free run drifts from its driver after 2-3 days. Day 5-10 pairs then show different weather, and the net learns blur. The 10-day test run (`test-12km-6km`) is a feasibility and speed test, **not training data**. | Training pairs come only from ERA5-driven runs that are kept close to ERA5 (section 3). |
| ERA5 plan: 6 km with Kain-Fritsch as the target | The 10-day test showed the risk. KF made 75 % of the 6 km rain, with a probable 1,100 mm excess over northern Mozambique and Malawi and weak Lake Victoria storms. 6 km sits in the convective grey zone, so a downscaler would faithfully learn KF's errors. | **4 km, convection-permitting (no cumulus)** as the target. Keep a 6 km Grell-Freitas or no-cumulus run as the cheap fallback, chosen by the IMERG comparison. |
| ERA5 plan: weekly spectrally nudged segments | Nudging needs the nudged grid fully on the card. Both grids resident with nudging need 53.5 GiB. But gpuwm nudges only d01 by default, and **d01 resident with the 4 km nest streamed prices at 19.6 GiB on this card** (not yet run). | Weekly nudging of d01 with the 4 km nest streamed, or a 2-day re-initialisation. The choice comes from a one-month pilot (section 3b). |
| All seasons, 8 years (2,923 kept days) | 4 km costs about 3x the 6 km work. All seasons at 4 km would be about 3,650 simulated days. | **MAM first** (92 days a year, a quarter of the cost), then OND. Add other seasons only if a season-conditioned model is needed. |
| About 90 AIFS fields at the fine scale, with a 10-50M parameter net | Too ambitious for a first step. The blog downscaled one variable. Upper-air fields gain little real detail at 4 km, and they multiply storage. | **Phase 1: 6 surface targets** (section 4). Pass upper-air fields through from AIFS-ENS. |
| Input pathway: "ERA5 0.25 deg interpolated" in training, AIFS-ENS at inference | The two inputs take different routes. AIFS-ENS v2 lives on N320 (about 28 km) and is smoother at long leads. | Route ERA5 through the **same grid and interpolation as AIFS-ENS** (ERA5 to N320 to the WRF grid), use only AIFS-ENS output variables, and evaluate by lead time. |
| Operational AIFS-ENS stores in this repo | The routine keeps **N320 only for 432-792 h** (the AI-WQ store) and O96 (about 112 km) for 0-792 h. O96 is far too coarse as downscaler input (112 km to 4 km is 28x). | Add a **regional N320 crop for 0-360 h** to the daily routine. The East Africa box is about 3 % of N320's 542,080 cells, so a few GB per cycle for 51 members. |
| WRF treated as truth | WRF assimilates no observations. | Score the WRF targets themselves against IMERG/CHIRPS and TAHMO/GSOD before training. If rain is biased, correct the targets (for example quantile-mapped to IMERG) or add an observation term to the loss. |

## 2. Why MAM first, and which years

* **Why MAM:** the long rains carry the largest share of annual rain over Kenya, Uganda, Rwanda, Burundi, Tanzania and Ethiopia's southern highlands, and they are the hardest season to forecast. Downscaled AIFS-ENS has its highest value here.
* **Range of years in 2019-2026:**
  * wet seasons: 2020 and 2024 (floods);
  * failed or poor long rains: the 2021-2022 drought sequence;
  * near-normal years in between.

  So the net sees both tails of the distribution.
* **Held out for testing:** MAM 2024 (wet extreme) and MAM 2022 (dry). The net trains on the other six seasons.
* **Limit:** a MAM-only net is **valid only for MAM**. OND has different drivers (the Indian Ocean Dipole and ENSO), and JJAS rain sits over Ethiopia and Sudan. Extending to OND means either a second net or one net conditioned on day of year, trained on both seasons.

## 3. WRF production for MAM at 4 km

**Design: re-initialise from ERA5 every 2 days.**
* Each run is 60 h long: 12 h of spin-up, which is discarded, then 48 h kept.
* The kept windows tile 1 March 00Z to 1 June 00Z with no gaps: 46 runs per season.
* **Simulated days:** 115 per season, so **920 for 2019-2026**.
* **Inputs:** ERA5 from the public ARCO store (`--source era5 --era5-provider arco`). It is keyless and covers every year (final data to August 2026).
* **Output:** history every 3 h. Accumulated rain makes 6-hourly sums to match AIFS-ENS.

Speed per simulated day: 4 km streamed was measured on 2026-12-11 at 19.5 min per simulated hour, so 7.8 h per day. 4 km resident is estimated at 1.8-2.0 h per day on an RTX PRO 6000 or A100 80 GB. 6 km is measured at 1.53 h per day.

| Job | Simulated days | This card, 4 km streamed | Rented 80-96 GB card, 4 km resident | This card, 6 km (fallback) |
|---|---|---|---|---|
| Pilot: MAM 2024 only | 115 | about 900 h (37 days) | about 220 h: $130-460, or 1 day on 10 cards | about 175 h (7 days) |
| Pilot+: MAM 2020, 2022, 2024 | 345 | about 2,700 h (4 months) | about 660 h: $400-1,400 | about 530 h (3 weeks) |
| **Full: MAM 2019-2026** | **920** | about 7,200 h (10 months) | **about 1,750 h: $1.0-3.7k, about 1 week on 10 cards** | about 1,400 h (2 months) |
| Later: add OND 2019-2026 | +920 | | +$1.0-3.7k | |

**Storage:**
* A raw 4 km d02 history file is about 1.4 GiB per 3 h, so 920 days of raw output would be about 8 TB.
* Post-process each run as soon as it finishes: extract the targets (section 4) in fp16 or bit-rounded form. That is about 150-250 GB for 8 MAM seasons.
* Then delete the raw `wrfout`, keeping the static file and a few sample days.

## 3b. Weekly runs instead of every 2 days: evaluation and GPU hours

**Weekly design:**
* Each run starts on the day before its week: 24 h of spin-up, which is discarded, then 7 days kept.
* 13 runs per MAM season. The last run keeps 8 days to reach 1 June.
* **Simulated days:** 105 per season, so **840 for 2019-2026**. The 2-day design needs 115 per season (920).

**Spectral nudging is required for weekly runs.** Without it, days 3-7 drift from ERA5 and the pairs no longer match.

What `gpuwm check` (gpuwm 3.0.5) says about memory:

| Layout | GPU memory | Where |
|---|---|---|
| Both grids resident, 12 km nudged | 53.5 GiB | an 80-96 GB card |
| **12 km resident and nudged, 4 km streamed** | **19.6 GiB estimated** | **this card** |

On the second layout:
* gpuwm's `[nudging]` table nudges only d01 unless `[nudging.domain.2]` is added, and the guard "nudging needs a resident domain" applies only to the nudged domain.
* A per-domain `tiles = { mode = "off" }` on d01 keeps it resident.
* **Not yet run:** it needs a short smoke test after the current 4 km test finishes.

### GPU hours, MAM 2019-2026, 4 km

Speeds: 8.0 h per simulated day on this card (measured streamed, plus 0-15 % for nudging); 1.8-2.0 h per simulated day on a rented 80-96 GB card (estimate); 4.6 h per simulated day in RTX 5000 Ada-equivalent hours (3x the measured 6 km figure).

| | Weekly, nudged | Every 2 days, re-initialised |
|---|---|---|
| Runs (starts) | **104** | 368 |
| Simulated days | **840** | 920 |
| Spin-up share | 12 % | 20 % |
| RTX 5000 Ada-equivalent GPU-h | 3,900-4,300 | 4,200 |
| This card (12 km resident, 4 km streamed) | 6,700-7,700 h (9-10.5 months) | 7,400 h (about 10 months) |
| Rented 80-96 GB card | 1,650-1,850 GPU-h, $1.0-3.9k (nudging overhead offsets the saved days) | 1,650-1,850 GPU-h, $1.0-3.9k |
| Pilot, MAM 2024 only | 105 days: about 36 days on this card, or about 210 GPU-h rented ($125-440) | 115 days: about 37 days, or about 220 GPU-h ($130-460) |

**Assessment:**
* **The cost is about the same.** GPU time follows simulated days. Weekly saves about 9 %, mostly spin-up, and nudging adds some of that back.
* **Weekly is easier to run:** 104 starts instead of 368, so fewer downloads, preparations and failure points. Soil moisture and other land state also evolve continuously through the season instead of being reset to ERA5 every 2 days. That matters in MAM, where wet soil feeds back into rain.
* **Main scientific risk of weekly on this card: drift inside the 4 km nest.**
  * Only d01 is nudged. The 4 km nest is one-way and receives only its edges from d01.
  * The nest is nearly as large as d01 (3,700 x 4,600 km inside 4,800 x 5,800 km). Its interior can wander from ERA5 over 7 days, as an un-nudged run would.
  * Nudging d02 too (`[nudging.domain.2]`) needs d02 resident, so an 80-96 GB card; that memory figure has not been checked.
  * The 2-day design has no such risk: every 2 days both grids restart from ERA5.

**Recommendation: do not run all 8 years twice; that would roughly double the cost.**
1. After the current test, run a 12 h smoke test of weekly nudging with d01 resident and d02 streamed, to confirm gpuwm runs that layout.
2. Run a one-month pilot both ways (March 2024): 35 days weekly plus 39 days every 2 days, about 74 simulated days. That is about 25 days on this card, or about 150 GPU-h rented ($90-320).
3. Measure for each design:
   * how far the 4 km nest drifts from ERA5 by day of the week (500 hPa height and 850 hPa wind, coarse-grained, correlation and RMSE);
   * rain against IMERG;
   * spin-up artefacts at the 2-day restarts.
4. If the weekly nest stays close (for example, 500 hPa correlation with ERA5 still above 0.9 on day 7), run **weekly for all 8 MAM seasons**. Otherwise use the 2-day design, or weekly with d02 also nudged on a rented 80-96 GB card.

## 3c. Running on many cards in parallel

**Every WRF run in both designs is independent.**
* Each weekly run, and each 2-day window, starts from ERA5 on its own.
* Nothing passes from one run to the next.
* So runs spread across any number of GPUs, in one machine or many, with no communication between them.

**Wall time falls in proportion to the number of cards; GPU-hours and cost do not change.** Parallelism shortens the calendar, not the bill.
* **The floor is the length of one run:** you cannot finish sooner than the slowest single run.
* If weekly runs ever carry soil state from week to week (chaining), each season becomes sequential. Parallelism is then limited to 8 cards, one per year.

### Wall time, MAM 2024 pilot (37 days on this card)

| Cards | Weekly, nudged (13 runs, 105 simulated days) | Every 2 days (46 runs, 115 simulated days) |
|---|---|---|
| 1 x this card (30-32 GB, 4 km streamed, 8 h per simulated day) | about 36 days | about 37 days |
| 2 | 18 days | 19 days |
| 4 | 9.5 days | 9.5 days |
| 8 | 5.3 days | 4.8 days |
| 13 / 46 (one card per run) | **2.7 days** (one 8-day run = 64 h) | **20 h** (one 2.5-day run) |
| 1 x 80-96 GB card (resident, about 1.9-2.2 h per simulated day) | about 9 days | about 9.5 days |
| 13 / 46 x 80-96 GB | **about 17 h** | **about 5 h** |

### Wall time, MAM 2019-2026 (104 weekly or 368 two-day runs, about 1,750 GPU-h on 80-96 GB cards)

| Cards (80-96 GB, resident) | Weekly | Every 2 days |
|---|---|---|
| 1 | about 73 days | about 73 days |
| 4 | 18 days | 18 days |
| 10 | **7.5 days** | **7.5 days** |
| 26 | 3 days | 2.9 days |
| one per run (104 / 368) | about 17 h | about 5 h |
| Cost in every row | $1.0-3.9k | $1.0-3.9k |

With this card's type (streamed), the same work is about 7,400 GPU-h: 10 such cards take about 31 days.

**Which cards to rent for 4 km.**
* Big cards are cheaper per simulated day than more 32 GB cards:

  | Card | Rental | Speed | Cost per simulated day |
  |---|---|---|---|
  | RTX 5000 Ada class, streaming | about $0.5-0.8/h | 8 h per simulated day | about $4-6.40 |
  | RTX PRO 6000 or A100 80 GB, resident | about $0.6-2.1/h | about 1.9 h per simulated day | about $1.10-4 |

* So for parallel 4 km production, rent 80-96 GB cards and keep this card for smoke tests and the pilot.

**One run across several GPUs (gpuwm `[devices]`, slabs inside one machine).**
* This shortens a single run, but it is less efficient than one run per card, because of halo exchange between cards.
* Spectral nudging cannot use multi-GPU, so it is no use for the weekly design.
* For the 2-day design it could hold the 4 km tree resident on 2 x 48 GB cards instead of streaming. Whether `[devices]` splits a nested tree has not been checked.
* Use it only if more cards than runs are available, which does not happen here.

### What has to be organised for parallel runs

1. **A run list.** Extend `era5-6km/make_segments.py` with a MAM 4 km mode that writes one config per run (weekly or 2-day).
2. **A queue with done markers.** Each worker takes the next run without a `done` file, then:
   * runs `gpuwm go`;
   * checks it with `tools/check_wrf_io.py`;
   * extracts the training targets (section 4) and uploads them;
   * deletes the raw `wrfout`.

   On a cluster this is a SLURM job array; on rented machines, a small loop script per card. A failed run simply returns to the queue, and checkpoints let a stopped run resume.
3. **Stage ERA5 first.** The ARCO store has global chunks of about 0.5 GB per time step. So 8 MAM seasons is about 1.7-1.8 TB of reads (6-hourly). This machine reads ARCO at about 8.8 MB/s: about 2.5 days for all of it, and too slow for 10 workers pulling at once. Either:
   * download and crop once (in parallel, ahead of the WRF runs) to a shared disk or bucket; or
   * rent the GPUs in Google Cloud us-central1, next to the bucket.
4. **Storage per worker:** about 120 GB for one weekly 4 km run's raw output, before it is cut down to the targets. The central store needs only about 150-250 GB of targets for 8 seasons.
5. **Colab Pro+ is a poor fit.**
   * 24 h session limit: a weekly run takes about 17 h on an A100 80 GB, so it fits one session; a 2-day run takes about 5 h.
   * Few concurrent sessions are allowed.
   * 600 CU a month buys only about 70-90 A100 80 GB hours. The full set would need about 12-16k CU (about $1.2-1.6k in top-ups), at Colab's pace.
   * Rented marketplace or cloud cards with a queue are simpler.

### Training the downscaler itself (after WRF)

* **U-Net:** about 5-20 GPU-h on one card. Multi-GPU data parallelism (PyTorch DDP) is possible but not needed.
* **Anemoi graph version:** this one does need several GPUs (about 100-500 GPU-h on 4-8 A100s or H100s), using anemoi-training's built-in multi-GPU support.
* **WRF production is about 99 % of the compute,** so that is where parallel cards pay off.

## 4. Training data

| | Content |
|---|---|
| **Targets** (WRF d02, every 6 h, on the native 918 x 1,158 Mercator grid) | 2 m temperature; 2 m dewpoint (from Q2 and PSFC); 10 m u and v; 6 h total precipitation (difference of RAINC + RAINNC); mean sea-level pressure (derived). Optionally downward shortwave. |
| **Coarse inputs** | ERA5 at the same time, using only variables that AIFS-ENS v2 outputs: the surface fields above, plus about 10 pressure-level fields (T, q, u, v, z at 850/700/500 hPa) and total column water. Routed 0.25 deg to N320 to the WRF grid, with the same interpolation used later for AIFS-ENS (bilinear for state, conservative for precipitation). |
| **Static inputs** | WRF 4 km terrain, coarse terrain interpolated, and their difference; land mask, lake fraction, land use; latitude and longitude; sine and cosine of day of year and hour. |
| **What the net predicts** | Temperature, dewpoint, wind and pressure: the residual (WRF minus interpolated coarse), as in the blog. Rain: the transformed field (`log1p`) directly. |
| **Samples** | 8 seasons x 368 six-hourly times = about 2,900 pairs (about 2,200 for training). With 256 x 256 random patches that is about 16 patches per map. Consecutive times are correlated, so the effective sample size is smaller: one more reason to add OND later. |

## 5. Architecture: U-Net on a regular grid, or a graph on N320?

### 5a. U-Net on the WRF grid (recommended first)

* **Why it fits:** a U-Net needs a regular raster, and WRF's 4 km Mercator grid is exactly that (918 x 1,158). The target needs no regridding, so it suffers no smoothing.
* **Model:** a residual U-Net of 5-30M parameters (the blog used 2M for one variable).
  * **Loss:** fair CRPS over 2-4 noise-driven members per sample.
  * **Spread:** noise channels concatenated at the input, as in the blog.
* **Training:** patches on this card, about 5-20 GPU-hours.
* **Inference:**
  * Each AIFS-ENS member goes from N320 to the WRF grid, then through the U-Net, with a fresh noise sample each pass.
  * 51 members x 60 six-hourly leads is about 3,000 passes of a 1 M-pixel map: **about 10-15 minutes per day on one GPU**.

### 5b. Graph encoder-processor-decoder in Anemoi (the AIFS-ENS stack)

* **Layout:**
  * input nodes: N320 points over the region (about 17k);
  * output nodes: the WRF 4 km points (1.06M), or a regional cut of an ECMWF grid;
  * a hidden mesh at about 10-20 km in between.
* **Training:** with anemoi-training, using either:
  * its ensemble CRPS task ([Anemoi CRPS set-up](https://anemoi.readthedocs.io/projects/training/en/latest/user-guide/kcrps-set-up.html)); or
  * diffusion, which is how current ECMWF-partner downscaling work is built:
    * CAERRA-ML: ERA5 to CERRA 5 km and CARRA 2.5 km, a graph transformer trained as a diffusion model in Anemoi ([EuroHPC](https://www.eurohpc-ju.europa.eu/caerra-ml-development-machine-learning-based-methods-downscaling-era5-global-reanalysis-european-and_en), [C3S GA slides](https://climate.copernicus.eu/sites/default/files/custom-uploads/9th%20C3S%20GA/Day2/Day%202.7_Block%20II_STOYLEN.pdf));
    * AROME-DS at Météo-France ([EGU26](https://meetingorganizer.copernicus.org/EGU26/EGU26-2566.html?pdf));
    * the DestinE downscaling course ([slides](https://events.ecmwf.int/event/495/contributions/5754/attachments/3483/5864/downscaling_destinE_course.pdf)).

    These are preliminary or preprint results so far; none is a published operational system.
* **Pros:**
  * N320 AIFS-ENS fields go in natively, with no input regridding.
  * It is the same tooling, data format (anemoi-datasets) and loss family as AIFS-ENS.
  * It can output on an ECMWF grid.
* **Cons:**
  * 1M output nodes need tens of GB of activations.
  * Training takes multiple A100s or H100s for days (about 100-500 GPU-hours) and more data than 8 MAM seasons.
  * More engineering.

### 5c. "An ECMWF N/O grid at 4 km"

* **Which grid:** ECMWF's grid at about 4.4 km is octahedral **O2560** (TCo2559, used in DestinE and nextGEMS). There is no regular "N" grid at 4 km. Over the d02 box a regional O2560 cut has about 0.9M points.
* **For a U-Net:** reduced Gaussian rows have different lengths, so a U-Net cannot use O2560 directly. Train on the WRF grid (or a regular 0.04 deg lat-lon grid), and regrid outputs to O2560 only for delivery or comparison.
* **For a graph model:** a regional O2560 cut is a natural output node set.

### 5d. "Can the U-Net imitate AIFS-ENS training?"

**Yes, for the parts that matter to a downscaler:**
1. **CRPS-type loss over several members per sample.** AIFS-ENS uses an almost-fair CRPS; the blog's fair CRPS is the same idea.
2. **Noise injection for spread.** AIFS-ENS conditions its layers on noise; the U-Net takes noise channels. Either way, each pass gives a new member.
3. **The same variable set, normalisation and data format** (anemoi-datasets zarr), so the inference pipeline reads AIFS-ENS output directly.

**What does not transfer, and is not needed:** AIFS-ENS is an autoregressive forecaster trained with rollouts on decades of global data. The downscaler maps one time to one time, with no rollout, so it is much smaller and cheaper to train.

**Verdict:** the approach is addressable.
* Start with **5a**, a U-Net on the WRF grid with AIFS-ENS-style CRPS and noise. It trains on this card in hours and is the direct analogue of the blog.
* Move to **5b** only if 5a falls short on rain extremes or spectra, or if ECMWF-grid output is required. Even then, 5a is the baseline to beat.

## 6. Evaluation (held out: MAM 2024 and MAM 2022)

1. **Against WRF itself**, with ERA5 inputs:
   * CRPS and spread-skill ratio;
   * power spectra: does the downscaled field have 4 km detail, or blur?
   * rain fractions skill score (FSS) at 20-100 km, and the 99th percentile.
2. **Against observations:**
   * IMERG and CHIRPS rain (FSS, frequency bias by intensity);
   * TAHMO/GSOD station 2 m temperature and wind.
   Compare with:
   * plain bilinear ERA5;
   * WRF itself, which is the upper bound for the net.
3. **On AIFS-ENS forecasts** for MAM 2025 and 2026 cycles: CRPS by lead time (0-15 days) against IMERG and stations, and the drop in skill from ERA5 inputs to forecast inputs.
4. **Key places:**
   * Lake Victoria's nocturnal storms;
   * the Ethiopian and Kenyan highlands;
   * the Indian Ocean coast;
   * Mount Kenya and Kilimanjaro: does 4 km terrain give realistic temperature lapse and rain enhancement?

## 7. Order of work

1. Finish the 12 h 4 km speed test (running), then do a 4 km vs 6 km (KF, Grell-Freitas, no cumulus) comparison against IMERG for one case.
2. Add the regional N320 0-360 h crop to the daily AIFS-ENS routine, so inference inputs exist going forward.
3. **Design pilot** (section 3b): March 2024, weekly nudged against every 2 days; choose one. Then the **pilot:** 4 km WRF for MAM 2024: 220 GPU-h rented ($130-460), or about 37 days on this card. Post-process to targets and score against IMERG.
4. Train the U-Net on a provisional split: pilot data plus MAM 2020 and 2022. Check the spectra, CRPS and rain.
5. If useful: run the full MAM 2019-2026 set (about 1,750 GPU-h rented, $1-3.7k), retrain with 2024 and 2022 held out, and evaluate on AIFS-ENS MAM 2025-2026.
6. Then OND 2019-2026 for a two-season net, and an Anemoi graph version only if needed.

## 8. Risks

* **WRF biases become the target.** This is the main scientific risk; mitigated by step 3's IMERG scoring and target correction.
* **ERA5-to-AIFS-ENS input shift at long leads.** Mitigated by the same input route and lead-time evaluation. Optional: train on lightly smoothed ERA5 as augmentation.
* **Rain.** It is heavy-tailed, and CRPS on `log1p` can under-predict extremes. Check the 99th percentile and consider a weighted CRPS.
* **Small sample.** 8 MAM seasons, strongly autocorrelated. Keep the net small, use patches and augmentation, and add OND.
* **Unverified pieces:**
  * gpuwm's 4 km memory pre-check fails even though the streamed run works;
  * 4 km nudged memory has not been checked;
  * rented-card speeds are scaled estimates, not measured.
