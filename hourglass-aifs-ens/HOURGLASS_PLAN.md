# HourGlass on AIFS-ENS v2 — hourly products for the 51-member operational run

Plan for adding **hourly** output to the operational `fp16FahamuAIFSv2` run (51 members,
AIFS-ENS v2.0, N320, 6-hourly steps to 792 h) with the HourGlass temporal downscaler of
Ingstad, Clare et al. (2026), using the published checkpoint
[`met-no/Bris-HourGlass`](https://huggingface.co/met-no/Bris-HourGlass/tree/main).

Scope: the **operational 51-member forecast**, not the bias-corrected hindcast entry
(`bc-fp16FahamuAIFSv2`). The AI-WQ competition scores weekly means, so HourGlass adds
nothing there. The value is in **operational East Africa products** that need sub-6-hourly
information: daily maximum and minimum temperature, hourly rain intensity, the diurnal cycle of
convection (Lake Victoria night-time storms, coastal sea-breeze rain), and wind peaks.

Written 2026-12-10. Status (2026-12-11): **Phases 0 and 1 done; 51-member test to 72 h done on the
10 Dec forecast** (section 8, `RUNBOOK_20261210.md`). Phase 2 (verification) is next.

---

## 1. The paper in brief

**HourGlass: A probabilistic data-driven temporal downscaler for hourly global and regional
weather forecasting.** M. S. Ingstad, M. C. A. Clare, et al. (MET Norway + ECMWF),
arXiv:2607.11457, 13 July 2026.

### 1.1 Problem

Data-driven forecasters (AIFS, GraphCast, Bris …) step 6-hourly. Many uses need hourly
values. Stepping hourly directly accumulates error and inherits temporal artefacts. The
alternative is a separate model that **reconstructs the hours between two forecast states**.
Earlier interpolators (Leinonen et al. 2024, AFNO; Zhong et al., FuXi) were trained with MSE
on ERA5. They smooth most in the middle of the window, where uncertainty is highest, and they
learn ERA5's jumps at the 4D-Var window boundaries (09 and 21 UTC).

### 1.2 Method

| Aspect | HourGlass |
|---|---|
| Task | input = full states at **t0 and t+6 h** from the forecaster; output = **t+1 … t+6 h** together |
| Architecture | Anemoi encoder–processor–decoder, **graph transformer** in encoder, processor and decoder; 1,024 channels, 16 processor layers (as the AIFS/Bris forecasters) |
| Time output | extra time dimension in the decoder: all six hours in **one forward pass** |
| Stochasticity | noise injected in the latent space, **shared across the six output hours**, so one pass is one temporally coherent sample; trained as a 2-member ensemble |
| Loss | almost-fair CRPS (ε = 0.025, AIFS-CRPS style) **plus** CRPS of window aggregates (min, max, mean, hour-to-hour difference) for temporal consistency; Bris adds an FFT (spectral) CRPS term |
| Anchor | prognostic variables predicted as tendencies with a backward skip connection, so **hour 6 is the forecaster's state unchanged** |
| Diagnostics | `tp` (1 h), `cp` (global model only), `ssrd`, `strd` are **diagnosed** from the other fields, not taken from the forecaster |
| Training data | **IFS operational forecasts** (TCo1279 regridded to N320), not ERA5, which avoids the 4D-Var jumps; continuous 18-hour segments from lead times **12–29 h** |
| In operation | **one** downscaled realisation per member and window (the ensemble spread comes from the forecaster's members) |

### 1.3 Two models in the paper

| | AIFS-HourGlass (ECMWF) | Bris-HourGlass (MET Norway) |
|---|---|---|
| Grid | global N320 (~31 km), level-6 processor graph (~100 km) | stretched: N320 global + 2.5 km Nordic; levels 7/10 graph |
| Pressure levels | 13, incl. 600 hPa | 12, **no 600 hPa** (MEPS has none) |
| Training | IFS forecasts 2016-01 – 2022-05, 200k iterations on 16 GH200 (~120 h) | O96 pre-train (200k) → **N320 fine-tune (50k, IFS 2016–2023)** → stretched-grid fine-tune (50k, IFS + MEPS) |
| Applied to | AIFS-Single v1, **AIFS-ENS v1** | Bris (10 members) |
| Published weights | **not released** (as of this writing) | **released**: `Bris-HourGlass_n320_*` and `Bris-HourGlass_stretched_*` |

### 1.4 Results relevant here

- Against SYNOP (2025), hourly RMSE and CRPS of AIFS-HourGlass applied to AIFS-Single and
  AIFS-ENS v1 **follow the hourly IFS curves through each 6-hour window**. The skill of the
  parent is kept, and no artificial jumps appear inside the window.
- Spectra show **more small-scale power** than the parent; spectra of the hour-to-hour
  increments show no smoothing toward the window centre.
- **Precipitation is the weak spot.** Hourly `tp` is diagnosed, so it is not the forecaster's
  rain. Intense rates are underestimated: in the US Southern Plains MCS case, observations
  exceeded 40–50 mm/h, while the best AIFS-HourGlass-ENS members reached 30–35 mm/h.
  Precipitation spectra lose power at large scales, as the AIFS-ENS control does.
- Bris: the 24-h maximum of 2t and of 10 m wind is captured about as well as by the hourly
  MEPS NWP ensemble, and much better than a cubic-spline interpolation of the 6-hourly
  forecast.
- HourGlass inherits the forecaster's biases at the window boundaries. For example, a dry
  bias at hour 6 shows in the hours before it.
- No results beyond a few days of lead time, and **nothing on subseasonal leads**.

---

## 2. Is `met-no/Bris-HourGlass` ready to run on AIFS-ENS v2? — assessment

### 2.1 What the repository holds

| File | Size | Use |
|---|---|---|
| `Bris-HourGlass_n320_inference.ckpt` | 1.21 GB | **global N320, the one we would use** |
| `Bris-HourGlass_n320_training.ckpt` | 3.1 GB | for fine-tuning |
| `Bris-HourGlass_stretched_inference.ckpt` / `_training.ckpt` | 1.45 / 3.29 GB | Nordic 2.5 km stretched grid, not useful for East Africa |
| `configs/Bris-HourGlass_{o96,n320,stretched}.yaml` | | training configs |

Licence Apache-2.0. Hugging Face flags the `.ckpt` files "unsafe", which is the standard flag for pickled
checkpoints. They must be loaded in an isolated environment from a pinned revision.

### 2.2 The N320 config, read against AIFS-ENS v2 output

From `configs/Bris-HourGlass_n320.yaml`:

- `frequency: 1h`, `explicit_times: input [0, 6] → target [1 … 6]`, model
  `AnemoiModelEncProcDecEnsInterpMulti`, task `GraphEnsInterpMulti`,
  loss `AlmostFairKernelCRPS (alpha 0.95)` with aggregate outputs `mean, max, min, diff`.
- Training data `aifs-od-fc-oper-0001-mars-n320-2016-2024-1h-v1.zarr`, i.e. IFS operational
  forecasts at N320, hourly; training years 2016–2023, validation 2024.
- Variables (`select`):

| HourGlass N320 needs | Role in HourGlass | AIFS-ENS v2 provides? |
|---|---|---|
| `z, t, u, v, w, q` at 50, 100, 150, 200, 250, 300, 400, 500, 700, 850, 925, 1000 hPa | prognostic input | **yes**: z/t/u/v prognostic; `w` diagnostic output; `q` prognostic at 100–1000, diagnostic at 50. AIFS also has 600 and 10 hPa, which HourGlass ignores |
| `10u 10v 2d 2t msl skt sp tcw` | prognostic input | **yes**, prognostic |
| `tcc hcc mcc lcc` | input (not in the diagnostic list in this config) | **yes**, diagnostic output of AIFS-ENS v2 |
| `tp ssrd strd` | **diagnosed by HourGlass** | not needed as input |
| `lsm z` (surface geopotential), `insolation`, sin/cos of julian day, local time, lat, lon | forcing | `lsm`, `z` from the AIFS constants; the rest computed |

**Every input HourGlass needs is in the AIFS-ENS v2 output state at every 6-hour step, on the
same N320 grid.** No regridding, and no field is missing, except at the **initial time**
(section 2.4, gap 3).

### 2.3 Readiness verdict

**Usable, but not plug-and-play.** It can be tested now, with these caveats:

1. **This is not the model the paper paired with AIFS-ENS.** The paper's AIFS-HourGlass
   (13 levels, ECMWF) is unreleased. The published N320 checkpoint is the global stage of the
   Bris chain (12 levels, no 600 hPa). It was trained on the same kind of data (IFS N320
   forecasts), so it should transfer, but its skill on AIFS-ENS input is **untested**. That is
   what this plan tests.
2. **Software pin.** Training and the checkpoints come from the Anemoi Core branch
   [`feature/ens_interp`](https://github.com/ecmwf/anemoi-core/tree/feature/ens_interp). The
   README says *"porting the checkpoints to a newer version is not supported"*. Our operational
   stack is anemoi-inference 0.8.3 + anemoi-models 0.11.2 + torch 2.7 (`fp16FahamuAIFSv2`).
   HourGlass therefore needs its **own environment**, built from that branch, and a **separate
   process** from the AIFS-ENS rollout.
3. **No inference recipe.** The repository has weights and training configs only. It is not
   yet known whether anemoi-inference (in the branch's era) has a runner for
   `explicit_times` interpolators. Plan for a **small custom driver**: load the checkpoint, build
   the input tensor `[t0, t6]` in the checkpoint's variable order, call the model's predict
   step, and unpack six hours. Phase 0 settles this.
4. **Distribution shift.** Trained on IFS forecasts at leads 12–29 h. Applied to AIFS-ENS
   states at leads of days to weeks, where fields are smoother and less extreme. Because hour 6
   is anchored to the forecaster, the risk is mostly in the **diagnosed** fields (`tp`, radiation)
   and the hour-to-hour variability, so these are what to verify.
5. **Region.** Verified on SYNOP in Europe and the US. Tropical convection and the East
   African diurnal cycle are not shown in the paper and must be checked.

### 2.4 Integration gaps, and how to close them

| # | Gap | Resolution |
|---|---|---|
| 1 | The operational run does **not keep the full N320 state**: stores are the O96 corpus (120 variables, ~112 km) and a 10-variable N320 sidecar (`CYCLE_DATA_INVENTORY.md`). HourGlass needs ~90 fields at N320 at t0 and t6 | write the **full N320 state** for the HourGlass window only (e.g. 0–360 h) to a **per-member transient store** on local disk, run HourGlass, delete. ~100 fields × 542,080 × 2 B (fp16) ≈ **108 MB per step**; 60 steps (15 days) ≈ 6.5 GB per member, transient |
| 2 | Two incompatible anemoi stacks in one process | two processes and two environments: the rollout (current env) writes states; the HourGlass driver (feature/ens_interp env) reads them. On the 30 GB RTX 5000 Ada box both models may fit on one GPU at once (AIFS-ENS v2 fp16 uses ~11.6 GB); otherwise run them one after the other per member |
| 3 | **t0 lacks diagnostics**: the initial state (IFS open data) has no AIFS `w`, `tcc`/`hcc`/`mcc`/`lcc`, `q_50`, which HourGlass needs at t0 of the first window (0–6 h) | (a) start hourly products at window **6–12 h**; or (b) take `tcc`/`w`/`q50` at 0 h from IFS open data (oper/enfo 0 h fields) for window 0–6 h. Days 1–15 products need (b) only for the first 6 hours, so (a) is acceptable first |
| 4 | Variable names and units: AIFS uses `z_500` (geopotential) etc., HourGlass expects the IFS names of its training set | map by name from the checkpoint's `data_indices` (Phase 0); both come from MARS IFS conventions, so expect an identity map apart from dropping 600/10 hPa and the wave and soil fields |
| 5 | Hourly `tp` is HourGlass's own diagnosis; the sum over 6 h ≠ the AIFS 6-hour `tp` | for products, offer both: **rescale** the hourly `tp` so the 6-hour sum matches the AIFS member's 6-hour `tp` (keeps AIFS totals and HourGlass timing), and the raw HourGlass `tp`. Verify both |
| 6 | The checkpoint is a pickle | isolated venv; pin the Hugging Face revision hash; record the SHA-256 of the file |

---

## 3. What hourly output buys the operational run

| Product (East Africa, days 1–15) | Why hourly is needed | HourGlass fields |
|---|---|---|
| **Daily Tmax / Tmin** (and heat-stress days) | the extremes fall between 00/06/12/18 UTC; in East Africa Tmax is ~10–12 UTC, so the 12 UTC step misses the peak | `2t` hourly → daily max/min per member → probabilities |
| **Hourly rain intensity**, P(> 10, 20 mm/h) | flash-flood risk depends on intensity, not on 6-hour totals | `tp` (raw and rescaled) |
| **Diurnal timing of convection** (Lake Victoria nocturnal storms, highland afternoon storms, coastal rain) | phase of the diurnal cycle; 6-hourly steps alias it | `tp`, `tcc`, `cp` if present |
| **Wind peaks** (Lake Victoria boating safety, coastal and marine) | peak gusts between steps | `10u`, `10v` hourly → daily max speed |
| **Solar radiation** (energy, agriculture) | `ssrd` is strongly diurnal | `ssrd` hourly |

The AI-WQ weekly products and the hindcast correction do not change.

---

## 4. Phased plan

### Phase 0 — environment and checkpoint inspection (CPU only, ~0 CU, 1 day)

1. Build a venv `hourglass` from `ecmwf/anemoi-core@feature/ens_interp` (pin the commit),
   with torch matching the GPU box (CUDA 12, sm_89).
2. Download `Bris-HourGlass_n320_inference.ckpt` and `configs/` at a pinned revision; record
   the SHA-256.
3. Inspect the checkpoint metadata: variable list and order (`data_indices`), which variables
   are prognostic, diagnostic and forcing, the time indices, the normalisation statistics, and
   whether the graph is embedded. **Confirm the table in 2.2.**
4. Find the inference entry point: an anemoi-inference interpolator runner if one exists in
   the branch; otherwise write `hg_driver.py` (load the model, `predict_step` on a `[t0, t6]`
   batch, noise seed per member and window).
5. Write the name map AIFS-ENS v2 → HourGlass (gap 4) and the forcing computation
   (insolation, sin/cos).

**Exit:** a dry forward pass on random tensors of the right shape runs on CPU, and the
variable map covers every HourGlass input.

### Phase 1 — single-member smoke test (one GPU, ~1 h, ~3 CU on an L4 or free on the box)

1. Take one 3 Dec member (`hc-inputs-tmp/1203/2026/input_state_member_001.pkl` on
   source.coop). Run the AIFS-ENS v2 rollout to **72 h**, saving the **full N320 state** at
   every step to a local Zarr store (add a `--full-state-window 0-72` option to
   `run_local_icechunk_v2.py`).
2. Run HourGlass on windows 6–12 … 66–72 h (gap 3a) → hourly states.
3. Checks:
   - hour 6 of each window equals the AIFS state to rounding (anchor);
   - time per window, peak VRAM, and GPU utilisation;
   - hourly `2t`, `10 m wind`, `tp`, `tcc` maps over East Africa (10°S–15°N, 25°–52°E):
     a diurnal cycle with peaks in the right hours, no jumps at the 6-hour boundaries;
   - Σ hourly `tp` over 6 h vs the AIFS 6-hour `tp` (ratio map, bias);
   - the same window run twice with different noise seeds gives different but plausible hours.

**Exit:** coherent hourly fields, anchors exact, measured cost per window.

### Phase 2 — verification (CPU-heavy, 1–2 weeks of part-time work)

Hindcast-style, on 4–6 past operational dates for which pkls exist (5 Nov – 3 Dec 2026), with
**10 members** each, days 1–10:

| Truth | What it tests |
|---|---|
| **ERA5 hourly** (N320, ARCO; one request at a time per the MARS/CDS rule) | diurnal amplitude and phase of `2t`, `tcw`, wind; caveat: ERA5 jumps at 09/21 UTC (paper §2.3) |
| **IFS HRES / ENS open data** (3-hourly to 144 h) | intermediate hours vs NWP |
| **Station data**: SYNOP via the ECMWF archive, TAHMO / KMD / national stations if available through ICPAC | Tmax/Tmin, hourly rain, wind peaks: the products of section 3 |
| **IMERG** (30-min, 0.1°) | hourly rain intensity and diurnal phase over the Lake Victoria basin |

Baselines: (i) the 6-hourly AIFS-ENS v2 with cubic-spline (or linear) interpolation to hours;
(ii) daily Tmax approximated by max(06, 12 UTC). Scores: CRPS and RMSE per hour of day,
diurnal-cycle composites, CRPS of daily Tmax/Tmin, a reliability diagram for P(rain > x mm/h),
and the fractions skill score for hourly rain.

**Go/no-go:** HourGlass beats the spline baseline on daily Tmax/Tmin CRPS and on the diurnal
phase of rain, and shows no artefacts at the window boundaries. If hourly `tp` is poor but the
other fields are good, ship temperature, wind and radiation products and treat rain as
experimental.

### Phase 3 — 51-member operational trial (one cycle)

1. In the operational worker, after each member's rollout, write the full N320 state for
   **0–360 h** (61 steps, ~6.6 GB fp16 per member, transient), run HourGlass on 59 windows
   (6–12 … 354–360 h), crop to East Africa plus a margin, write hourly products, then delete
   the full states.
2. Product store (new): `hourly-products/<YYYYMMDD>/m<NNN>/hourly_ea.nc`, holding `2t, 10u,
   10v, tp (raw + rescaled), ssrd, tcc` hourly for 6–360 h over East Africa, ~0.1–0.3 GB per
   member compressed. Derived ensemble products in `hourly-products/<date>/ens/`:
   daily Tmax/Tmin quantiles, P(rain > 10/20 mm/h), max wind.
3. Measure the wall time added per member, the cost, the storage, and failures.

### Phase 4 — routine

- Add HourGlass as an optional stage of the weekly operational run (flag `--hourglass
  0-360`). It runs only after the member's AIFS-ENS output is complete, and it never blocks
  the AI-WQ products.
- Monitoring: anchor check per window; daily Tmax sanity range; `tp` ratio vs AIFS.
- Monthly verification against station data (Phase 2 scripts as a routine).

---

## 5. Cost and time estimates (pre-test; the measured numbers are in section 8)

The HourGlass network is the same size as the forecaster (1,024 channels, 16 graph-transformer
layers, N320) and does one forward pass per 6-hour window. So **one window should cost about
one AIFS-ENS step**: ~3.6 s on an L4 at fp16 (470 s / 132 steps, measured for the hindcast
members), plus reading the two states.

| Configuration | Windows per member | GPU time per member | 51 members | On Colab L4 (2.73 CU/h) |
|---|---|---|---|---|
| days 0.25–15 (59 windows) | 59 | ~4–6 min | ~4–5 GPU-h | ~11–14 CU |
| days 0.25–33 (131 windows) | 131 | ~9–13 min | ~8–11 GPU-h | ~22–30 CU |
| writing full N320 states (I/O) | | +1–2 min | +1–2 h | +3–5 CU |

On the local RTX 5000 Ada box the GPU cost is free; only wall time counts: about **+5–8
minutes per member** for 15 days. Storage: transient ~6.6 GB per member; kept East Africa
hourly products ~5–15 GB per cycle. **Recommended operational window: 0–15 days.** Beyond two
weeks the hourly detail of individual members carries little predictable signal, and
weekly/daily aggregates suffice.

---

## 6. Risks and open questions

| Risk | Mitigation / test |
|---|---|
| Bris-HourGlass N320 ≠ the paper's AIFS-HourGlass; untested on AIFS-ENS v2 input | Phase 1–2 verification; ask ECMWF/MET Norway whether AIFS-HourGlass weights will be released (the paper's ECMWF co-authors) |
| Old anemoi branch, unsupported for porting | separate pinned env; container image; do not upgrade |
| Hourly `tp` biased low for extremes; diagnosed rain ≠ AIFS rain | rescaled `tp` variant; verify against IMERG; label rain as experimental until verified |
| Long-lead distribution shift (trained on 12–29 h IFS) | restrict to 0–15 days; verify CRPS by lead day |
| Tropical/East African diurnal cycle unverified | Phase 2 station + IMERG verification is the key test |
| t0 diagnostics missing | start at 6 h, or take 0 h fields from IFS open data |
| VRAM if both models share one GPU | run sequentially per member; HourGlass chunking (`num_chunks` 8 in config) |
| Pickle checkpoint | isolated env, pinned revision, SHA-256 recorded |

Open questions for Phase 0:

1. Is there an anemoi-inference runner for `explicit_times` interpolators in the
   `feature/ens_interp` era, or is a custom driver needed?
2. Does the checkpoint embed the N320 graph, or does it need `n320.pt` rebuilt with
   anemoi-graphs from that branch?
3. Are clouds prognostic or diagnostic in this checkpoint (the paper says diagnostic in the
   global model; this config lists them only as unnormalised inputs)?
4. Is `cp` output by this checkpoint (paper: "global model only")?

---

## 7. Folder layout

```
hourglass-aifs-ens/
  HOURGLASS_PLAN.md          this document
  env/                       pinned venv / container recipe for feature/ens_interp
  env/setup_hg_env.sh        HourGlass venv (anemoi-core feature/ens_interp @eb723fa) + checkpoint @5dac352   [done]
  hg_inspect.py              Phase 0: checkpoint metadata, variable map                                       [done]
  aifs_full_states.py        AIFS-ENS v2 rollout keeping the full N320 state (float32) per step               [done]
  hg_driver.py               [t, t+6] -> hourly t+1..t+6 for one member, East Africa crop, anchor check        [done]
  hg_check.py                diurnal cycle, boundary jumps, rain sums vs AIFS                                  [done]
  hg_test_members.sh         per-member rollout + HourGlass + upload to source.coop                            [done]
  hg_products.py             daily Tmax/Tmin, rain-intensity probabilities, wind max                           [to do]
  verify/                    Phase 2: ERA5/IMERG/station verification scripts                                  [to do]
  RUNBOOK_<date>.md          one per trial cycle (RUNBOOK_20261210.md)
```

## 8. Test outcome — 10 Dec 2026, 51 members, 6–72 h

Details in `RUNBOOK_20261210.md`. The 51 real-time IFS-open-data starting states of 10 Dec 00 UTC
(built by the bc-fp16 Phase A routine) → AIFS-ENS v2 to 72 h on a Colab L4 with the full N320 state
kept → HourGlass on windows 6–12 … 66–72 h → hourly East Africa netCDF per member on source.coop
(`forecasts/fp16FahamuAIFSv2/hourglass-test/1210/`).

### 8.1 What the test settled

| Plan item | Outcome |
|---|---|
| Inputs (section 2.2) | **confirmed**: 98 checkpoint variables, all 84 forecaster inputs in the AIFS-ENS v2 output |
| Software pin (2.3-2) | works: separate Python 3.12 venv, anemoi-models 0.9.5.post27 / anemoi-training 0.6.5.post27 from `feature/ens_interp` @ `eb723fa`; two venvs, two processes |
| Inference recipe (2.3-3) | **no anemoi-inference runner needed**: checkpoint `pre_processors` → `model(x[..., data.input.full])` → `post_processors`, one forward pass per window |
| Open questions (section 6) | graph **embedded** in the checkpoint; clouds are **inputs**; **no `cp`** output; t0 lacks only the 4 cloud fields (`w` and `q_50` are in the pkl), so window 0–6 h needs only clouds from IFS open data |
| Anchor (1.2) | hour 6 = AIFS state to rounding in all 51 × 11 windows (2t 1.5×10⁻⁵ K, msl 0.008 Pa, 10u 6×10⁻⁶ m/s) |
| Gap 1, full N320 state | transient float32 states per member (~190 MB per step); **float16 overflows** for msl and z — do not use |

### 8.2 Measured cost (replaces section 5)

| | Estimate (section 5) | Measured |
|---|---|---|
| AIFS-ENS v2 rollout, 72 h, full state saved (L4 fp16) | — | 71 s per member |
| HourGlass per 6-h window (L4) | ~3.6 s | **16.5 s** (bf16, `ANEMOI_INFERENCE_NUM_CHUNKS=32`; OOM at the default 1 chunk on 22 GB) |
| Peak GPU memory (HourGlass) | — | 14.6 GB |
| 51 members, 6–72 h | — | ~4.5 h on one L4; whole test **16 CU** incl. setup and a 30-min idle |
| 51 members, 6–360 h (15 days) | 4–5 GPU-h, 11–14 CU | **~14–16 h on one L4, ~40 CU** — or wall time only on the RTX 5000 Ada box (30 GB, fewer chunks, faster) |
| Kept output | 5–15 GB per cycle | 19 MB per member per 66 h, East Africa, 10 fields → ~4.5 GB per cycle for 15 days |

### 8.3 First look at the physics (member 1)

- 2t over East African land: smooth diurnal cycle, min 19.7 °C at 03 UTC (06 local), max 30.2 °C at
  12 UTC (15 local) — peaks fall between the 6-hourly steps, which is the point of the exercise.
- No artefacts at the joins: mean hour-to-hour |Δ2t| 0.89 K across 6-h boundaries vs 0.95 K inside.
- Rain: HourGlass 6-h sums within ~10 % of the AIFS 6-h `tp` (0.43/0.44, 0.58/0.53, 0.80/0.71 mm, EA mean);
  hourly peaks 13–20 mm/h.
- `tcc` within [0, 1]; `ssrd` peak ~1,250 W m⁻² — slightly high, to check in Phase 2.

### 8.4 Decision and next steps

The published Bris-HourGlass N320 checkpoint **runs on AIFS-ENS v2 output without retraining** and
gives coherent hourly fields. Not yet known: whether it beats spline interpolation against observations
in East Africa. Next:

1. **Phase 2 verification** (section 4) — ERA5 hourly, IMERG, stations; 10 members × 4–6 dates;
   spline baseline; daily Tmax/Tmin CRPS, diurnal rain phase, `ssrd` level.
2. `hg_products.py` — daily Tmax/Tmin quantiles and P(rain > 10/20 mm/h) from the 51 test files.
3. Time HourGlass on the RTX 5000 Ada (fewer chunks) before choosing where the 15-day window runs;
   on Colab L4 it would add ~40 CU per weekly cycle.

## References

- Ingstad, Clare et al., *HourGlass: A probabilistic data-driven temporal downscaler for
  hourly global and regional weather forecasting*, arXiv:2607.11457 (2026).
- `met-no/Bris-HourGlass` model card and configs, Hugging Face (Apache-2.0).
- Anemoi Core branch `feature/ens_interp`: https://github.com/ecmwf/anemoi-core/tree/feature/ens_interp
- AIFS-ENS v2.0 model card, `ecmwf/aifs-ens-2.0` (variable table used in section 2.2).
- Lang et al., *AIFS-CRPS: ensemble forecasting using a model trained with a loss function
  based on the CRPS*, npj AI 2026.
- Operational run: `fp16FahamuAIFSv2/` (`CYCLE_DATA_INVENTORY.md`, `LOCAL_GPU_RUN.md`,
  `run_local_icechunk_v2.py`).
