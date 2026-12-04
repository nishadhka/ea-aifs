# Spectral nudging, WRF vertical levels, and matching AIFS-ENS v2 variables to WRF output

Written 2026-11-24 for the East Africa 6 km ERA5-driven training set (`PLAN-ERA5-6KM.md`).
Facts about gpuwm come from its documentation (`arwen/docs/public/NUDGING.md`, `docs/grib2-export.md`)
and from the installed gpuwm 3.0.5 code and tables (`gpuwm/data/ml_export/variables.json`,
`gpuwm/io/history_selection.py`). Memory figures come from `gpuwm check`. The AIFS-ENS v2 variable list
is taken from the ECMWF model card and implementation page (links at the end); which of those
variables are in ECMWF open data is not stated there, so check before relying on any single one.

---

## 1. Spectral nudging

### 1.1 The problem it solves

A regional model is driven only through its lateral boundaries. Inside a large domain (ours is
3,672 x 4,632 km) the model's own weather can drift away from the driving analysis: a trough sits
a few hundred km off, a jet is displaced, and after a few days the regional fields no longer show
the same synoptic situation as ERA5. For a downscaling dataset this is fatal. The training pair
"ERA5 at time t / WRF at time t" must describe the same weather, otherwise the network learns noise.

Nudging adds a relaxation term that pulls the model back toward the analysis. **Grid (analysis)
nudging** pulls every grid point, so it also erases the fine-scale structure the regional model was
run to create. **Spectral nudging** (von Storch et al. 2000; Miguez-Macho et al. 2004) pulls only the
**large horizontal scales**, which ERA5 resolves well, and leaves the small scales free to develop
from the 6 km terrain, coastlines, lakes and convection.

### 1.2 How it works

For each nudged variable a (u, v, potential temperature, geopotential; optionally humidity), at every
model step:

```
da/dt = (model tendencies) - G_a * W(z) * F_K[ a_model - a_analysis ]
```

* `a_analysis` is ERA5 interpolated to the WRF grid and linearly in time between the 6-hourly analyses.
* `F_K[...]` is a **low-pass filter in wavenumber space**: the 2-D difference field is Fourier
  transformed in x and y, every wavenumber above `xwavenum` (x) and `ywavenum` (y) is set to zero, and
  the result is transformed back. Only differences at wavelengths longer than
  `L_x / xwavenum` and `L_y / ywavenum` remain.
* `G_a` is the nudging coefficient (s^-1). Its inverse is the relaxation time scale.
* `W(z)` is the vertical profile. Nudging is usually switched off inside the planetary boundary
  layer and ramped in above it, so the surface layer, the boundary layer and convection stay the model's own.

The model therefore keeps ERA5's position and amplitude for the planetary and synoptic waves, while
everything shorter than about 1,000-1,500 km (sea breezes, lake breezes, mountain flows, mesoscale
convective systems, the low-level jets over the Turkana channel and the Somali coast) is produced by WRF.

### 1.3 In WRF and in ArWen

In stock WRF it is `grid_fdda = 2` in `&fdda` with `xwavenum`, `ywavenum`, `guv`, `gt`, `gph`, `gq`,
`if_no_pbl_nudging_*`, `if_zfac_*`/`k_zfac_*`, `fgdt`, `gfdda_interval_m` and `gfdda_end_h`, fed by a
`wrffdda_d01` file from `real.exe`. ArWen (gpuwm 3.0.5) implements the same method on the GPU,
following WRF 4.7.1 `module_fdda_spnudging.F` (WRF namelists with `grid_fdda = 2` import directly).
It builds the analyses itself during preparation into `<prepared-root>-nudging/d01/`, so no `real.exe` is needed.
Properties that matter here:

* applied once per model step, like WRF. gpuwm refuses any setting where coefficient x step x hold steps > 1;
* nudges physical temperature, horizontal wind and geopotential above a height ramp. Moisture is not nudged unless `gq` > 0;
  by default there is no nudging inside the live boundary layer;
* needs a fixed time step and a grid held whole on the card. **Tile streaming and multi-GPU splits
  are refused**, because filtering slab by slab would change which wavelengths are kept;
* memory: the analysis fields are held on the GPU. At 6 km over our domain that is **9.38 GiB**, which
  takes the run to 36.3 GiB, over this machine's 29 GiB budget (section 2 of the plan);
* evidence in gpuwm's docs, one 5-day 9 km US case: daily rain RMSE against Stage IV fell from 20.6 to 14.9 mm and
  500 hPa height error from 7.6 to 5.0 m, but daily maximum and minimum temperature and dewpoint got slightly worse.
  It is a single case, not a general result.

### 1.4 Settings chosen for East Africa (templates `ea6/ea7_era5_nudged_weekly_template.toml`)

| Setting | Value | Meaning |
|---|---|---|
| `mode` | `"spectral"` | Large scales only |
| `cutoff_x`, `cutoff_y` | 3, 4 | Keep wavelengths longer than 3,672/3 = 1,224 km (x) and 4,632/4 = 1,158 km (y) |
| `relaxation_seconds` | 3600 | G = 2.8e-4 s^-1, WRF's usual 3e-4 range; 0.004 per 15 s step |
| `minimum_height_m`, `ramp_depth_m` | 1500, 1500 | No nudging below about 1.5 km above ground, ramping to full strength about 3 km |
| PBL / moisture | off / off | Boundary layer, convection and humidity stay WRF's own |
| `boundary_cells` | 5 | The lateral relaxation zone is left to the boundary scheme |

Over the Ethiopian Highlands (2-4 km) "above ground" matters: the ramp follows terrain, so the
highland boundary layer is not nudged either.

### 1.5 Why the recommended design on this card does not use it

Design A starts a new run from ERA5 every 2 days and keeps hours 12-60. Over 60 h the large scales
stay close to ERA5 without any nudging, and it fits the card (25.9 GiB with the setup in section 2).
Spectral nudging becomes necessary for long segments: weekly runs (designs B and C) or continuous runs.
Design A has its own trade-off: every 2 days the land state (soil moisture, soil temperature) is reset to
ERA5's instead of evolving freely in WRF.

---

## 2. Vertical levels: why WRF has no "50 hPa" and how pressure levels are made

### 2.1 What WRF stores

WRF does not compute on pressure levels. It uses **terrain-following hybrid eta levels**
(`eta_levels`, `hybrid_opt = 2`): level 1 follows the ground, and the levels flatten into constant pressure
toward the model top `p_top`. The history (`wrfout`) holds 3-D fields on these mass levels (T, QVAPOR, P, PB), on
staggered positions (U at x faces, V at y faces) or on level interfaces (W, PH, PHB). **Pressure-level fields only
appear after vertical interpolation in post-processing.**

`gpuwm ml-export` (and `export-grib2`) do that interpolation:

* U, V and W are moved to the mass points. Winds are rotated to earth-relative with SINALPHA/COSALPHA (on our Mercator grid the rotation is zero).
* Each field is interpolated **linearly in ln p** to each requested level.
* **Below ground** (a level whose pressure exceeds the surface pressure) the fill follows ERA5's rules:
  temperature and geopotential extrapolated with a standard lapse rate, winds held at the lowest model level.
  Over the Ethiopian and East African highlands (surface pressure about 650-800 hPa) **1000, 925 and often 850 and 700 hPa are below ground**.
  AIFS and ERA5 also carry extrapolated values there. In training, **mask below-ground points out of the loss**, or weight them low.
* **Above the model lid** a level cannot be produced. ml-export drops it and records it in the
  dataset attribute `levels_dropped_above_model_top`.

### 2.2 What that means for AIFS-ENS v2's levels

AIFS-ENS v2 has 14 pressure levels: 10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000 hPa.

| WRF setup | 1000-100 hPa | 50 hPa | 10 hPa |
|---|---|---|---|
| Earlier templates: `p_top` = 50 hPa, 49 levels | yes | at the lid, inside the damping layer (top 5 km), so not usable | impossible |
| **Updated design A template: `p_top` = 10 hPa, 56 levels** | yes | **yes**: about 20.5 km, below the damping layer (about 26-31 km) | at the lid, so not usable |

The design A template now uses `p_top = 1000 Pa` (ERA5 reaches 1 hPa, gpuwm's model-top check passes), 56 levels,
`ztop` 31 km. `gpuwm check`: **25.86 GiB of 29.0, 3.1 GiB spare**. Costs: about 14 % more run time than 49 levels.
Two points to check on the pilot:
* the eta ladder is gpuwm's resampled default, spread over a deeper column, so upper layers are thicker;
* the 5 km damping depth (`zdamp`) is WRF's usual choice for a 50 hPa top. With a 10 hPa top, 6-8 km is also common.

There is little fine-scale information to learn at 50 and 10 hPa anyway: stratospheric fields are smooth at 31 km.
The practical choice: **downscale 1000-100 hPa (and 50 hPa as a bonus), and pass 10 hPa (and 50 hPa if wanted)
through from AIFS unchanged.**

---

## 3. AIFS-ENS v2 output variables and where each one comes from in WRF

AIFS-ENS v2 (operational from 2026-05-12): N320 grid (about 31 km), disseminated at 0.25 deg, 6-hourly
steps to 15 days, 51 members. Counted from ECMWF's tables: **119 output fields** (91 prognostic + 28 diagnostic):

* pressure levels: z, t, u, v at 14 levels; q at 12 (100-1000 hPa) plus diagnostic q at 50 hPa; diagnostic w at 14 levels = 83;
* surface: 9 prognostic plus 10 wave fields;
* soil: 4;
* surface diagnostics: 13.

The 100 inputs add forcings (sdor, slor, lsm, z, insolation, lat/lon, time). The forcings are not outputs, and the downscaler
gets WRF's own 6 km versions of them.

How to read the "Route" column:
* **ml-export**: made directly by `gpuwm ml-export`, already in `run_segments.sh`;
* **extract**: computed from the kept native history by a small post-processing script, formula given here.
  This script is not written yet;
* **none**: WRF in this setup cannot provide it, so pass it through from AIFS.

### 3.1 Pressure-level fields (83)

| AIFS | Levels | WRF source | Route | Notes |
|---|---|---|---|---|
| z (geopotential) | 14 | PH + PHB at the level interfaces, averaged to mass levels, interpolated in ln p | ml-export `geopotential` | 10 hPa: none |
| t | 14 | T (perturbation theta) + P, PB, giving temperature | ml-export `temperature` | 10 hPa: none |
| u, v | 14 each | U, V moved to mass points, earth-relative | ml-export `u/v_component_of_wind` | 10 hPa: none |
| q | 12 + 50 hPa | QVAPOR / (1 + QVAPOR + condensate) | ml-export `specific_humidity` | Needs the condensate fields in the history to be exact (the AIFS selection keeps them) |
| w | 14 | Omega = -g rho w from W (Pa s^-1, as ECMWF's w, param 135) | ml-export `vertical_velocity` | 10 hPa: none. At 6 km, w is far noisier than at 31 km, so expect a large scale gap |

With `p_top` = 10 hPa: **78 of 83** are possible (all except z, t, u, v, w at 10 hPa).

### 3.2 Surface prognostic fields (19)

| AIFS | WRF source | Route | Notes |
|---|---|---|---|
| sp | PSFC | ml-export | Real downscaling signal: the 6 km terrain differs from the 31 km terrain by hundreds of metres over the highlands |
| msl | P, PB, T, QVAPOR, PH | ml-export (Shuell reduction, as wrf-python) | Not the IFS reduction: same over water, **a few hPa different over high ground** |
| 2t | T2 | ml-export | Strong terrain signal; the main target |
| 2d | Q2, PSFC | ml-export `2m_dewpoint_temperature` | |
| 10u, 10v | U10, V10, earth-relative | ml-export | |
| skt | TSK | ml-export `skin_temperature` | |
| sst | SST | extract | In design A it is ERA5's SST, held for 60 h, so it adds no information; pass through |
| tcw | Column integral of (QVAPOR + QCLOUD + QICE [+ QRAIN + QSNOW + QGRAUP]) dp/g | extract | ml-export makes only `tcwv` (vapour). Match ECMWF's definition of tcw (vapour + cloud liquid + cloud ice) before adding the precipitating species |
| mwp, mwd, cdww, swh, h1012, h1214, h1417, h1721, h2125, h2530 (waves) | none | none | No wave model in this setup; pass through |

### 3.3 Soil fields (4)

| AIFS | WRF source | Route | Notes |
|---|---|---|---|
| vsw layers 1, 2 | SMOIS on the Noah layers 0-10, 10-40, 40-100, 100-200 cm (DZS, ZS) | extract: depth-weighted remap to the IFS layers (ERA5's swvl1 = 0-7 cm, swvl2 = 7-28 cm; confirm AIFS's depths) | Noah and IFS soil hydrology differ, and design A resets soil to ERA5 every 2 days, so there is little to learn: pass through |
| sot layers 1, 2 | TSLB | extract (same remap) | Same: pass through |

### 3.4 Surface diagnostic fields (13)

| AIFS | WRF source | Route | Notes |
|---|---|---|---|
| tp | RAINC + RAINNC + RAINSH (accumulated mm) | ml-export `total_precipitation` (since the previous exported time) / `total_precipitation_6hr` | Check AIFS's accumulation convention: per 6-h step or since the start. The first kept frame has no earlier frame to difference against; export from 3 h before `keep_from` and drop that frame |
| cp | RAINC (KF convective rain) | extract | At 6 km with KF, the split between convective and grid-scale rain is a model choice and differs from the IFS split; train tp first |
| sf (snowfall) | SNOWNC (+ graupel if wanted) accumulated | extract | Rare: Kilimanjaro, Mount Kenya, Rwenzori, Simien |
| ssrd | ACSWDNB (accumulated downward shortwave at the surface, J m^-2), differenced | extract | Confirm ArWen writes ACSWDNB with this radiation suite (RTE-RRTMGP) on the pilot; SWDOWN (instantaneous) is the fallback |
| strd | ACLWDNB, differenced | extract | Same check; GLW is the fallback |
| tcc | CLDFRA columns, maximum-random overlap | extract | Overlap assumptions differ between models: expect a systematic offset |
| lcc, mcc, hcc | CLDFRA in the ECMWF layers: sigma = p/ps > 0.8, 0.45-0.8, < 0.45 | extract (`export-grib2` also has low/mid/high cloud, but check its layer definitions) | |
| rowe (runoff) | SFROFF + UDROFF (accumulated mm), giving m water equivalent | extract | Noah runoff is not IFS runoff, so treat it as indicative |
| fscov (snow cover) | SNOWC | extract | |
| 100u, 100v | U, V interpolated in height to 100 m AGL, earth-relative | ml-export | |

### 3.5 Count

| | Fields |
|---|---|
| AIFS-ENS v2 outputs | 119 |
| Made directly by `gpuwm ml-export` (with `p_top` = 10 hPa) | 78 pressure-level + sp, msl, 2t, 2d, 10u, 10v, skt, 100u, 100v = **87** |
| Derivable from the native history with the extraction script (tcw, sst, 4 soil, tp/cp/sf, ssrd, strd, tcc, lcc, mcc, hcc, rowe, fscov) | **17** |
| Not available from this WRF setup (10 wave fields; z, t, u, v, w at 10 hPa) | **15**, pass through from AIFS |

Being derivable does not mean being worth downscaling. Fine-scale information that a 6 km model adds over 31 km is
strong in 2t, 2d, sp, skt, 10u/10v, 100u/100v, tp/cp, low cloud, ssrd and the low-level (1000-700 hPa)
u, v, t, q. It is weak in upper-level z, t, u, v, and nil in sst and (with re-initialisation) soil. A practical first
target set: **2t, 2d, 10u, 10v, 100u, 100v, tp, sp, skt, msl, ssrd, plus u, v, t, q at 850 and 700 hPa**,
adding further fields once those work.

---

## 4. What the history must contain, and what changed in the templates

The `severe` preset used earlier does **not** keep SST, SMOIS, TSLB, SFROFF, UDROFF, ACSWDNB or ACLWDNB,
and the lean variant also dropped the condensates needed for tcw and for exact q. The design A template
(`ea6_era5_reinit_template.toml`) now has an explicit `[output] history_vars` list with everything in
section 3: the 3-D dynamics, QVAPOR, the condensates, CLDFRA, and the surface, radiation, runoff, snow and soil fields
(T, XLAT/XLONG and the other georeference fields are always added by gpuwm).

* Native history: **1.56 GiB per 3-hourly frame** (gpuwm estimate, before compression), **14.7 GiB per 60 h segment**.
  Deleted after export, once the extraction script exists. Until then `run_segments.sh` keeps each run (`KEEP_NATIVE=1`).
* `run_segments.sh` now calls `gpuwm ml-export ... --append --names era5 --levels 1000,...,50` into **one Zarr dataset**
  for all segments (finish with `gpuwm ml-export --out DIR --finalize`). Check on the pilot that `--append` across
  separate run folders, and the `--start/--end` format, work as expected.
* Still to write: the extraction script for the 17 fields in sections 3.2-3.4 marked "extract".

Sources:
* AIFS-ENS v2: https://huggingface.co/ecmwf/aifs-ens-2.0 and https://confluence.ecmwf.int/display/FCST/Implementation+of+AIFS+ENS+v2
* Spectral nudging: von Storch, Langenberg and Feser (2000), Mon. Wea. Rev. 128, 3664-3673; Miguez-Macho, Stenchikov and Robock (2004), J. Geophys. Res. 109, D13104
* gpuwm: `arwen/docs/public/NUDGING.md`, `arwen/docs/grib2-export.md`, `gpuwm/data/ml_export/variables.json`
