# WRF (gpuwm / ArWen) inputs and outputs: what the runs read and write, ERA5 ARCO for 2019 onwards, and the scripts

Written 2026-12-10 from gpuwm 3.0.5's packaged field mappings (`gpuwm/authorities/rw-wps-*.mapping.json`), the test run's
fetch manifests and its wrfout files (`test-12km-6km/`, IFS 2026-12-08 00Z).

## 1. What WRF needs to start and to run

The atmosphere is interpolated from the driving model onto the WRF grid. WRF then needs the same fields at every boundary time
(every 3 or 6 h) for the lateral boundaries. Land, soil and sea state come from the driver at the start only, except
sea-surface temperature, which can be updated. The terrain, land use, soil type and vegetation come from the geography
(`WPS_GEOG`, 26 GiB, downloaded once), not from the driver.

| Group | Fields | Used for |
|---|---|---|
| 3-D on pressure levels | geopotential height, temperature, specific (or relative) humidity, u and v wind | initial state and every boundary time |
| Surface | surface pressure, terrain height of the driver (surface geopotential), 2 m temperature, 2 m humidity or dewpoint, 10 m u and v | vertical interpolation near the ground, start and boundaries |
| Land and sea | land-sea mask, skin temperature, sea-surface temperature, sea-ice fraction, snow water equivalent | start (SST and sea ice can be updated) |
| Soil | soil temperature and volumetric soil moisture in the driver's 4 layers (IFS/ERA5: 0-7, 7-28, 28-100, 100-289 cm), interpolated to Noah's 0-10, 10-40, 40-100, 100-200 cm | start (Noah land model) |

## 2. The current run: IFS open data (0.25 deg), what was actually read

From `gpuwm/authorities/rw-wps-ecmwf-open-data-oper-grib2.mapping.json` and the test run's downloads:

| WRF field | IFS parameter | Levels |
|---|---|---|
| geopotential_height | gh | 13 pressure levels: 1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50 hPa |
| air_temperature | t | same |
| specific_humidity | q | same |
| eastward_wind, northward_wind | u, v | same |
| surface_pressure | sp | surface |
| terrain_height | z (surface geopotential) / orography | surface |
| skin_temperature | skt | surface |
| air_temperature_2m, dewpoint_2m (gives 2 m humidity) | 2t, 2d | 2 m |
| eastward_wind_10m, northward_wind_10m | 10u, 10v | 10 m |
| land_fraction | lsm | surface |
| soil_temperature | sot / stl1-4 | 4 layers |
| volumetric_soil_moisture | vsw / swvl1-4 | 4 layers |
| sea_ice_fraction | **from GFS** (ICEC at the same cycle): IFS open data has sea-ice thickness only | surface |

* The analysis file (f000) contributed 86 GRIB2 records and each later lead 85. Leads came 3-hourly for the 24 h run and 6-hourly for the 10-day run.
* gpuwm derives pressure from the level coordinate and 2 m humidity from the dewpoint. Sea-surface temperature is the skin temperature over water.
* The model top of 50 hPa sits inside the IFS's highest level (the IFS top is 10 hPa).

## 3. ERA5 from the ARCO store on Google Cloud: usable for 2019 onwards

gpuwm's `era5` source with `--era5-provider arco` reads the public, keyless Analysis-Ready Cloud-Optimized ERA5 store:
`https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3` (`gpuwm/era5_arco.py`).

* **Coverage** (the store's own metadata, read 2026-12-10, last updated 2026-12-10 05:09 UTC):
  * final ERA5 from **1940-01-01 to 2026-08-31**;
  * preliminary ERA5T to **2026-12-04**.
  * So all of 2019-2026 is available up to about 6 days before today; the last weeks are ERA5T until ECMWF finalises them (about 2-3 months).
* **Fields read** (`rw-wps-era5-arco-netcdf-donor.mapping.json`):

| WRF field | ARCO variable | Levels |
|---|---|---|
| geopotential_height | geopotential | all 37 pressure levels (1000-1 hPa) |
| air_temperature | temperature | 37 |
| specific_humidity | specific_humidity | 37 |
| eastward / northward wind | u_component_of_wind, v_component_of_wind | 37 |
| surface_pressure | surface_pressure | surface |
| terrain_height | geopotential_at_surface | surface |
| skin_temperature | skin_temperature | surface |
| 2 m temperature and humidity | 2m_temperature, 2m_dewpoint_temperature | 2 m |
| 10 m wind | 10m_u_component_of_wind, 10m_v_component_of_wind | 10 m |
| land_fraction | land_sea_mask | surface |
| soil temperature (4 layers) | soil_temperature_level_1-4 | 0-7, 7-28, 28-100, 100-289 cm |
| soil moisture (4 layers) | volumetric_soil_water_layer_1-4 | same |
| sea_surface_temperature | sea_surface_temperature | surface |
| sea_ice_fraction | sea_ice_cover | surface (ERA5 has it, so no GFS donor is needed) |
| snow_water_equivalent | snow_depth (water equivalent) | surface |
| also read | mean_sea_level_pressure, lake temperature and ice fields | surface |

* **Hourly data.** ARCO is hourly, so boundaries and nudging analyses can be 1-, 3- or 6-hourly. The ERA5 designs in `era5-6km/` use 6-hourly.
* **37 levels.** ERA5 has all 37 levels up to 1 hPa, so the 10 hPa model top the AIFS 50 hPa level needs is well supported.
* **Transfer size.** The store is chunked as one global field per hour (a 3-D variable is about 85 MB per hour, a surface field about 2.3 MB),
  so each time step downloads about 0.5 GB of global data before gpuwm crops it. For a weekly 192 h segment at 6-hourly steps that is
  about 16 GB moved and about 2 GB kept. For the 418 weekly segments of 2019-2026, about 6.7 TB passes through, never stored at once.
* **Download speed.** This machine reads Google Cloud Storage at about 8.8 MB/s (measured), so about 30 min per weekly segment, which overlaps with the previous segment's GPU run.
  PyPI downloads from here are slow (24-45 KB/s), but GCS and Hugging Face are fast.
* **Licence.** ERA5 is under the Copernicus licence (free, attribution required); IFS open data is CC-BY-4.0.
* The Copernicus CDS route (`--era5-provider cds`, your own key) gives the same fields as GRIB and suits single months; for 2019-2026, ARCO is simpler.

## 4. What the runs write (wrfout)

Each history time is one netCDF file per domain (`wrfout_d01_*` 12 km, `wrfout_d02_*` 6 km), with 55 variables chosen by the
`[output] history_vars` list in the configs (the AIFS-matched selection, see `era5-6km/AIFS-WRF-VARIABLES.md`):

| Group | Variables |
|---|---|
| 3-D state (49 levels) | U, V, W, T (perturbation potential temperature), PH + PHB (geopotential), P + PB (pressure), QVAPOR, QCLOUD, QRAIN, QICE, QSNOW, QGRAUP, CLDFRA |
| Surface state | PSFC, T2, Q2, U10, V10, TSK, SST, SEAICE, PBLH, HFX, LH |
| Precipitation and snow (accumulated from the start) | RAINC (cumulus), RAINNC (resolved), SNOWNC, SNOW, SNOWH, SNOWC |
| Radiation | SWDOWN, GLW (instantaneous), ACSWDNB, ACLWDNB (accumulated downward at the surface) |
| Hydrology | SFROFF, UDROFF (accumulated surface and subsurface runoff) |
| Soil (4 layers) | TSLB, SMOIS, SH2O |
| Grid and static | XLAT, XLONG, HGT, LANDMASK, LU_INDEX, SINALPHA, COSALPHA, MUB, ZNU, ZNW, P_TOP, Times, XTIME, ITIMESTEP |

* Sizes (hourly, measured): 12 km d01 (402 x 482) about 225 MB per file; 6 km d02 (612 x 772) about 530 MB per file.
* ZS and DZS (soil layer depths) are in the configs' list but gpuwm does not write them. They are fixed: Noah's layers are 0-10, 10-40, 40-100 and 100-200 cm (centres 0.05, 0.25, 0.7, 1.5 m).
* Pressure-level fields for AIFS-style training come from `gpuwm ml-export` (see `test-12km-6km/run.sh` step 6 and `era5-6km/run_segments.sh`).

## 5. Scripts in this folder (what is committed)

| Script | What it does |
|---|---|
| `test-12km-6km/run.sh` | Runbook for the IFS 12 km + 6 km test: install, geography, set the cycle, `gpuwm check --alloc`, smoke 6 h, 24 h, 10 days, `ml-export`, and the input/output checks |
| `run_test.sh` | Runbook for the earlier East Africa 12 km / Kenya 3 km tests |
| `era5-6km/make_segments.py` | Writes per-segment ERA5 configs (2-day re-initialised, or weekly Monday with `--monday`, any period) |
| `era5-6km/run_segments.sh` | Runs the segments one after another: `gpuwm go`, `gpuwm ml-export --append` into one Zarr, clean-up |
| **`tools/check_wrf_io.py`** | **Checks inputs and outputs** (below) |

`gpuwm go` itself does the WRF initialisation: it fetches the driver, builds the static fields from `WPS_GEOG`, interpolates
the driver onto the grids (gpuwm's equivalent of WPS `metgrid` and WRF `real.exe`), then runs the forecast. No separate WPS or real.exe step is needed.

### `tools/check_wrf_io.py`

```bash
. /tank/home/run-wrf-gpu/.venv-gpuwm/bin/activate
python tools/check_wrf_io.py inputs  /var/tmp/ea12-6/run-24h/downloads           # IFS GRIB2 (or a folder holding ERA5 era5-combined.nc)
python tools/check_wrf_io.py outputs /var/tmp/ea12-6/run-24h --config /var/tmp/ea12-6/ea12-6_24h.toml --every 3
```

* **inputs, IFS.**
  * Every lead in `fetch-manifest.json` is present, with the manifest's size and SHA-256.
  * Each GRIB2 file holds z, t, q, u and v on the 13 pressure levels, plus sp, skt, 2t, 2d, 10u and lsm, with soil fields in the analysis.
  * The GFS sea-ice donor holds sea-ice concentration.
  * It reads GRIB2 headers directly, so it needs no eccodes.
* **inputs, ERA5.** `era5-combined.nc` holds every variable gpuwm's ERA5 mapping reads, has 37 pressure levels, and has no NaN in the atmosphere.
* **outputs.**
  * One file per history time with no gaps, and every `history_vars` entry present.
  * No NaN or Inf, and plausible ranges for T2, PSFC, U10/V10, TSK, W, QVAPOR and SMOIS.
  * Accumulated rain never decreases.
  * A summary of the last time step, and T2 and rain at eight East African cities.
* Exits 0 on pass and 1 on any failure, so it can follow each segment in `run_segments.sh`.

Tested 2026-12-10 on the test run:
* inputs of the 24 h run (9 leads) and the 10-day run (41 leads): PASS;
* outputs of the 24 h run (both domains, 25 files each): PASS.

The ERA5 branch has not yet been run on a real `era5-combined.nc`; the pilot will exercise it.
