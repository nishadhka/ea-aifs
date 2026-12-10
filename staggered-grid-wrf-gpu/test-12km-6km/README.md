# Test run: one IFS start, 12 km outer grid -> 6 km East Africa nest, on this machine (RTX 5000 Ada, 30 GiB)

Written 2026-12-09. Configs made by `gpuwm domain` (gpuwm 3.0.5). **Run on this machine on 2026-12-09/10** (smoke 6 h, 24 h and
10 days from the IFS 2026-12-08 00Z cycle): see "Measured results" below.

## Setup

| | d01 | d02 |
|---|---|---|
| Area | East Africa box (15S-25N, 20-53E) plus a 500 km buffer | the East Africa box (`../ea.geojson`) |
| Grid | 402 x 482 at 12 km (4,824 x 5,784 km), 49 levels, top 50 hPa | 612 x 772 at 6 km (3,672 x 4,632 km), nest ratio 2 |
| Time step | 30 s (tropical clock) | 15 s |
| Physics | Morrison, RTE-RRTMGP (every 12 min), YSU, Noah, Kain-Fritsch | same; KF switched on by hand (the wizard turns cumulus off on nests), matching the ERA5 6 km plan |
| Input | IFS open data 0.25 deg (`ecmwf-open-data`), boundaries every 3 h | from d01, every step (concurrent 1-way-in-memory nest) |
| History | hourly (10-day run: 3-hourly), AIFS-matched variable list (`[output] history_vars`) | same |

Both grids are resident on the card together: **25.95 GiB estimated peak, 3.05 GiB spare** (forecast phase; the IFS
decode phase is not priced for this source, so `gpuwm check --alloc` on the card is the real test).
An 800 km buffer on d01 (464 x 544) also fits, with about 1 GiB less to spare.

## Configs and expected cost (estimates made before the run; see the measured results)

| Config | Forecast | GPU time (estimate) | Output (history + one checkpoint) |
|---|---|---|---|
| `ea12-6_smoke6h` | 6 h | about 1.5 h | about 12 GiB |
| `ea12-6_24h` | 24 h | **about 5.4 h** (4.3-8.1): d01 about 1.1 h, d02 about 3.8 h, +10 % nesting | about 28 GiB |
| `ea12-6_10d` | 240 h | about 2.3 days (1.8-3.4) | about 77 GiB (3-hourly history 71 GiB + one checkpoint) |

Plus about 0.3-2 GiB of IFS download and a few GiB of preparation per run, and the one-time geography (about 28 GiB).
Use `--keep-checkpoints 1`: `gpuwm check` prices one checkpoint per history frame (149 GiB for 24 h) otherwise.

## How to run

`run.sh` is a step-by-step runbook: install the GPU build, fetch the geography to `/var/tmp/gpuwm`, write the cycle
date into the configs (`CYCLE=2026-12-08T00`), `gpuwm check --alloc`, then smoke 6 h, 24 h and optionally 10 days,
then `gpuwm ml-export` of AIFS-matched pressure levels. Pick a cycle from the last few days.

What to check after the smoke run: both domains write `wrfout_d01_*` and `wrfout_d02_*`; ms/step per domain in the log
(this replaces the scaled estimates); peak GPU memory against 25.95 GiB; T2, rain and 10 m wind look sensible over the
Ethiopian Highlands, Lake Victoria and the coast; no instability on the Rift escarpment.

## Why a concurrent nest, and the alternatives

* **Concurrent 12 -> 6 km (these configs)**: one run, d02 gets boundaries from d01 every step. Fits with 49 levels and a 50 hPa top.
* **Offline, two steps** (`gpuwm downscale`): run 12 km alone (8-10 GiB), then start a 6 km child from its saved history
  (`gpuwm downscale RUN --ratio 2 ...`, see `arwen/docs/public/DOWNSCALE.md`). Only one grid is on the card at a time,
  so the 6 km run can afford 56 levels and the 10 hPa top the AIFS 50 hPa level needs. Parent history must be frequent (hourly or better).
* **5.5 km** cannot nest in 12 km (the ratio must be a whole number). Use an 11 km parent (ratio 2) or a 16.5 km parent (ratio 3).
* **AIFS as the driver**: gpuwm also has an `aifs` source, so the same chain can later be driven by AIFS instead of IFS.

## Measured results (2026-12-09, RTX 5000 Ada, gpuwm 3.0.5, IFS 2026-12-08 00Z)

| | Smoke 6 h | 24 h |
|---|---|---|
| `gpuwm check --alloc` (on the card) | PASS 3/3 gates: forecast 24.85 GiB of a 27.35 GiB budget | same |
| GPU memory in use during the forecast | 26.0 GiB (includes 1.35 GiB held by another process) | same |
| Forecast wall time | about 24 min | **95 min** (hourly history on both grids) |
| Whole `gpuwm go` (fetch, prepare, forecast) | 27 min | 98 min |
| History written | 14 files, 5 GiB | 50 files, 18 GiB |
| Run folder incl. one checkpoint / prepared inputs | 13 GiB / 13 GiB | 26 GiB / 14 GiB |
| NaNs | none | none |

**Speed: about 1.58 GPU-hours per simulated day for 12 km + 6 km together** (16-17x faster than real time), against the
5.4 h estimated beforehand: about **3.4x faster than the scaled estimate**. That is about 35 ns per cell per step averaged over
both grids (1.6e11 cell-steps per simulated day), where the estimates assumed 100-145 ns. One 24 h December case only:
confirm on the 10-day run and in a convective season (MAM long rains) before re-basing budgets on it.

**10-day run (2026-12-10): confirmed.** 240 h forecast in 15.3 h (forecast 04:05-19:22 UTC; 15.4 h with fetch and preparation),
**1.53 GPU-h per simulated day**, steady over the whole run. `tools/check_wrf_io.py` PASS on both grids (81 three-hourly files each,
no gaps, no NaN/Inf, all values in range). Disk: run folder 65 GiB (history plus one checkpoint), prepared inputs 18 GiB, downloads 1.4 GiB, 104 GiB in total.

10-day rain on the 6 km grid: domain mean 41 mm, 49 % of cells above 1 mm. Nairobi 52 mm, Kampala 15 mm, Kigali 46 mm,
Dar es Salaam 230 mm, Addis Ababa and Khartoum dry (December dry season). **The maximum is suspicious:** about 1,100 mm over northern
Mozambique near Lake Malawi (15S 37E; 1,191 mm on the 12 km grid), with 1,770 land cells above 500 mm. Kain-Fritsch made 75 % of the 6 km
rain (85 % on 12 km). This looks like the known KF over-production in the convective grey zone. Compare with IMERG/CHIRPS for 8-18 Dec 2026,
and test Grell-Freitas or no cumulus on the 6 km grid, before using this physics for the training set.

Projected from these measurements: 6 km East Africa alone about 1.1 h per simulated day.

Sanity checks on the 24 h output (6 km grid): 24 h rain max 165 mm, 21 % of cells above 1 mm; vertical wind up to 12.6 m/s
(5.5 m/s on 12 km, so the nest resolves convective updrafts); T2 at 00Z: Nairobi 18.4 C, Addis Ababa 15.4 C, Kampala 20.8 C,
Dar es Salaam 28.2 C. Not yet compared with observations or IMERG.

Notes from running it:
* PyPI downloads from this machine ran at 24-45 KB/s. The GPU build was installed from a PyPI mirror with every wheel checked
  against PyPI's SHA-256 (`uv pip compile --generate-hashes` against pypi.org, then `uv pip install --require-hashes` from the mirror).
* IFS open data for this cycle came from `data.ecmwf.int` (about 0.3-0.9 MiB/s); it keeps only the last few days, so fetch soon after the cycle.
* `gpuwm go` re-prepared the 24 h inputs that a `--prepare-only` run with a different gpuwm install had made (the old copy
  was kept as `prep.superseded-*`, 14 GiB). Prepare and run with the same install.
* Outputs are in `/var/tmp/ea12-6/run-smoke6h` and `/var/tmp/ea12-6/run-24h` (not in the repository).
