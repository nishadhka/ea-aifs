# Test run: one IFS start, 12 km outer grid -> 6 km East Africa nest, on this machine (RTX 5000 Ada, 30 GiB)

Written 2026-12-09. Configs made by `gpuwm domain` (gpuwm 3.0.5) and passed by `gpuwm check --vram-gib 30 --free-gib 29.5`
apart from the geography, which is not downloaded yet. Run times are scaled from timings on other cards; **not yet run here.**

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

## Configs and expected cost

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
