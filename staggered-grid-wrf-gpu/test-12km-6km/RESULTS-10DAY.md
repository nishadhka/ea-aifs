# 10-day WRF (ArWen) run, 12 km + 6 km East Africa, IFS 2026-12-08 00Z: results, and the 4 km plan

Run 2026-12-10 on the RTX 5000 Ada (gpuwm 3.0.5). **Deterministic**: driven by the single IFS HRES forecast (`oper` stream, 0.25 deg), not an ensemble member.
Figures from `tools/check_wrf_io.py` (PASS) and `tools/rain_summary.py` (land points only; regions are rough lat/lon boxes, not borders).
**Not yet compared with observations** (IMERG, CHIRPS, stations): read the numbers as the model's forecast, not as truth.

## 1. Run facts
* 240 h forecast in 15.3 h: **1.53 GPU-h per simulated day**. 81 three-hourly files per grid, no gaps, no NaN/Inf, all values in range.
* Output: 55 variables per file (see `../INPUT-OUTPUT-VARIABLES.md`); 104 GiB in total, including prepared inputs.

## 2. Rainfall (10-day totals, 6 km grid; 12 km in brackets)

Daily land-mean rain rises through the run: 1.6, 1.8, 2.4, 3.6, 4.3, 3.6, 4.8, 6.0, 5.8, 4.9 mm/day (12 km: 2.2 to 5.7).
Land mean 38.7 mm (41.9), maximum 1,099 mm (1,191). Kain-Fritsch cumulus produced 75 % of the 6 km rain (85 % on 12 km).

| Region (land) | Mean mm | 95th pct mm | Max mm (at) | Area > 1 mm | Cumulus share |
|---|---|---|---|---|---|
| Kenya | 15.8 (19.1) | 73 | 244 (2.6S 34.6E, near Lake Victoria) | 69 % | 82 % |
| Uganda | 7.4 (8.9) | 39 | 185 | 41 % | 90 % |
| Rwanda-Burundi | 84.0 (91.0) | 225 | 454 | 100 % | 86 % |
| Tanzania | 93.5 (94.8) | 233 | 582 (11.5S 35.0E, south) | 99 % | 73 % |
| Lake Victoria basin | 30.7 (41.8) | 97 | 259 | 93 % | 81 % |
| Eastern DRC | 77.7 (94.5) | 238 | 809 | 83 % | 76 % |
| **N Mozambique-Malawi** | **246.7** (265.1) | **623** | **1,099 (15.0S 37.0E)** | 100 % | 62 % |
| Ethiopia | 0.9 (1.0) | 5 | 80 | 18 % | 60 % |
| Somalia | 1.9 (2.8) | 11 | 53 | 27 % | 76 % |
| South Sudan | 0.3 (0.4) | 1 | 80 | 5 % | 92 % |
| Sudan | 0.2 (0.1) | 0 | 51 | 2 % | 6 % |

Points (10-day total, 6 km): Nairobi 52 mm, Kigali 46, Kampala 15, Kisumu 2, Dar es Salaam 230, Mogadishu 42, Addis Ababa 0, Khartoum 0.

What it shows:
* **The seasonal pattern is right:**
  * In December the rain belt lies south of the equator: Tanzania, Rwanda-Burundi, eastern DRC and northern Mozambique are wet.
  * Ethiopia, Sudan and South Sudan are dry.
  * Kenya is at the tail of the short rains (16 mm on average).
* **The 6 km grid is drier than the 12 km grid almost everywhere (by 5-25 %), and less of its rain comes from cumulus.**
  * The nest resolves part of the convection itself.
  * Its largest totals still come from KF.
* **Northern Mozambique and Malawi look too wet.**
  * 247 mm on average, 623 mm at the 95th percentile, and 1,099 mm at the peak in 10 days.
  * Even for the wet season, this is likely over-production by KF in the 4-10 km convective grey zone.
  * It is the first thing to verify against IMERG.
* **Lake Victoria** has 31 mm on average but only 2 mm at Kisumu. The nocturnal lake storms that usually dominate the basin's rain are weak in this run.
* **2 m temperature** averages 22.8 C over land (6 km) and 21.6 C (12 km); **10 m wind** averages 4.0 m/s on both grids.

Next checks:
1. IMERG Early/Late for 8-18 Dec 2026, regridded to both grids.
2. The same run with Grell-Freitas, or with no cumulus on the 6 km grid.
3. The 4 km run below, which has no cumulus at all.

## 3. Plan: 12 km all Africa with a 4 km East Africa nest (same IFS cycle, same method)

| | 6 km run (done) | 4 km plan |
|---|---|---|
| d01 (12 km) | East Africa + 500 km, 402 x 482 | **all Africa** (35S-38N, 18W-52E), 652 x 738 |
| Nest | 6 km, 612 x 772, 15.7S-25.1N, 19.9-53.1E | **4 km, 810 x 1,473, 26S-25.2N, 22-51E** (adds Zambia, Malawi, Mozambique and Madagascar) |
| Nest cells / time step | 23.2 M / 15 s | 58.5 M / 10 s, convection-permitting (no cumulus) |
| Work per simulated day | 1.6e11 cell-steps | 5.7e11 cell-steps (3.6x) |
| GPU memory, kept on the card | 25 GiB | **59.6 GiB**: an 80 GB card (A100 80 GB, H100) or a 96 GB RTX PRO 6000 |
| On this 30 GB card | resident | tile streaming only: 27.1 GiB estimated, but `gpuwm check --alloc` **fails by about 1.3 GiB** on the real card |
| 10-day time | 15.3 h measured | **about 55 h** on a big card at this card's speed (about 22 h on an RTX PRO 6000, est.); streamed on this card gpuwm estimates **77-288 h** |
| History (3-hourly) | 65 GiB | about 155 GiB, plus about 60 GiB of preparation and checkpoint |

Config: `../test-africa12-ea4km/africa12_ea4_10d.toml` (tiles on). To run it on this card the grid must shrink by about 5 %. Options:
* move the nest's north edge to about 20N (drops northern Sudan and the Red Sea coast);
* use 45 levels instead of 49;
* or run it on an 80-96 GB card (rented or Colab G4 / A100 80 GB), where it runs resident and is fastest.
