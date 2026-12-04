# Greater Nairobi at sub-kilometre resolution from IFS: sizing for one RTX 5000 Ada (30 GiB)

Written 2026-11-25. Memory and disk figures come from gpuwm 3.0.5's own wizard and `gpuwm check`
(`--vram-gib 30 --free-gib 29.5`, CPU-only install). Run times are estimates scaled from timings on other cards
(about 143 ns per cell per step at 12 km, 104 at 3 km and 110 at sub-km on this card, plus 10 % for nesting;
the range is 0.8x-1.5x). Nothing here has run on the GPU yet.

"Greater Nairobi" here is the box 1.9S-0.75S, 36.4E-37.5E (`greater-nairobi.geojson`, about 122 x 128 km): Nairobi City,
Kiambu, northern Kajiado and Machakos, and southern Murang'a, including the Ngong Hills and the Rift escarpment.

## 1. The two ladders

| | Ladder 1: IFS 0.25 deg (about 25 km) | Ladder 2: IFS 0.1 deg (about 10 km) |
|---|---|---|
| Source | `ecmwf-open-data` (from 2024) | `ecmwf-open-data-0p1` (cycles from 2026-10-20 12Z) |
| d01 | 12 km over all East Africa, 308x388 (5.9 M cells), dt 30 s | **3 km** around Nairobi, 380x380 (1,140 km square, 7.1 M cells), dt 7.5 s. The input-to-grid ratio is about 3.3, so no 12 km step is needed |
| d02 | 3 km over Kenya / Lake Victoria (5S-5N, 33-42E), 336x376 (6.2 M cells), dt 7.5 s | sub-km over Greater Nairobi |
| d03 | sub-km over Greater Nairobi | |
| Sub-km step | 750 m, dt 1.875 s (ratio 4) | 750 m (ratio 4), 600 m (ratio 5) or 500 m (ratio 6); dt 1.875, 1.5 or 1.25 s |
| Physics (wizard default) | Morrison, RTE-RRTMGP, YSU, Noah; KF on 12 km only | Thompson, RTE-RRTMGP, MYNN, RUC land, no cumulus |
| Boundary interval | 6 h (3 h only to f144) | 3 h to f144, then 6 h |

The time step is 2.5 s per km, gpuwm's tropical setting (half the usual), which is what makes sub-km runs expensive.

## 2. Greater Nairobi: memory, time and storage

| Setup | Sub-km grid | GPU memory peak | GPU time per simulated day | 48 h forecast | 10-day forecast |
|---|---|---|---|---|---|
| L1: 12 / 3 / 0.75 km | 168x168 (126 km), 1.4 M cells | 12.4 GiB | about 5.1 h | **about 10 h** (8-15) | about 2.1 days |
| L2: 3 / 0.75 km | 168x176 (126x132 km), 1.4 M cells | 13.7 GiB | about 5.4 h | **about 11 h** (9-16) | about 2.2 days |
| L2: 3 / 0.6 km | 210x220 (126x132 km), 2.3 M cells | 14.1 GiB | about 7.5 h | **about 15 h** (12-23) | about 3.1 days |
| L2: 3 / 0.5 km | 252x264 (126x132 km), 3.3 M cells | 14.4 GiB | about 10.7 h | **about 21 h** (17-32) | about 4.5 days |

Where the time goes (L1): d01 12 km about 0.7 h per simulated day, d02 3 km about 2.1 h, d03 750 m about 1.9 h.
In L2 the 3 km parent costs about 2.8 h per simulated day: a heavier physics suite, and 7.1 M cells. Ladder 1's 12 km
parent is nearly free. Its 3 km Kenya nest could be cut to about 600 km around Nairobi to save about 1.3 h per day.

**Storage** (netCDF history, lean variable selection, compressed as gpuwm prices it; sub-km about 0.022 GiB per million cells per frame):

| Setup | Output |
|---|---|
| L1, 10 days: d01 and d02 every 3 h, d03 hourly | d01 10.4 + d02 11.0 + d03 7.3 = **about 29 GiB**, plus 5 GiB checkpoints |
| L2, 48 h: d01 hourly, sub-km every 15 min (wizard default) | d01 7.0 + d02 5.7 = **about 13 GiB**, plus 3.7 GiB checkpoints |
| IFS 0.1 deg download for 48 h (17 times, gpuwm figure) | 5.4 GiB |
| IFS 0.25 deg download for 10 days | 1.4 GiB |
| Pictures (`--products all`) | 30-60 GiB, so choose a few products |
| Extra sub-km geography: Copernicus GLO-30 terrain (automatic at 1 km or finer), and at 600 m or finer the 100 m CGLC-MODIS-LCZ land cover file (2.28 GB) | about 3 GB |

## 3. How large can the sub-km Nairobi domain be?

The parents stay as in section 1. The sub-km nest is grown until the forecast no longer fits the 29 GiB budget:

| Setup | Largest sub-km nest that fits | Memory | 48 h forecast | 10-day forecast |
|---|---|---|---|---|
| L1: 12 / 3 / **0.75 km** | about **640x640 (480 km square)**. 568x568 (426 km) checked at 21.6 GiB; 704x704 (528 km) is at the limit (28.75 GiB, 0.25 GiB spare); 800x800 does not fit | 21.6-28.8 GiB | 426 km: **about 55 h** (44-82) | 426 km: about 11.5 days |
| L2: 3 / **0.75 km** | **568x576 (426x432 km)**; 704x712 does not fit (32.2 GiB) | 24.2 GiB | about 56 h (45-84) | about 11.6 days |
| L2: 3 / **0.6 km** | about **460x470 (276x282 km)** checked (19.1 GiB); about 600x610 (360 km) is near the limit; 630x640 does not fit | 19.1 GiB | 276 km: about 42 h | about 9 days |
| L2: 3 / **0.5 km** | **456x468 (228x234 km)** checked (19.0 GiB); about 560 cells (280 km) near the limit; 648x660 does not fit (28.8 GiB) | 19.0 GiB | 228 km: about 55 h (44-82) | about 11.4 days |

Intermediate sizes for 750 m (both ladders behave alike):

| Sub-km nest at 750 m | Covers | Memory (L1) | 48 h forecast |
|---|---|---|---|
| 168 (126 km) | Greater Nairobi | 12.4 GiB | about 10 h |
| 304 (228 km) | plus Thika, Machakos, Magadi, Naivasha | 13.1 GiB | about 20 h |
| 432 (324 km) | plus the central highlands to Mount Kenya's south flank, and the Amboseli plain | 16.0 GiB | about 34 h |
| 568 (426 km) | plus Mount Kenya, Nakuru, the Aberdares, and Kilimanjaro's north slopes | 21.6 GiB | about 55 h |

**Memory is not the limit; time is.** The card holds a 750 m nest about 450 km across, but beyond about 230 km a 48 h
forecast takes longer than a day of GPU time. For a daily cycle on this one card, the practical sub-km size is:
* **Greater Nairobi (126 km) at 750 m or 600 m, 48 h forecast: 10-15 h per day.** This leaves room for the daily 12 km 10-day
  East Africa run (about 7 h) on the same card.
* About 230 km at 750 m, 48 h: about 20 h. A daily cycle is possible only if nothing else runs.
* A 10-day forecast at sub-km is a case-study tool here (2-12 days of GPU time per forecast), not a daily product.

Ways to stretch it:
* run the sub-km nest only for days 1-2, using the 12 km/3 km run for the rest (gpuwm can start a child offline from saved parent history:
  `gpuwm downscale`, `docs/public/DOWNSCALE.md`);
* write sub-km history hourly instead of every 15 minutes (4x less disk);
* rent a bigger card for the large nests (an RTX PRO 6000 is about 2.5x faster and has 96 GB).

## 4. Science points for sub-km runs over Nairobi

* **Turbulence grey zone.** Below about 1 km a boundary-layer scheme (YSU, MYNN) and the resolved eddies overlap. gpuwm flags
  this on every sub-km config. The options:
  * keep the PBL scheme and treat boundary-layer detail as indicative (fine for rain, wind, temperature);
  * Shin-Hong (`bl_pbl_physics = 11`), scale-aware; gpuwm ships it at 750 m as a "not blessed" option (`GRAYZONE-NEST.md`);
  * go to LES (`km_opt = 2` or `3`, `bl_pbl_physics = 0`, `mix_isotropic = 1`), only sensible at about 250 m or finer.
* **Terrain.** Sub-km domains automatically get Copernicus GLO-30 (30 m) terrain. The Ngong Hills and the Rift escarpment are steep,
  so watch the pilot for slope-related noise.
* **Land use and the city.** At 750 m the land use stays MODIS 30 s (about 1 km), which shows Nairobi as a few 1 km squares.
  **At 600 m or finer, gpuwm switches to the 100 m CGLC-MODIS-LCZ land cover, with urban local-climate-zone classes.** This is the main reason to prefer 600 m over 750 m.
  Urban canopy physics (`sf_urban_physics = 1`, SLUCM) works with Noah or Noah-MP, but not with RUC, which the L2 wizard suite uses.
  For an urban-focused run, switch L2's land model to Noah or Noah-MP and turn SLUCM on.
* **Cumulus.** No cumulus scheme at 3 km and finer (all the configs here). On ladder 1 the 12 km KF parent is in the grey zone, as noted before.
* **Input resolution.** IFS 0.1 deg lets the 3 km parent start directly from the global model (ladder 2), with one nest step fewer
  than ladder 1 and better initial terrain-forced detail. Ladder 1 keeps the whole of East Africa in the run, so a large-scale context comes for free.

## 5. Files (this folder)

| File | What |
|---|---|
| `s1_ifs025_12-3-0p75km_greater-nairobi.toml` + `.namelist.wps` | L1, 3 domains, 240 h, d03 hourly history |
| `s1_ifs025_12-3-0p75km_426km.toml` + `.namelist.wps` | L1 with a 426 km 750 m nest |
| `s2_ifs01_3-0p75km_greater-nairobi.toml` + `.namelist.wps` | L2, 3 km / 750 m, 48 h |
| `s2_ifs01_3-0p6km_greater-nairobi.toml` + `.namelist.wps` | L2, 3 km / 600 m, 48 h (100 m land cover) |
| `s2_ifs01_3-0p5km_greater-nairobi.toml` + `.namelist.wps` | L2, 3 km / 500 m, 48 h |
| `s2_ifs01_3-0p75km_426km.toml` + `.namelist.wps` | L2 with a 426 km 750 m nest, 48 h |
| `greater-nairobi.geojson` | The Greater Nairobi box |

Each config passes `gpuwm check` for a 30 GiB card apart from the geography, which is not downloaded yet. Before running:
set the cycle date ([experiment] `start_time` and [fetch] `cycle` together), and choose the products and history intervals.
For L2, the sub-km nest writes every 15 minutes by default. The L2 48 h configs carry the lean variable selection; the L1 configs
inherit the earlier 10-day setup (lean selection, history every 3 h on d01/d02).
