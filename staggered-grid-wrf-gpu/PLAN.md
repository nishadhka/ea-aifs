# East Africa WRF on the GPU with ArWen, IFS input, 10-day forecast: feasibility and test plan

Written 2026-11-24 from `arwen/` (gpuwm 3.0.5) and `woof/` (WOOF 1.1.7, which carries gpuwm 3.0.4).
Grid sizes, VRAM and disk figures come from gpuwm's own sizing code, run with
`pip install gpuwm==3.0.5`, the CPU-only package, in a scratch venv. Run times
are scaled from timings recorded on other cards, because nothing has been run
on this machine's GPU yet. Treat them as estimates; the first smoke test
replaces them with real numbers.

## 1. This machine

| Item | Value | What it means for the plan |
|---|---|---|
| GPU | 1 x NVIDIA RTX 5000 Ada (sm_89, 30 GiB usable), driver 580.159 (CUDA 13.0) | `all-cu12` or `all-cu13` both work. Size with `--vram-gib 30`, because `--card "RTX 5000 Ada"` is not a recorded model. |
| Host RAM | 220 GiB in total, but only about 52 GiB was free (other jobs) | Enough: the forecast process needs well under 10 GiB. |
| `/tank` (ZFS pool `tank`, holds `/tank/home`, `/tank/projects`) | **about 58 GiB free, shared by all datasets** | The binding limit. |
| `/home/ezra` | 1 TiB quota, **26 GiB free** | Too small for the 26 to 28 GiB geography that gpuwm installs under `~/.local/share/gpuwm` by default. |
| `/` (`/var/tmp`) | 407 GiB free on the OS RAID-1 | Can hold rebuildable data such as the geography. The 30-day cleanup rule for `/var/tmp` is commented out on this host. |

## 2. Can the point / 1500 km recipe cover East Africa?

Yes. Instead of `--point ... --point-extent-km 1500`, use `--polygon` with the box
lat -15..25, lon 20..53 (`ea.geojson`). The wizard then:

* picks a **Mercator** projection (|lat| < 25) centred at 5N, 36.5E;
* fits **308 x 388 x 49 levels at 12 km** (5.86 M cells). The grid covers
  15.8S to 25.2N and 19.8E to 53.2E;
* sets the **tropical time step of 30 s**. ArWen halves the 60 s step below 25 deg
  latitude because tropical convection made a measured 12 km Mercator run unstable at 60 s;
* uses a **6-hourly IFS boundary interval**. ECMWF open data is 3-hourly only to
  f144 and 6-hourly from f150 to f360, so a 240 h window has to take 6 h.

**A 3 km grid over the whole box is not possible on one card.** It would need
about 94 M cells and over 75 GiB of VRAM. A nest therefore covers a focus area:

| Layout | Cells | VRAM peak (gpuwm estimate) | Fits a 30 GiB card? |
|---|---|---|---|
| A. 12 km, whole region | 308x388 = 5.86 M | 8.4 GiB | Yes, with 20 GiB to spare |
| B. 12 km parent + 3 km nest over Kenya / Lake Victoria (5S-5N, 33-42E, 336x376) | 5.86 M + 6.19 M | 11.5 GiB | Yes, with 17 GiB to spare |
| C. 12 km parent + 3 km nest over the core IGAD region (5S-15N, 29-48E, 704x760) | 6.56 M + 26.2 M | 27.8 GiB | Only just (about 1 GiB spare). Not recommended. |

Nesting uses the same mechanism as `woof`/`gpuwm --ladder 12-3`, with one-way
nesting by default (`feedback = 0`; two-way nesting is experimental).

## 3. Input data (IFS from ECMWF open data, `--source ecmwf-open-data`, alias `ifs`)

| Source | Grid | Leads for 10 days | Download (gpuwm's measured object sizes) |
|---|---|---|---|
| `ecmwf-open-data` (recommended for the test) | 0.25 deg, about 28 km | f000..f240 every 6 h = 41 times, plus one GFS sea-ice record | **1.4 GiB** |
| `ecmwf-open-data-0p1` (IFS HRES 0.1 deg, cycles from 2026-10-20 12Z) | 0.1 deg, about 11 km | 41 times | **12.9 GiB** (keeps the raw objects and the composed files) |

The data is free and needs no credentials (CC-BY-4.0). gpuwm reads it from
data.ecmwf.int and the Google mirror, so a cycle a few days old, such as
2026-11-20 00Z, can still be downloaded. 0.25 deg is fine for a 12 km parent (a ratio of about 2.3). Try 0.1 deg later
if the 12 km details near the coast and the highlands matter.

Geography is downloaded once per computer: 2.6 GB download, **about 26 to 28 GiB
unpacked** (GMTED2010, MODIS land use, SoilGrids and others; `gpuwm fetch-geog --config` needs the same set).

Preparation output (the WPS step: cache, wrfinput, wrfbdy), from gpuwm's
measured bytes per cell: **about 7 GiB** for layout A and **about 8 GiB** for B.
gpuwm does not price preparation for this source itself, so this figure is the
least certain one here.

## 4. Output storage (history every 3 h, a checkpoint every 24 h with 1 kept)

The netCDF history is **always written**. The Icechunk writer is a separate Rust
process that reads each finished netCDF frame and writes a lossless, zstd-3
copy. Asking for `--output-format netcdf,icechunk` therefore stores the history **twice**.
The Icechunk size is my estimate, not a gpuwm figure: about the same size as
the compressed netCDF, which gpuwm prices at 0.45 of the raw size.

Size per history frame and for 81 frames (10 days every 3 h), by variable selection:

| `[output]` selection | Products renderable | 12 km frame | 12 km, 10 days | 3 km Kenya nest, 10 days |
|---|---|---|---|---|
| `full` (the default) | 162 | 0.64 GiB | 51.8 GiB (at 1 h: 154 GiB) | about 55 GiB |
| `severe` | about 160 | 0.48 GiB | 17.6 GiB | about 19 GiB |
| **`severe` minus hydrometeors (used in the configs here)** | about 160 (U, V, W, P, PH, QVAPOR, REFL, plus surface fields) | **0.29 GiB** | **10.4 GiB** | **11.0 GiB** |
| `minimal` (2-D surface fields only, plus T) | 30 | 0.07 GiB | 2.4 GiB | 2.6 GiB |

**What the wizard's defaults would cost:** hourly history, hourly checkpoints, all
of them kept, and every picture drawn come to **380 GiB** for layout A alone (checkpoints
alone are 311 GiB). That is far beyond this disk, so the configs here change the defaults.

### Disk needed for each test run (lean output)

| Item | A: 12 km, 10 days | B: 12 + 3 km Kenya, 10 days | Smoke test, 6 h |
|---|---|---|---|
| IFS download (0.25 deg) | 1.4 | 1.4 | 0.1 |
| Preparation (estimate) | about 7 | about 8 | about 1.5 |
| netCDF history | 10.4 | 21.4 | 0.4 |
| Icechunk copy (estimate) | about 10.4 | about 21.4 | about 0.4 |
| Checkpoints (1 kept; peak holds 2 sets) | 2.6 | 4.8 | 0 |
| Pictures (`--products all` / a few) | 15.3 / about 1 | 30.6 / about 2 | 0.5 |
| **Total (a few products)** | **about 33 GiB** | **about 59 GiB** | **about 3 GiB** |
| After cleanup (keep Icechunk only) | about 11 GiB | about 22 GiB | |

Layout A fits in `/tank` alongside the venv (about 5 GiB), **as long as the
geography is stored elsewhere**. Layout B does not fit in `/tank` together with the
netCDF and Icechunk copies. For B, either write the Icechunk store with
`--icechunk-store /var/tmp/...` and copy it back after the netCDF is deleted, or
drop the history to 6-hourly (halving those rows).

## 5. GPU time

Recorded timings used for the scaling:

* RTX 4090, Linux: 438x352x49, dt 60 s, Morrison + RTE-RRTMGP + YSU + Noah + KF
  (the same physics the East Africa configs use) took **0.147 s per simulated
  minute per million cells** (`arwen/docs/public/HARDWARE.md`).
* RTX 5090: 3 km CONUS 796x636x49, dt 15 s, took 3.91 s per simulated minute,
  about 39 ns per cell per step (`receipts/obsbattery/B4-SPEED-ANCHORS.json`).
* Halving the step from 60 s to 30 s on a tropical 12 km domain measured
  **+22 % wall time**, because radiation and cumulus run on wall-clock
  intervals (the wizard's own note).
* RTX 5000 Ada compared with the RTX 4090: 100 vs 128 SMs, 576 vs 1008 GB/s of memory
  bandwidth, so I assume **1.4 to 1.75 times slower** (1.6 as the central value).

| Run | Simulated | Central estimate | Range | Speed vs real time |
|---|---|---|---|---|
| Smoke test, A, 6 h | 6 h | **about 10 min** (plus about 5 min first-run kernel compilation) | 8 to 20 min | |
| A: 12 km, 10 days | 240 h | **about 7 h** | 6 to 12 h | about 35x |
| B: 12 km + 3 km Kenya (nest dt 7.5 s), 10 days | 240 h | **about 27 h** (parent 7 h + nest 20 h) | 22 to 40 h | about 9x |
| C: 12 km + 3 km IGAD nest, 10 days | 240 h | about 4 days | 3 to 5.5 days | not worth it here |

Fetching and preparation add roughly 10 to 30 minutes, mostly CPU decoding of
41 IFS times. Rendering and the Icechunk writer run alongside the forecast. A
24 h run of B (step 3 below) measures B's speed directly, so the 10-day
estimate can be corrected before committing a day or more of GPU time.

## 6. Test plan: one IFS start (2026-11-20 00Z), 10-day forecast

The configs are in this folder. Each passes `gpuwm check --vram-gib 30`, apart
from the missing geography, which is installed in step 0.

| File | What it runs |
|---|---|
| `ea12_smoke6h.toml` + `.namelist.wps` | Layout A, 6 h, no checkpoints |
| `ea12_10d.toml` + `.namelist.wps` | Layout A, 240 h, history every 3 h, a checkpoint every 24 h |
| `ea12_3km_kenya_10d.toml` + `.namelist.wps` | Layout B, 240 h, both domains with history every 3 h |
| `ea12_3km_kenya_24h.toml` + `.namelist.wps` | Layout B, 24 h trial to measure the nest cost |
| `ea.geojson`, `kenya.geojson` | The polygons used for sizing |

All three use `[output] formats = ["netcdf","icechunk"]` and the lean selection from section 4.

Steps (`run_test.sh` has the exact commands):

0. **Install** the venv on `/tank` and the geography on `/var/tmp/gpuwm/WPS_GEOG`
   (or on any other disk with 30 GiB free). Then run `gpuwm doctor`.
1. **Smoke test** (`ea12_smoke6h`, about 15 min). This checks the IFS fetch, the Mercator preparation
   over East Africa, GPU memory on the real card (`gpuwm check --alloc`),
   and the Icechunk writer. Record s per simulated minute from `progress.json`.
2. **Single-domain 10 days** (`ea12_10d`, about 7 h). Check that the run stays
   stable with KF cumulus at 30 s over the Ethiopian Highlands and the Congo basin, and
   check the Icechunk store with xarray.
3. **Nest, 24 h trial** (`ea12_3km_kenya_24h.toml`, about 3 h).
   This measures the real 3 km cost. Multiply by 10 before deciding on the full run.
4. **Nest, 10 days** (`ea12_3km_kenya_10d`, about 27 h), with the Icechunk store
   on `/var/tmp` or 6-hourly history, as section 4 explains.
5. **Clean up**: once each run's Icechunk store has its `final-*` tag, delete
   the run's `wrfout_*` netCDF and the `prepared/` folder to get back about 60 % of the space.

## 7. Risks and open points

* **Storage is the limit, not the GPU.** Keep `--keep-checkpoints 1` (the `go` default),
  history every 3 or 6 h, and a lean `[output]` selection. `gpuwm go` checks free disk before it writes.
* The Icechunk store currently **doubles** the history. Deleting the netCDF after the run is a manual step.
* Run times are scaled from other cards. The RTX 5000 Ada has only 576 GB/s of
  memory bandwidth, so the slow end of each range is realistic.
* Physics: the wizard's default suite (Morrison, RTE-RRTMGP, YSU, Noah, KF on the
  12 km grid, no cumulus scheme on the 3 km nest) was not chosen for East Africa.
  For a 10-day tropical run, consider the
  `sf_ocean_physics = 2` mixed-layer ocean that gpuwm suggests, and validate
  rainfall against CHIRPS/IMERG.
* For B and C, the CUDA 12 and CUDA 13 extras give different forecasts. Pick one and keep it.
* `woof` (WOOF 1.1.7) would work the same way (`woof domain`/`woof go`, same
  configs). Use either `recast-woof` or `gpuwm` in one environment, never both.

## 8. Addendum: 0.1 deg IFS, 3 km and 6 km over the whole region, multi-GPU

Sized with the gpuwm 3.0.5 wizard and `gpuwm check --vram-gib 30` on `--source ecmwf-open-data-0p1`.
Run times are estimates scaled as in section 5.

| Whole region | Grid | dt | GPU memory | 10-day GPU time on the RTX 5000 Ada | Disk, lean output, 3 h history (netCDF + Icechunk) |
|---|---|---|---|---|---|
| 12 km | 308x388x49 = 5.9 M cells | 30 s | 8.4 GiB | about 7 h (6-12) | about 33 GiB |
| **6 km** (`ea6_10d.toml`) | 612x772x49 = 23.2 M cells | 15 s | **23.0 GiB, held on the card** (6 GiB to spare) | **about 38 h (31-46)** | about 130 GiB (about 70 GiB with `minimal`) |
| 3 km | 1222x1540x49 = 92 M cells | 7.5 s | 80 GiB held on the card, or 21 GiB GPU + 27 GiB RAM streamed | 14-19 days streamed | 230-480 GiB |

* 6 km sits in the convective grey zone with KF switched on. The wizard flags this: read convective placement and intensity there as indicative.
* 6 km preparation is about 25 GiB (estimate) and the 0.1 deg download is 12.9 GiB, so a 6 km run belongs on `/var/tmp`, not `/tank`.
* Multi-GPU (`[devices] count = N`, `--devices N`) splits one grid into slabs on the cards of **one machine**.
  It is not a chain of separate computers, and Colab gives one GPU. Recorded timing: a 1797x1057x50 grid (95 M cells, the size of the 3 km East Africa grid),
  full HRRR physics, took 130 s per forecast hour on 4 x RTX PRO 6000 and 83.8 s on 8 x RTX 5090, using free-threaded Python 3.14t.
  Scaled to the 7.5 s tropical step, 3 km over East Africa for 10 days would take about 15-20 h on a rented 4 x RTX PRO 6000 node.

## 9. Addendum: 156 runs (weekly starts over 3 years), 6 km, 10 days each, for model training

Memory fit from `gpuwm check` on `ea6_10d.toml`. Speeds are scaled from the RTX 5000 Ada estimate (38 h per run) by memory bandwidth and compute, so they are estimates.
Prices are list prices found in November 2026 (Colab compute units at about $0.10 each; marketplace rental rates).

| GPU | How the 6 km grid runs | h per run | GPU-h for 156 runs | Cost for 156 runs |
|---|---|---|---|---|
| RTX 5000 Ada (this machine) | held on the card, 23 GiB | 38 (31-46) | 5,900 (about 8 months continuous) | electricity only: about 2,700 kWh |
| Colab T4 16 GB | streamed: 13 GiB GPU + 8 GiB host RAM | about 150 (115-210) | about 23,000 | about $2,800 in compute units; $9,800 on Colab Enterprise |
| Colab L4 24 GB | right at the limit (0.02 GiB spare), streams if short | about 115 (80-150) | about 18,000 | about $3,100 in compute units |
| Colab A100 40 GB | held on the card | about 24 (20-30) | about 3,700 | about $2,000 in compute units; $13,000 on Enterprise |
| Rented RTX PRO 6000 / RTX 5090 | held on the card | about 15 (13-17) | about 2,300 | $1,400-4,900 |
| Rented H100 80 GB | held on the card | about 11 (8-14) | about 1,700 | $3,600-7,500 |

Output for 156 runs, every 3 h, Icechunk only (netCDF deleted): `minimal` about 1.5 TiB, lean about 6.4 TiB, `full` about 14 TiB.
Input: 0.1 deg IFS exists only from 2026-10-20 12Z, and 0.25 deg open data only from 2024. A 3-year weekly reforecast
must use ERA5 (`--source era5`, every year available) or start in 2024 with 0.25 deg IFS.
Runs are independent of each other, so N rented GPUs finish N times sooner. On Colab, the 12-24 h session limit means resuming from checkpoints.

## 10. Addendum: the same 156 runs with Fortran WRF on a CPU cluster (MPI)

These are estimates. CPU cost per core: the repository's WRF v4.6.1 timing on 24 MPI ranks (14 s per simulated minute, 15 M cells,
dt 15 s) works out to about 5.6 microseconds per cell per step per core. Published CONUS 2.5 km results put modern
servers at about 3.5-8. The run is the same 6 km configuration (1.33e12 cell-steps per run).

| | Per run | 156 runs |
|---|---|---|
| CPU core-hours | about 2,000 (1,300-3,000) | about 320,000 (200k-460k) |
| Wall time on 256 cores (4 x 64-core nodes, about 85 % parallel efficiency) | about 9 h | about 60 days |

| Platform | Cost, 156 runs | Wall time |
|---|---|---|
| AWS hpc7a on demand ($7.20/h per 192 cores = $0.0375/core-h) | about $12,000-14,000 ($8k-19k) | days, if run in parallel |
| AWS hpc7a with a 1-year reservation (about $0.026/core-h) | about $8,500 | |
| Low-cost rented dedicated servers (about $0.006-0.01/core-h at full use) | about $2,000-4,000 | about 75 days on about 200 cores |
| Small owned cluster, 256 cores | about $700 of power, plus $40-60k to buy | about 60 days |
| GPU: this RTX 5000 Ada | about $500 of power (card already owned) | about 8 months |
| GPU: 10 rented RTX PRO 6000 | about $1,400-4,900 | about 10 days |

Equivalence (from the estimates above): one RTX 5000 Ada is worth about 50 cores (35-100); one RTX PRO 6000 or RTX 5090 about 130; one H100 about 180.
The repository's own same-domain comparison (RTX 5090 vs 24 WRF ranks, not backed by a published run record) suggests about 380 cores per RTX 5090,
so the GPU figures here may be pessimistic. A one-day timing of each on the real configuration would settle this.

## 11. Superseded for training: see `era5-6km/PLAN-ERA5-6KM.md`

For the downscaler training set, the 156 weekly 10-day IFS forecasts (sections 8-10) are replaced by ERA5-driven
runs whose kept windows tile 2023-2025: 6 km re-initialised every 2 days on this card, or 6 km weekly with spectral nudging on a 48 GB card.

## 12. Apple Mac M3 (16 GB) feasibility, and how the computation works

ArWen does **not** run on Apple Silicon. Its forecast engine is about 470,000 lines of CUDA (533 kernel files) for NVIDIA GPUs,
with an experimental AMD/HIP backend on Linux only. It has no CPU forecast path, and its native tools are packaged for Linux and Windows only.
A Metal port would be a major project, mainly because **Apple GPUs have no 64-bit floating point**, and 262 of the 533 kernel files use `double`.

If a port existed, a base M3 (about 3.5-4 TFLOPS, about 100 GB/s, about 10-11 GB usable by the GPU) would be roughly 6-20x slower than
the RTX 5000 Ada. Only the 12 km East Africa run (8.4 GiB) would fit: about 2-6 days per 10-day forecast, against about 7 h here.
The 6 km and Nairobi sub-km runs do not fit. On a Mac, use stock Fortran WRF on the CPU (12 km, 10 days: very roughly 2-4 days),
or use the Mac as a client to the Linux GPU machine.

The full explanation is in **`COMPUTE-EXPLAINED.md`**: the equations solved in every cell, the time stepping, why cost grows as dx^-3,
the per-cell memory that caps grid size on one card, how Fortran WRF splits the grid across cluster cores with MPI halo exchanges,
how ArWen runs the same numerics as about 1,200 GPU kernels per step on a grid held entirely on the card, and the Mac M3 details.

## 13. Measured on this machine (2026-12-09)

A 24 h IFS-driven run with a 12 km outer grid and a 6 km East Africa nest ran in 95 min on the RTX 5000 Ada
(1.58 GPU-h per simulated day, about 35 ns per cell per step), about 3.4x faster than the scaled estimates used throughout
this plan (100-145 ns). Details: `test-12km-6km/README.md`. If confirmed on longer runs, the GPU-hour and cost figures in
sections 2-12 drop by about 3x, and the GPU-vs-CPU-cluster advantage in section 10 grows by the same factor.
