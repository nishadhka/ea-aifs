# 12 km all-Africa outer grid with 6 km nests: GPU memory, the 2019-2026 weekly plan, Colab Pro+ vs 48 GB machines, and reusing the 12 km run

Written 2026-12-10. Memory figures come from `gpuwm domain` / `gpuwm check` (gpuwm 3.0.5, declared card sizes; the configs in
this folder). Run times use the speed **measured on the RTX 5000 Ada** in `../test-12km-6km/` (about 35 ns per grid cell per
time step: 1.58 GPU-h per simulated day for 12 km + 6 km East Africa over 24 h, and 1.61 over the first 37 h of the 10-day run).
Other cards are scaled by assumed speed factors (below), which have **not** been measured. Colab rates are community
measurements; Google does not publish them. Treat every cost as a planning range.

## 1. The grids

| Grid | Points | Extent | Time step |
|---|---|---|---|
| 12 km all Africa (box 35S-38N, 18W-52E plus 300 km) | 718 x 804 x 49 levels (28.3 M cells) | 8,616 x 9,648 km, Mercator centred 1.5N 17E: about 38.6S-40.9N, 21.8W-55.8E | 30 s |
| 6 km East Africa nest (as in the test run) | 612 x 772 x 49 (23.2 M cells) | 3,672 x 4,632 km: about 15.7S-25.1N, 19.9-53.1E; parent start i 386, j 241 | 15 s |
| For comparison: the tested 12 km outer grid | 402 x 482 x 49 (9.5 M cells) | 20.6S-29.6N, 14.8-58.2E | 30 s |

## 2. GPU memory (forecast peak, gpuwm estimate)

| Setup | Peak | Card class that holds it |
|---|---|---|
| Tested: 12 km East Africa + margin, 6 km EA nest | 25.4 GiB (24.9 measured with `--alloc`) | 30-32 GB |
| 12 km all Africa | 27.3-28.5 GiB (32.2 with 56 levels / 10 hPa top) | 32 GB; 48 GB with 56 levels |
| 12 km all Africa + 6 km EA nest | **35.8 GiB** (about 41 with 56 levels, scaled) | **48 GB** (L40S, RTX 6000 Ada, A6000) |
| 12 km all Africa, **spectrally nudged** (weekly design) | **43.6 GiB** | **48 GB** (about 3 GiB spare) |
| 12 km all Africa nudged + 6 km EA nest | **52.9 GiB** | **80-96 GB** (A100 80 GB, H100, RTX PRO 6000) |
| 6 km EA alone (a child started from stored 12 km output) | about 24 GiB | 30-40 GB (this machine, A100 40 GB) |
| 12 km all Africa + 6 km nest over all Africa | 87 GiB | 96 GB |
| 6 km all Africa, one grid | 101 GiB | 141 GB+ (H200, B200) or 2 x 80 GB in one machine |

The nest adds less than its own size because the grids share working buffers. Spectral nudging adds about 15-17 GiB on the Africa grid.
Nudging is on the 12 km grid only; the 6 km nest follows it through its boundaries. Spectral nudging cannot be split across
GPUs or streamed (gpuwm refuses), so a nudged grid must fit on one card.

## 3. The 2019-2026 weekly plan on the Africa grid

Same calendar as `../era5-6km/PLAN-ERA5-6KM.md` section 9: **418 segments**, each starting Sunday 00Z, 192 h (24 h spin-up + 7 kept days,
Monday to Monday), 2018-12-31 to 2027-01-01: **3,344 simulated days**. ERA5 drives the 12 km Africa grid, spectrally nudged
(cutoff 7 x 8 waves across the domain, about 1,200 km). Two ways to get the 6 km East Africa fields:

| | Strategy 1: one run, nest inside | Strategy 2: two steps |
|---|---|---|
| How | 12 km Africa nudged with the 6 km EA nest running at the same time | Step A: 12 km Africa nudged alone, history stored. Step B: 6 km child runs from the stored 12 km history (`gpuwm downscale`) |
| Memory | 52.9 GiB: 80-96 GB card | A: 43.6 GiB (48 GB card); B: about 24 GiB (30-40 GB card) |
| GPU-h (RTX 5000 Ada equivalent) | **7,170** (2.14 h per simulated day) | A: **2,830** (0.85 h/day) + B: **3,830** per EA-size child (1.30 h/day, 2,923 kept days run continuously) |
| Boundaries for the 6 km grid | from the 12 km grid every step | from stored 12 km history (3-hourly or hourly) |
| Other regions later | rerun everything | rerun only step B for the new region (section 5) |

For East Africa alone the two strategies cost about the same. Strategy 2 costs less as soon as a second region is wanted, but it needs the 12 km archive (section 5).

### 3.1 Cost by provider

Assumed speed versus the RTX 5000 Ada (not measured): L40S / RTX 6000 Ada 1.5x; A100 40 GB 2.0x; A100 80 GB 2.5x;
RTX PRO 6000 (Colab "G4") 2.5x; H100 3.5x. Rental list prices: L40S $0.8-1.5/h, RTX PRO 6000 $0.6-2.1/h, A100 80 GB $1.2-1.8/h, H100 $2-3/h.

**Strategy 1 (7,170 GPU-h, needs 80-96 GB):**

| Provider | Card hours | Cost | Wall time |
|---|---|---|---|
| Colab Pro+, A100 80 GB (6.8-8.9 CU/h) | 2,870 | 19,400-25,500 CU = **$1,600-2,500** | 1 session at a time: about 4 months of continuous sessions |
| Colab Pro+, G4 RTX PRO 6000 96 GB (8.9-10 CU/h) | 2,870 | 25,500-28,800 CU = $2,100-2,900 | same |
| Colab Pro+, H100 (about 18 CU/h) | 2,050 | about 37,000 CU = $3,100-3,700 | about 3 months |
| Rented RTX PRO 6000 | 2,870 | $1,700-6,000 | 12 days on 10 cards |
| Rented A100 80 GB | 2,870 | $3,400-5,200 | 12 days on 10 cards |
| Rented H100 | 2,050 | $4,100-6,100 | 9 days on 10 cards |
| This machine (RTX 5000 Ada, 30 GB) | | does not fit | |

**Strategy 2, step A (2,830 GPU-h, needs 48 GB):**

| Provider | Card hours | Cost | Wall time |
|---|---|---|---|
| Colab Pro+, A100 80 GB | 1,130 | 7,700-10,100 CU = **$640-1,000** | about 7 weeks of continuous sessions |
| Colab Pro+, G4 | 1,130 | 10,100-11,400 CU = $840-1,140 | same |
| Rented L40S / RTX 6000 Ada 48 GB | 1,890 | $1,500-2,800 | 8 days on 10 cards |
| Rented RTX PRO 6000 | 1,130 | $680-2,400 | 5 days on 10 cards |
| Own 48 GB card (RTX 6000 Ada, about $7k; or RTX PRO 6000 96 GB, about $8.5k) | 1,890 / 1,130 | card + about $200-300 electricity | 2.6 / 1.6 months |

**Strategy 2, step B, one 6 km East Africa child (3,830 GPU-h, about 24 GiB):**

| Provider | Card hours | Cost | Wall time |
|---|---|---|---|
| **This machine (RTX 5000 Ada)** | 3,830 | electricity only (about $150-250) | **about 5.2 months** |
| Colab Pro+, A100 40 GB (5.3-7 CU/h) | 1,910 | 10,100-13,400 CU = $850-1,340 | about 2.7 months of sessions |
| Rented RTX PRO 6000 | 1,530 | $920-3,200 | 6 days on 10 cards |

### 3.2 What the $50/month Colab Pro+ subscription buys

* **600 compute units a month** for $49.99 (units expire after 90 days). Extra units: $9.99 per 100 (about $0.10/CU; about $0.083/CU inside Pro+).
* 600 CU is about 70-90 hours of A100 80 GB, about 60-67 hours of G4, or about 33 hours of H100.
* In weekly segments (A100 80 GB): **Strategy 1** uses about 48-61 CU per segment (about 6.9 h), so 600 CU covers **10-12 segments a month**:
  418 segments would take **35-42 months** of subscription alone. **Step A** uses about 19-24 CU per segment (about 2.7 h), so 600 CU covers
  25-31 segments a month: **14-17 months**. Step B on an A100 40 GB is about 24-32 CU per weekly segment.
* So the subscription alone is too slow for the 8-year archive. Either top up with paid units (Strategy 1 about $1.6-2.5k in total,
  step A about $0.6-1.0k), or use it for pilots and single-region work.

Colab practicalities:
* Pro+ sessions last at most **24 h** and stop when idle. Every segment above fits in one session (the longest, Strategy 1 on an A100 80 GB, takes about 7 h).
* The VM disk is temporary. Each session must restore gpuwm and the 26 GiB geography (keep a copy on Drive or in a bucket) and copy its output out before ending.
* One Strategy-1 segment writes about 45 GB of 12 km history (3-hourly) plus the 6 km output. That needs a bucket, not Drive.
* Users have reported higher unit rates since late October 2026 and requests landing on a slower GPU or none since about 20 November.
  Colab gives no guaranteed capacity; a rented or owned card does.
* H100 and G4 are for Pro+ subscribers only.

### 3.3 Recommendation

* **Pilot on Colab Pro+** (one month, 600 CU): the April 2023 pilot weeks on an A100 80 GB with Strategy 1, about 10 segments.
  This measures the real speed on A100 or G4 and replaces the assumed speed factors.
* **For the archive**, use Strategy 2:
  * **Step A** on a rented or owned 48 GB card, about $0.7-2.8k.
  * **Step B (East Africa)** on this machine, about 5 months, or on rented cards in about a week.
  * Every further region costs only its own step B (section 5).
* If no 12 km archive will be kept, use Strategy 1 on 80-96 GB cards: on Colab with paid units ($1.6-2.5k) or rented ($1.7-6k).

## 4. Can the 12 km Africa run be stored and reused for other 6 km regions?

Yes. This is what `gpuwm downscale` does (WRF's ndown):
* It reads stored parent history (`wrfout_d01_*`) and builds a child grid anywhere inside it, at a whole-number ratio (2 for 6 km).
* The child builds its own terrain and land use, and blends and rebalances the parent's state onto them.
* It then runs with boundaries from the stored parent frames: `gpuwm downscale RUN --child-config CHILD.toml --ratio 2 --i-parent-start I --j-parent-start J ...`,
  or `--point LAT,LON --child-size NX,NY`.
* The 12 km run is done once. Each new 6 km region costs only its own cells.

What has to be stored:
* **Frequency.** The parent history must be frequent enough to drive the child's boundaries. gpuwm advises 15 min, and hourly is the usual ndown practice.
  3-hourly (the same as IFS boundaries) is acceptable with `--max-boundary-interval-seconds 10800`, but is a compromise for 6 km convection near the edges.
* **Size.** One 12 km Africa frame with the AIFS-matched variable list is about **0.67 GB** compressed (scaled from the measured 0.225 GB for the
  402 x 482 test grid). For the 2,923 kept days:

| Interval | Archive | Disk / storage |
|---|---|---|
| 1-hourly | about 47 TB | not practical |
| **3-hourly** | **about 16 TB** (about 8 TB with mantissa bit-rounding) | a 16-20 TB disk (about $300-450), or a bucket: about $320/month standard, $20-60/month cold or archive classes plus retrieval fees |
| 6-hourly | about 8 TB | too coarse for 6 km boundaries; for AIFS-style training targets only |

The archive holds every region's boundaries, so it is shared by all the children below.

## 5. GPU cost of a further 6 km region from the stored 12 km run

The cost of a child is set by its number of cells: **about 0.056 GPU-h per simulated day per million cells** (6 km, 49 levels, 15 s step,
RTX 5000 Ada measured speed). Over 2019-2026 (2,923 days, continuous child run):

| 6 km child region | Grid | Memory | GPU-h (RTX 5000 Ada) | This machine | Colab A100 40 GB | Rented RTX PRO 6000 |
|---|---|---|---|---|---|---|
| East Africa (3,670 x 4,630 km) | 612 x 772 | about 24 GiB | 3,830 | 5.2 months | 10-13k CU, $850-1,340 | $920-3,200 |
| West Africa / Sahel (about 4,000 x 2,500 km) | 667 x 417 | about 15 GiB | 2,250 | 3.1 months | 6-8k CU, $500-790 | $540-1,900 |
| A 1,500 km square (e.g. Lake Victoria basin, Ethiopian Highlands) | 250 x 250 | about 5 GiB | 510 | 3 weeks | 1.3-1.8k CU, $110-180 | $120-430 |
| Southern Africa (about 3,000 x 2,500 km) | 500 x 417 | about 12 GiB | 1,690 | 2.3 months | 4.5-6k CU, $370-590 | $410-1,420 |

Compared with rerunning the whole chain for each region (Strategy 1: 7,170 GPU-h), a stored archive saves about 2,800 GPU-h
(the 12 km Africa run) on every region after the first, and lets the 6 km runs use smaller, cheaper cards: an East Africa child fits this
machine; regions under about 2,500 km square fit a 16-24 GB card such as Colab's L4 (about 1.5-1.9 CU/h).

## 6. Open points

* The speed factors for other cards are assumptions. A one-month Colab Pro+ pilot measures A100 and G4.
* Nudging only the 12 km grid leaves the inside of a large 6 km child (East Africa is 3,700 km across) free to drift during a week.
  The pilot should check this against ERA5. If it matters, nudge the child too: about +9 GiB, and a downscaled child can use the 12 km run as its target.
* A 3-hourly parent archive is a compromise for driving 6 km boundaries. Test hourly against 3-hourly on the pilot weeks.
* The archive size is scaled from the test grid's frame size; `gpuwm check` prices it exactly once the ERA5 config is written.
* gpuwm's preparation memory for the ERA5 route is not priced. Measure it with `gpuwm check --alloc` on the target card.

## 7. Files

| File | What |
|---|---|
| `africa.geojson` | The Africa box (35S-38N, 18W-52E) |
| `africa12_10d.toml` + `.namelist.wps` | 12 km all Africa, IFS-driven, 10 days (sizing and a possible test) |
| `africa12_ea6_10d.toml` + `.namelist.wps` | The same with the 6 km East Africa nest (hand-placed d02 block) |
| `africa12_nudged_sizing.toml`, `africa12_ea6_nudged_sizing.toml` | Sizing only: the above with a `[nudging]` table, to price spectral nudging |

Sources for Colab: [Fastero, Colab compute units (2026)](https://fastero.com/blog/colab-compute-units),
[Fastero, Colab GPU guide (2026)](https://fastero.com/blog/google-colab-gpu),
[Sulat, Google AI Ultra Colab units (2026-11-22)](https://news.sulat.com/2026/11/22/google-ai-ultra-colab-credits/),
[McCormick, Colab GPUs features and pricing](http://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/).
