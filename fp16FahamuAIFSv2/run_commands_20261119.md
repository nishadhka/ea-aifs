# Run log — 20261119 (AIFS-ENS 2.0, tier B, 51 members)

**9/9 submitted and verified, in one unattended chain, 5 h 48 m from start to the last check.**
The first cycle to apply every lesson of 20261105/1112 from the start: the `ecbox` password for
all AI-WQ calls, downloads via a temp dir, TS and MJO inside the chain, and nothing heavy on
the CPU during Step 2. It worked first time: Step 2 back to 4 h 46 m, 3c in 5 minutes.

*Written 2026-11-21 from the cycle's logs. Third cycle with 51 members (see 20261105).*

---

## ⏱ End-to-end timing

| Step | What | Wall time | Output |
|------|------|-----------|--------|
| — | disk purge, 20261001 stores (`icechunk_o96`, `icechunk_n320_aiwq`, `input_states`) | 11-20 06:5x | free 34.6 GB → **280 GB**; MJO bands, CRMA layer 3, `nc_1p5deg`, weekly hindcast cache, `aiwq/`, TS/MJO files confirmed kept first |
| **0** | open-data pre-check | 11-20, seconds | **RUNNABLE** — 9/9 sfc, 2/2 sol, 6/6 pl, 14/14 levels, 11/11 wave |
| **1a** | pkls, members 1–50 | 06:56 → 07:26, **30.3 min** (**35.7 s/member**) | 50/50 |
| **1b** | member 51, the control (HRES `oper`/`wave` 0 h) | 07:26 → 07:27, 37.4 s | 112/112 fields |
| — | control check (`check_control_pkl.py`) | 07:27 | **0 flagged** (2t 0.49, msl 0.39, z_500 0.33, swh 1.06 of the pf spread) |
| **2** | tier-B rollout | 07:27 → 12:13, **4 h 46 m** (mean 336 s/member) | **51 written, 0 skipped, 0 failed** |
| **3a** | regrid 432–792 h → 1.5° | 12:13 → 12:22, 8.7 m | **51/51**, 0 failed |
| — | AI-WQ climatologies, `ecbox` password | 12:22 → 12:25 | quintile edges (tas/mslp/pr) **and TS terciles**, 2026-12-07 / 12-14, **all from AI-WQ** (the local fallback was not needed) |
| **3b** | quintiles + validation gate | 12:25 → 12:26 | 6 arrays, validated |
| **TS** | tracker on the N320 sidecar | 12:26 → 12:32, 6 m | 7.9 tracks/member |
| **MJO** | VPM → RMM basis | 12:32 → 12:36, 4 m | bands preserved |
| **3c** | submit tas/mslp/pr | 12:36 → 12:41, **5 m** | **Successful: 6, Failed: 0**, all "within competition time window" |
| **TS+MJO submit** | 3 files | 12:41 → 12:44 | **3/3** |
| **verify** | `check_submissions_paged.py` | 12:44 | **9/9 present** (95 files, 1 page) |

Stores: **O96** (`36YMCK4YWZFTN27923H0`) **+ N320** (`NBTKEPEAKQ5BE2D25GT0`), both tagged
`cycle-20261119_0000`, 51/51 members. Window closes 2026-11-22 23:59 UTC — **~2.5 days of
margin**.

The chain ran as one harness-tracked background job (`/tank/projects/chain_20261119.sh`, log
`/tank/projects/chain_20261119.log`).

---

## What the chain does differently (from the 20261105 and 20261112 lessons)

| Lesson | Where it came from | In this chain |
|---|---|---|
| The cycle does not end at 3b | 20261105 missed TS and MJO | TS terciles → `ts_days.py` → `vpm_index.py` → dry run → 3c → TS+MJO submit → **must reach 9/9** |
| AI-WQ uses the `ecbox` password | 20261112 lost ~44 h: 3b read the old FTP `AIWQ_PASSWORD` | `AIWQ_PASSWORD` exported as the `ecbox` value from `.env` for every child, never printed |
| A failed retrieve leaves a 0-byte target | 20261112 | every AI-WQ file downloaded to a temp dir, size-checked, then moved |
| TS terciles can come from AI-WQ's own builder | 20261112 (verified identical on 20261123) | fallback to `TS_processing.compute_20yr_TStercile_climatology` if the download fails |
| Parallel CPU work slows Step 2 | 20261112: 6 h 24 m with jobs alongside | nothing else run on the box: **4 h 46 m** |

---

## Commands (as run)

```bash
PY=/tank/projects/micromamba/envs/aifs-gpu/bin/python
BASE=/tank/projects/aifs-run/20261119_0000

# disk: purge the 20261001 stores (authorised 2026-11-20); products confirmed kept first
rm -rf /tank/projects/aifs-run/20261001_0000/{icechunk_o96,icechunk_n320_aiwq,input_states}

cd run-pre50r1-dates && $PY check_open_data_inputs.py --date 20261119      # RUNNABLE

bash /tank/projects/chain_20261119.sh > /tank/projects/chain_20261119.log 2>&1
#   export AIWQ_PASSWORD=<ecbox value from .env>
#   s3_grib_pkl ... --date 20261119_0000 --members 1-50 --source gcs --skip-existing
#   s3_grib_pkl ... --members 51 --control-member 51 --source gcs --skip-existing
#   check_control_pkl.py $BASE/input_states 51
#   run_local_icechunk_v2.py --members 1-51 --n-members 51 --lead-time 792 --grid o96 \
#       --store $BASE/icechunk_o96 --native-store $BASE/icechunk_n320_aiwq \
#       --native-vars msl,tp,2t,10u,10v,t_200,t_300,t_500,u_850,v_850 \
#       --native-write-hours 432-792 --commit-every 1 --float-size f4 --skip-existing
#   aifs_n320_grib_1p5defg_nc_cli.py --members 1-51 ...                 (3a)
#   retrieve_20yr_quantile_clim(d, v) for d in 20261207, 20261214 and v in tas, mslp, pr, TS
#   ensemble_quintile_analysis_cli.py --date 20261119 --v2 ...          (3b) + validation
#   ts-mjo/ts_days.py --store $BASE/icechunk_n320_aiwq --tag cycle-20261119_0000 \
#       --init 20261119 --aiwq-tercile-dir $BASE/ts_terciles \
#       --out $BASE/ts_days_probs_20261119_tracked.nc
#   ts-mjo/vpm_index.py --store $BASE/icechunk_o96 --init 20261119 \
#       --clim /tank/projects/era5_vpm_clim/vpm_clim_1991_2020.npz \
#       --eofs /tank/projects/era5_vpm_clim/rmm_basis.npz \
#       --dump-bands /tank/projects/mjo_model_clim/bands_20261119.npz \
#       --out $BASE/mjo_probs_20261119.nc
#   submit_ts_mjo_cli.py --date 20261119 --fill-rule bounds ... --dry-run
#   ../shared/forecast_submission_cli.py --date 20261119 --v2 --output-dir $BASE/aiwq   (3c)
#   submit_ts_mjo_cli.py --date 20261119 --fill-rule bounds \
#       --ts-nc $BASE/ts_days_probs_20261119_tracked.nc --tercile-dir $BASE/ts_terciles \
#       --mjo-nc $BASE/mjo_probs_20261119.nc
#   check_submissions_paged.py --date 20261119
```

Validation before 3c: 6 arrays `(2, 5, 121, 240)`, NaN 0, ⊂ [0,1], Σ = 1; weeks
2026-12-07 / 2026-12-14. Global mean P(Q5) for `2t` **0.407** (3b's own unweighted grid mean;
20261029 0.423, 20261105 0.412, 20261112 0.422). P(Q1) for `2t` rose to 0.189 (0.136 on
20261029): more cold-tail probability than in the October cycles.

---

## TS days — six scored columns, the most yet

7.9 tracks per member. What went up (`--fill-rule bounds`):

| week | basin | bounds | mean | below | near | above | note |
|---|---|---|---|---|---|---|---|
| 2026-12-07 | ATL | 0 / 0 | 1.0 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **NWP** | 0 / 1 | 0.9 d | 0.00 | **0.71** | 0.29 | **off-table but scoreable** |
| | **SWIO** | 0 / 1 | 0.5 d | 0.00 | **0.82** | 0.18 | scored |
| | **SEIO** | 0 / 1 | 0.0 d | 0.00 | **0.98** | 0.02 | scored |
| 2026-12-14 | ATL | 0 / 0 | 0.8 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **NWP** | 0 / 1 | 0.6 d | 0.00 | **0.76** | 0.24 | **off-table but scoreable** |
| | **SWIO** | 0 / 1 | 0.5 d | 0.00 | **0.84** | 0.16 | scored |
| | **SEIO** | 0 / 1 | 0.5 d | 0.00 | **0.78** | 0.22 | scored |

Six scored columns (20261112: four; October: two or three). Every scored basin-week leans
**near**, i.e. 1–2 storm days at most; the bounds 0/1 make "near" the only non-zero-count
category below "above".

## MJO — the forecast turns inactive at +28

| lag | valid | modal category | P(inactive) |
|---|---|---|---|
| +7 | 2026-11-26 | 8 | 0.000 |
| +14 | 2026-12-03 | 8 | 0.000 |
| +21 | 2026-12-10 | 1 | 0.059 |
| +28 | 2026-12-17 | **0 (inactive)** | **0.353** |

**The first forecast whose modal category at +28 is inactive**, among all cycles with an MJO
file on disk (20260903 → 20261119). Before this, P(inactive) at +28 never exceeded 0.235
(20261105, unsubmitted) and was ≤ 0.08 in every submitted cycle except 20261112 (0.098).
Modal sequences since September were made of phases 7, 8 and 1 only. The forecast's own
per-field σ is **1.21–1.39×** the basis (1.26–1.43× on 20261112, 1.39–1.56× on 20261029): the
over-amplification is shrinking cycle by cycle, but `MJO_METHOD.md` §5 is unchanged.

Bands at `/tank/projects/mjo_model_clim/bands_20261119.npz`.

---

## Server metadata for the nine

```
MJO_20261119_p1_Fahamu_fp16FahamuAIFSv2.nc        11,061 B   2026-11-20T12:44:16Z
TS_20261119_p1_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-11-20T12:42:40Z
TS_20261119_p2_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-11-20T12:43:28Z
mslp_20261119_p1_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-11-20T12:37:44Z
mslp_20261119_p2_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-11-20T12:38:33Z
pr_20261119_p1_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-11-20T12:39:21Z
pr_20261119_p2_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-11-20T12:40:12Z
tas_20261119_p1_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-11-20T12:41:02Z
tas_20261119_p2_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-11-20T12:41:50Z
```

---

## ⚠ Disk — the next cycle cannot run without a purge

**66 GB free** after this cycle, against ~260 GB for a 51-member cycle. The oldest full cycle
left is **20261008**; confirm its MJO bands (`/tank/projects/mjo_model_clim/bands_20261008.npz`)
and CRMA layer 3 before purging its stores. The study plan (§3.1) wanted 20260917 → 20261029
kept for RQ1; 0917, 0924 and 1001 have now been purged (their IFS pkls can be refetched from
open data and the runs redone, ~5 h each).

---

## Related

- [`run_commands_20261112.md`](run_commands_20261112.md) — the password lesson and the 3-part chain.
- [`run_commands_20261105.md`](run_commands_20261105.md) — the first 51-member cycle and the missed TS/MJO.
- [`fp16FahamuAIFSv2_20261119.txt`](fp16FahamuAIFSv2_20261119.txt) — the assembled logs of this cycle.
- [`ts-mjo/TS_STORM_DAYS.md`](ts-mjo/TS_STORM_DAYS.md), [`ts-mjo/MJO_METHOD.md`](ts-mjo/MJO_METHOD.md).
