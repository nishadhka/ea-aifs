# Run log — 20261126 (AIFS-ENS 2.0, tier B, 51 members)

**9/9 submitted and verified, one unattended chain, 5 h 49 m.** Week 4 (2026-12-21) is one of
the Monday weeks hit by **AI-WQ's corrected climatology error** (announced this week); the
quintile edges this cycle used were checked against the corrected files and are **identical** —
no resubmission needed. CRMA layer 3 for 20261008 was extracted before its stores were purged.

*Written 2026-11-28 from the cycle's logs. Fourth cycle with 51 members.*

---

## ⏱ End-to-end timing

| Step | What | Wall time | Output |
|------|------|-----------|--------|
| **0** | open-data pre-check | 11-26 12:18 | **RUNNABLE** — 9/9 sfc, 2/2 sol, 6/6 pl, 14/14 levels, 11/11 wave |
| — | CRMA layer 3 for 20261008 (never extracted) | 11-26, ~6 min | 268,200 evidence rows, 50 members → `/tank/projects/crma_layer3/20261008` |
| — | disk purge, 20261008 stores (`icechunk_o96`, `icechunk_n320_aiwq`, `input_states`) | 11-26 ~20:50 | free 50 GB → **294 GB**; MJO bands, CRMA layer 3, `nc_1p5deg`, weekly hindcast cache, `aiwq/`, TS/MJO files kept |
| **1a** | pkls, members 1–50 | 20:54 → 21:27, **33.2 min** (**39.0 s/member**) | 50/50 |
| **1b** | member 51, the control (HRES `oper`/`wave` 0 h) | 21:27 → 21:28, 39.9 s | 112/112 fields |
| — | control check (`check_control_pkl.py`) | 21:28 | **0 flagged** (2t 0.49, msl 0.43, z_500 0.39, swh 1.08 of the pf spread) |
| — | wait for ≥ 14 GB free GPU memory (new gate) | 21:28 | **no wait**: 30 192 MiB free |
| **2** | tier-B rollout | 11-26 21:28 → 11-27 02:13, **4 h 45 m** (mean 334 s/member) | **51 written, 0 skipped, 0 failed** |
| **3a** | regrid 432–792 h → 1.5° | 02:13 → 02:21, 8.6 m | **51/51**, 0 failed |
| — | AI-WQ climatologies, `ecbox` password | 02:21 → 02:24 | quintile edges + TS terciles, 2026-12-14 / 12-21, all from AI-WQ |
| **3b** | quintiles + validation gate | 02:24 → 02:26 | 6 arrays, validated |
| **TS** | tracker on the N320 sidecar | 02:26 → 02:31 | 7.7 tracks/member |
| **MJO** | VPM → RMM basis | 02:31 → 02:35 | bands preserved |
| **3c** | submit tas/mslp/pr | 02:35 → 02:40, **5 m** | **Successful: 6, Failed: 0** |
| **TS+MJO submit** | 3 files | 02:40 → 02:43 | **3/3** |
| **verify** | `check_submissions_paged.py` | 02:43 | **9/9 present** (93 files, 1 page) |

Stores: **O96** (`MKVGC8877ZES6EK45RC0`) **+ N320** (`J7A21KDCXYG6554QNYW0`), both tagged
`cycle-20261126_0000`, 51/51 members. Window closes 2026-11-29 23:59 UTC — **~2.9 days of
margin**.

**The GPU gate.** At launch the GPU was held by a CHIRPS cGAN job
(`forecast_chirps_run13c.py`, TensorFlow reserving ~28.7 of 30 GB). The chain gained a wait
before Step 2 (`>= 14 GB free`, checked every 2 min). That job had finished by 21:28, so the
gate passed at once. Keep the gate in later chains.

---

## ⚠ AI-WQ climatology error (announced 2026-11) — checked, no impact

AI-WQ reported that its seven-day aggregated climatology files were wrong for **25–31 December
2023** (January–July 2024 was missing when they were computed, so the seven-day windows reached
into August 2024). The 20-year quintile-bound files built from them were wrong for dates
**21 December – 4 January** in 2024, 2025 and 2026/27. For the Monday weeks that AI-WQ scores:
**22 and 29 December 2025, 21 and 28 December 2026, 4 January 2027**. Corrected files are on
ECBox; AI-WQ is rescoring DJF 2025 (inits 27 Nov – 11 Dec 2025).

**This cycle's week 4 is 2026-12-21, an affected week.** Check done 2026-11-28: the edges the
chain downloaded (11-27 02:23–02:24 UTC) were compared with the files AI-WQ serves now:

| file | identical to the corrected file |
|---|---|
| tas / mslp / pr `_20yrCLIM_..._quintiles_20261214.nc` | **yes**, max \|diff\| 0 |
| tas / mslp / pr `_20yrCLIM_..._quintiles_20261221.nc` | **yes**, max \|diff\| 0 |

So the 20261126 submission was built on the corrected edges; **nothing to resubmit**. No other
cycle used an affected week (20261029 → 20261119 verify on 16 Nov – 14 Dec), and no stale copy
of an affected date is cached on the box.

Not affected: TS terciles (IBTrACS), MJO, the bias-correction work (its ERA5 weekly truth comes
from ARCO via `era5_weekly.py`, not from AI-WQ's seven-day files).

**Next cycles that use affected weeks:** 20261203 (12-21, 12-28), 20261210 (12-28, 01-04),
20261217 (01-04). The chain downloads every climatology fresh into a temp dir each cycle, so
they get the corrected files; do not reuse an edge file from an older cycle folder.

---

## Commands (as run)

```bash
PY=/tank/projects/micromamba/envs/aifs-gpu/bin/python
BASE=/tank/projects/aifs-run/20261126_0000

cd run-pre50r1-dates && $PY check_open_data_inputs.py --date 20261126      # RUNNABLE

# CRMA layer 3 for 20261008 before its stores go
cd epistemic-reasoning-risk && $PY -u crma_layer3_extract.py \
    --store /tank/projects/aifs-run/20261008_0000/icechunk_o96 --cycle 20261008 \
    --crma-repo /home/ezra/crma --out /tank/projects/crma_layer3

# disk: purge the 20261008 stores (authorised 2026-11-26)
rm -rf /tank/projects/aifs-run/20261008_0000/{icechunk_o96,icechunk_n320_aiwq,input_states}

# the 20261119 chain with the dates changed, plus the GPU-memory gate before Step 2
sed -e 's/20261119/20261126/g' -e 's/M=1119/M=1126/' \
    -e 's/W1=20261207; W2=20261214/W1=20261214; W2=20261221/' \
    /tank/projects/chain_20261119.sh > /tank/projects/chain_20261126.sh
bash /tank/projects/chain_20261126.sh > /tank/projects/chain_20261126.log 2>&1
#   (steps as in run_commands_20261119.md: 51 members, control check, ecbox password,
#    climatologies via a temp dir, 3b + validation, TS, MJO, dry run, 3c, TS+MJO, 9/9)
```

Validation before 3c: 6 arrays `(2, 5, 121, 240)`, NaN 0, ⊂ [0,1], Σ = 1; weeks
2026-12-14 / 2026-12-21. Global mean P(Q5) for `2t` **0.386** (3b's unweighted grid mean;
0.423 → 0.412 → 0.422 → 0.407 → 0.386 since 20261029) and P(Q1) **0.238** (0.136 on
20261029): the warm shift keeps easing and the cold tail keeps growing.

---

## TS days

7.7 tracks per member. What went up (`--fill-rule bounds`):

| week | basin | bounds | mean | below | near | above | note |
|---|---|---|---|---|---|---|---|
| 2026-12-14 | ATL | 0 / 0 | 0.6 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **NWP** | 0 / 1 | 0.4 d | 0.00 | **0.75** | 0.25 | **off-table but scoreable** |
| | **SWIO** | 0 / 1 | 1.0 d | 0.00 | **0.71** | 0.29 | scored |
| | **SEIO** | 0 / 1 | 0.3 d | 0.00 | **0.82** | 0.18 | scored |
| 2026-12-21 | ATL | 0 / 0 | 0.8 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | NWP | 0 / 0 | 0.6 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **SWIO** | **0 / 2** | 1.8 d | 0.00 | **0.61** | 0.39 | scored |
| | **SEIO** | **0 / 2** | 0.6 d | 0.00 | **0.82** | 0.18 | scored |

Five scored columns. The southern Indian Ocean season is building: SWIO's week-4 mean of
1.8 d is its highest forecast mean this season (0.2–0.6 d in 20261029 → 20261119), and NWP's
bounds drop to 0/0 at 12-21.

## MJO

| lag | valid | modal category | P(inactive) |
|---|---|---|---|
| +7 | 2026-12-03 | 8 | 0.000 |
| +14 | 2026-12-10 | 8 | 0.000 |
| +21 | 2026-12-17 | 1 | 0.118 |
| +28 | 2026-12-24 | 1 | 0.196 |

Phase 8 → 1 as in 20261112/19, with P(inactive) high at +21/+28 again (20261119: 0.059 / 0.353).
The forecast's own per-field σ is **1.17–1.39×** the basis (1.21–1.39× on 20261119): still
over-amplified, `MJO_METHOD.md` §5 unchanged. Bands at
`/tank/projects/mjo_model_clim/bands_20261126.npz`.

---

## Server metadata for the nine

```
MJO_20261126_p1_Fahamu_fp16FahamuAIFSv2.nc        11,061 B   2026-11-27T02:42:59Z
TS_20261126_p1_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-11-27T02:41:27Z
TS_20261126_p2_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-11-27T02:42:13Z
mslp_20261126_p1_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-11-27T02:36:32Z
mslp_20261126_p2_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-11-27T02:37:19Z
pr_20261126_p1_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-11-27T02:38:07Z
pr_20261126_p2_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-11-27T02:38:56Z
tas_20261126_p1_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-11-27T02:39:43Z
tas_20261126_p2_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-11-27T02:40:38Z
```

---

## ⚠ Disk — the next cycle cannot run without a purge

**81 GB free** after this cycle, against ~260 GB for a 51-member cycle. The oldest full cycle
left is **20261015**: its CRMA layer 3 has never been extracted either — run
`crma_layer3_extract.py` on it, and confirm `/tank/projects/mjo_model_clim/bands_20261015.npz`,
before purging its stores.

---

## Related

- [`run_commands_20261119.md`](run_commands_20261119.md) — the one-chain layout this cycle reuses.
- [`run_commands_20261112.md`](run_commands_20261112.md) — the `ecbox` password lesson.
- [`fp16FahamuAIFSv2_20261126.txt`](fp16FahamuAIFSv2_20261126.txt) — the assembled logs of this cycle.
- [`ts-mjo/TS_STORM_DAYS.md`](ts-mjo/TS_STORM_DAYS.md), [`ts-mjo/MJO_METHOD.md`](ts-mjo/MJO_METHOD.md).
