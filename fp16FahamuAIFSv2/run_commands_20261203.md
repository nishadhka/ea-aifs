# Run log — 20261203 (AIFS-ENS 2.0, tier B, 51 members)

**9/9 submitted and verified, one unattended chain, 5 h 51 m.** Both scored weeks (2026-12-21
and 12-28) are weeks affected by AI-WQ's climatology error; the chain downloaded every edge file
fresh on 2026-12-04, after the correction. CRMA layer 3 for 20261015 was extracted before its
stores were purged.

*Written 2026-12-05 from the cycle's logs. Fifth cycle with 51 members.*

---

## ⏱ End-to-end timing

| Step | What | Wall time | Output |
|------|------|-----------|--------|
| **0** | open-data pre-check | 12-04 11:32 | **RUNNABLE** — 9/9 sfc, 2/2 sol, 6/6 pl, 14/14 levels, 11/11 wave |
| — | CRMA layer 3 for 20261015 (never extracted) | 12-04, ~6 min | 268,200 evidence rows, 50 members → `/tank/projects/crma_layer3/20261015` |
| — | disk purge, 20261015 stores (`icechunk_o96`, `icechunk_n320_aiwq`, `input_states`) | 12-04 12:0x | free 77 GB → **324 GB**; MJO bands, CRMA layer 3, `nc_1p5deg`, weekly hindcast cache, `aiwq/`, TS/MJO files kept |
| **1a** | pkls, members 1–50 | 12:02 → 12:35, **33.1 min** (**39.0 s/member**) | 50/50 |
| **1b** | member 51, the control (HRES `oper`/`wave` 0 h) | 12:35 → 12:36, 43.5 s | 112/112 fields |
| — | control check | 12:36 | **0 flagged** (2t 0.48, msl 0.41, z_500 0.33, swh 1.13 of the pf spread) |
| — | GPU-memory gate (≥ 14 GB) | 12:36 | no wait: 30 192 MiB free |
| **2** | tier-B rollout | 12:36 → 17:22, **4 h 46 m** (mean 336 s/member) | **51 written, 0 skipped, 0 failed** |
| **3a** | regrid 432–792 h → 1.5° | 17:22 → 17:31, 8.5 m | **51/51**, 0 failed |
| — | AI-WQ climatologies, `ecbox` password | 17:31 → 17:34 | quintile edges + TS terciles, 2026-12-21 / 12-28, all 8 from AI-WQ |
| **3b** | quintiles + validation gate | 17:34 → 17:35 | 6 arrays, validated |
| **TS** | tracker | 17:35 → 17:42 | 8.2 tracks/member |
| **MJO** | VPM → RMM basis | 17:42 → 17:46 | bands preserved |
| **3c** | submit tas/mslp/pr | 17:46 → 17:51, **5 m** | **Successful: 6, Failed: 0** |
| **TS+MJO submit** | 3 files | 17:51 → 17:53 | **3/3** |
| **verify** | `check_submissions_paged.py` | 17:53 | **9/9 present** (131 files, 2 pages) |

Stores: **O96** (`X6A999X077HS9VNVH0R0`) **+ N320** (`ZA5PTR5HB6W2JMVPQF8G`), both tagged
`cycle-20261203_0000`, 51/51 members. Window closes 2026-12-06 23:59 UTC — **~2.25 days of
margin**.

---

## AI-WQ climatology error — both weeks affected, corrected files used

AI-WQ's error (seven-day climatology wrong for 25–31 Dec 2023) hit the quintile bounds of the
Monday weeks **2026-12-21 and 2026-12-28**, exactly this cycle's two scored weeks (see
`run_commands_20261126.md` for the full note). The corrected files were on ECBox before
2026-11-27; this chain downloaded all edges fresh on **2026-12-04 17:31–17:34 UTC**, so the
submission uses the corrected bounds. The next affected cycles are 20261210 (12-28, 01-04) and
20261217 (01-04); the chain always downloads fresh into a temp dir.

---

## Commands (as run)

```bash
PY=/tank/projects/micromamba/envs/aifs-gpu/bin/python
cd run-pre50r1-dates && $PY check_open_data_inputs.py --date 20261203      # RUNNABLE

cd epistemic-reasoning-risk && $PY -u crma_layer3_extract.py \
    --store /tank/projects/aifs-run/20261015_0000/icechunk_o96 --cycle 20261015 \
    --crma-repo /home/ezra/crma --out /tank/projects/crma_layer3

rm -rf /tank/projects/aifs-run/20261015_0000/{icechunk_o96,icechunk_n320_aiwq,input_states}   # authorised 2026-12-04

sed -e 's/20261126/20261203/g' -e 's/M=1126/M=1203/' \
    -e 's/W1=20261214; W2=20261221/W1=20261221; W2=20261228/' \
    /tank/projects/chain_20261126.sh > /tank/projects/chain_20261203.sh
bash /tank/projects/chain_20261203.sh > /tank/projects/chain_20261203.log 2>&1
#   (steps as in run_commands_20261119.md, plus the GPU gate from 20261126)
```

Validation before 3c: 6 arrays `(2, 5, 121, 240)`, NaN 0, ⊂ [0,1], Σ = 1. Global mean P(Q5)
for `2t` **0.383** (0.423 → 0.412 → 0.422 → 0.407 → 0.386 → 0.383 since 20261029), P(Q1)
**0.244**; `msl` P(Q5) 0.290, the highest of the run.

---

## TS days — the southern Indian Ocean only

8.2 tracks per member. What went up (`--fill-rule bounds`):

| week | basin | bounds | mean | below | near | above | note |
|---|---|---|---|---|---|---|---|
| 2026-12-21 | ATL | 0 / 0 | 1.2 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | NWP | 0 / 0 | 0.5 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **SWIO** | 0 / 2 | 0.2 d | 0.00 | **0.94** | 0.06 | scored |
| | **SEIO** | 0 / 2 | 1.0 d | 0.00 | **0.73** | 0.27 | scored |
| 2026-12-28 | ATL | 0 / 0 | 0.7 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | NWP | 0 / 0 | 0.4 d | 0.33 | 0.33 | 0.33 | degenerate → uniform, masked |
| | **SWIO** | **0 / 4** | 0.8 d | 0.00 | **0.94** | 0.06 | scored |
| | **SEIO** | 0 / 2 | 1.1 d | 0.00 | **0.65** | 0.35 | scored |

Four scored columns, all southern Indian Ocean; NWP's bounds are 0/0 in both weeks. SWIO's 0/4
at 12-28 is the widest tercile range of the season.

## MJO

| lag | valid | modal category | P(inactive) |
|---|---|---|---|
| +7 | 2026-12-10 | 1 | 0.020 |
| +14 | 2026-12-17 | 8 | 0.000 |
| +21 | 2026-12-24 | 8 | 0.039 |
| +28 | 2026-12-31 | 8 | 0.078 |

Back to phase 8 after the 8 → 1 turn of the last three cycles, with low P(inactive) again
(20261126: 0.118 / 0.196 at +21 / +28). Per-field σ **1.14–1.45×** the basis. `MJO_METHOD.md` §5
unchanged. Bands at `/tank/projects/mjo_model_clim/bands_20261203.npz`.

---

## Server metadata for the nine

```
MJO_20261203_p1_Fahamu_fp16FahamuAIFSv2.nc        11,061 B   2026-12-04T17:53:39Z
TS_20261203_p1_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-12-04T17:52:06Z
TS_20261203_p2_Fahamu_fp16FahamuAIFSv2.nc         12,029 B   2026-12-04T17:52:53Z
mslp_20261203_p1_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-12-04T17:47:10Z
mslp_20261203_p2_Fahamu_fp16FahamuAIFSv2.nc    1,182,087 B   2026-12-04T17:47:57Z
pr_20261203_p1_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-12-04T17:48:54Z
pr_20261203_p2_Fahamu_fp16FahamuAIFSv2.nc      1,182,081 B   2026-12-04T17:49:42Z
tas_20261203_p1_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-12-04T17:50:30Z
tas_20261203_p2_Fahamu_fp16FahamuAIFSv2.nc     1,182,123 B   2026-12-04T17:51:18Z
```

---

## ⚠ Disk — the next cycle cannot run without a purge

**109 GB free** after this cycle, against ~260 GB. The oldest full cycle left is **20261022**:
extract its CRMA layer 3 and confirm `bands_20261022.npz` before purging its stores.

---

## Related

- [`run_commands_20261126.md`](run_commands_20261126.md) — the climatology-error check and the GPU gate.
- [`run_commands_20261119.md`](run_commands_20261119.md) — the one-chain layout.
- [`fp16FahamuAIFSv2_20261203.txt`](fp16FahamuAIFSv2_20261203.txt) — the assembled logs of this cycle.
