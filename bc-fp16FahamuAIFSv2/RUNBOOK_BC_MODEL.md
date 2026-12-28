# Runbook: the weekly bcfp16FahamuAIFSv2 cycle (and the raw fp16FahamuAIFSv2 entry)

The standing procedure, as of the 24 Dec 2026 cycle. Per-cycle records are `RUNBOOK_<YYYYMMDD>.md`;
background and costs are in `README.md` and `COLAB_PLAN.md`; the MJO/TS method and its history
are in `../fp16FahamuAIFSv2/ts-mjo/MJO_ERROR_POSTMORTEM.md` and `MJO_TS_REVIEW_20261223.md`.

Two entries per week, team **Fahamu**, both from the same AIFS-ENS v2 fp16 members:

| Entry | Built from | MJO | TS |
|---|---|---|---|
| `fp16FahamuAIFSv2` (raw) | 51 real-time members | background removed + blend 0.25 | 0.5 members + 0.5 climatology |
| `bcfp16FahamuAIFSv2` | same 51, tas/mslp/pr corrected with a same-date hindcast (20 yr × 11 members) | as raw | as raw |

---

## 0. Timeline of a cycle (init Thursday D, upload window closes Sunday D+3 23:59 UTC)

| When | Step | Where |
|---|---|---|
| Thu D, after ~08 UTC | Phase A: 51 real-time pkls (IFS open data) + 20 control + 200 perturbed hindcast pkls (MARS/CDS) + truth | Colab CPU `hcA` |
| Thu–Fri | 271/271 pkls on source.coop → **tell the user; GPUs only on their go** | |
| Fri–Sat | GPU workers: real-time first, then hindcast newest year first | Colab L4 (+ local RTX 5000 Ada) |
| as soon as 51/51 real-time DONE | **raw entry**: build, dry-run, user OK, submit | Colab CPU |
| as soon as hindcast is complete (or at the cut-off) | **bc entry**: evaluate, apply, dry-run, user OK, submit | Colab CPU |
| after submitting | verify 9/9 per model on ECBox; stop every runtime; write `RUNBOOK_<D>.md` | gateway |

Throughput: L4 ≈ 9.7 min/member, local RTX 5000 Ada ≈ 7.8 min/member (download included).
271 members on one L4 ≈ 44 h; one L4 + the local box ≈ 20 h. Leave ≥ 3 h between the last
member and 23:59 for evaluation (TS truth alone took 1 h for 11 years) and submission.

**Cut-off rule for the bc entry** (agreed 10 Dec, applied 27 Dec): the same-date hindcast needs
at least ~11–12 complete years, newest first. If it cannot reach that in time, ask the user:
fewer years, or the fallback (`hc_fallback_entry.sh`, last complete 20-year hindcast).

## 1. Standing rules

- **No GPU before 271/271 pkls are on source.coop and the user says go** (memory:
  gpu-only-after-all-pkls). `hc_colab.sh up NAME L4 MMDD` enforces the count.
- **MARS/CDS: one request at a time**, Python only, through `api_polite.py`, from one runtime.
- **Ask before every submission**: show the dry-run, wait for the user's OK. Approval for one
  cycle does not carry to the next.
- **Never print secrets** (`.env`, `sc.env`, `.ecmwfapirc`, `.cdsapirc`); `colab exec` history
  records output.
- **Stop every runtime when done**; check `colab sessions` and `colab usage`.

## 2. Phase A (CPU runtime)

```bash
B=bc-fp16FahamuAIFSv2/colab
$B/hc_colab.sh up hcA cpu && $B/hc_colab.sh push hcA && $B/hc_colab.sh creds hcA && $B/hc_colab.sh env hcA
# upload and start (detached) a script that installs the packages, warms the earthkit matrix,
# rebuilds the reference wave mask, then: bash colab/hc_cycle_phaseA.sh MMDD YYYYMMDD
#   (template: RUNBOOK_20261224.md / scratch phaseA_1224.sh; log /content/cycle_MMDD.log)
```

- **Keep the runtime alive**: a CPU runtime with no activity ended after ~3 h on 25 Dec. Run a
  loop on the gateway that sends `colab exec` a trivial command every 20 min. Even so CPU
  runtimes end at 24 h; Phase A resumes from what is on source.coop.
- Count pkls per year with per-year S3 listings (a single listing stops at 1000 keys):
  `https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop?list-type=2&prefix=e4drr-project/forecasts/fp16FahamuAIFSv2/hc-inputs-tmp/<MMDD>/<YYYY>/`

## 3. Phase B (GPUs)

```bash
$B/hc_colab.sh up hcB L4 MMDD        # retry every 5 min if refused; often only one L4 is granted
$B/hc_colab.sh push hcB; $B/hc_colab.sh creds hcB; $B/hc_colab.sh setup hcB
# wait for the line "SETUP OK" in /content/setup.log (check the line itself, not a grep count)
$B/hc_colab.sh worker hcB MMDD                    # or --years 2006-2025 for hindcast only
$B/hc_colab.sh sh hcB 'pgrep -af hc_gpu_worker; tail -3 /content/worker_MMDD.log; nvidia-smi'
bash $B/hc_watch_stop.sh MMDD hcB                 # stops each L4 when its worker exits
```

**Local GPU box** (RTX 5000 Ada, user `ezra`; reachable only by the user over their tailnet):
the same worker joins the same queue through the CLAIM/DONE markers on source.coop. Give the
user `colab/local_gpu_worker.sh` (in the repo) plus a fresh `sc.env`; `LOCAL_GPU_SESSION.md` is
a ready prompt for a Claude session on the box. Aux files exist there under `/tank/projects`.

**Moving a worker between real-time and hindcast**: wait for its current member's DONE, then
kill `hc_gpu_worker.py`, `hc_member.sh` **and `run_local_icechunk_v2.py`** (a surviving rollout
holds 11 GB and the next member runs out of memory), then restart. Pause `hc_watch_stop.sh`
during the restart, or it stops the runtime.

**Credentials** (`source-coop creds`, ~12 h): a new token is issued only after the old one
expires — a refresh before expiry returns the same token. Refresh every machine (Colab
runtimes *and* the local box) just after the expiry time, e.g. 09:31 and 21:31.

## 4. Raw entry (as soon as 51/51 real-time members are DONE)

```bash
# on a CPU runtime with code, creds, .aiwq.env, AI-WQ-package + sites-toolkit:
bash colab/hc_raw_entry.sh MMDD YYYYMMDD            # dry-run; add --submit after the user's OK
```

It bundles the real-time members, writes raw tas/mslp/pr quintiles, fetches the previous two
cycles' MJO products + official TS terciles + IBTrACS (`hc_fetch_inputs.py`), removes the MJO
background (`mjo_anchor.py --prev-dir /content/mjo_prev`), saves to
`hc-products/<MMDD>/raw_out/`, and dry-runs / submits all 9 files.

## 5. bc entry

```bash
# same-date hindcast, years Y0..Y1 (tag e.g. y20, or y11 for 2015-2025):
bash colab/hc_cycle_eval.sh MMDD YYYYMMDD Y0 Y1 TAG    # log: "### ... C TAG DONE"
# fallback, last complete 20-year hindcast HMD:
bash colab/hc_fallback_entry.sh MMDD YYYYMMDD HMD
```

Needs on the runtime: `/content/aiwq_mjo` (39 AI-WQ MJO obs files; tar from
`/home/ubuntu/bc-aifs-1112/aiwq_mjo`), `/content/bc/era5_weekly` and `/content/bc/truth_idx`
(restore from `hc-products/<MMDD>/truth/`), `/content/ibtracs`, `/content/ts_terciles`
(`hc_fetch_inputs.py`). Start it while the last members run: it computes TS truth first and
waits for the members.

Check before submitting: the log line `C3 MJO anchored raw` must not be followed by `FAILED`, and
the MJO file must carry `background_offset` in its attributes (otherwise the bc folder holds the
raw MJO). Submit after the user's OK:

```bash
O=/content/c<MMDD>_<TAG>/<YYYYMMDD>_0000/aiwq_bc_hc
python3 -u colab/hc_submit.py --date YYYYMMDD --model bcfp16FahamuAIFSv2 --dir $O \
  --env-file /root/.aiwq.env --variables tas mslp pr MJO
cd ../fp16FahamuAIFSv2 && AIWQ_TEAM_NAME=Fahamu AIWQ_MODEL_NAME_V2=bcfp16FahamuAIFSv2 \
  python3 -u submit_ts_mjo_cli.py --date YYYYMMDD --variables TS \
  --ts-nc $O/ts_days_raw_YYYYMMDD_colab51.nc --tercile-dir /content/ts_terciles --env-file /root/.aiwq.env
```

## 6. Verify and close

- List `forecast_submissions/<YYYYMMDD>` on ECBox (token login, `cm.list` with
  `continuation_token`): 9 files per model. Spot-check the MJO file (no category at 0; P(inactive)
  > 0) and the TS files (no flat 1/3 rows).
- `colab sessions` must be empty. An unnamed session (`[?]`) cannot be stopped with
  `colab stop -s`; unassign it by endpoint with the CLI's client
  (`colab_cli.client.Client(Prod(), get_credentials(...)).unassign("<endpoint>")`).
- Write `RUNBOOK_<YYYYMMDD>.md` (outcome, timeline, failures, cost) and commit to `bc-fp16fav2`.

## 7. Scoring rules to keep in step with

- MJO: Brier skill over 9 categories against AI-WQ's 20-year daily climatology; leaderboard
  windows = valid dates +21 d and +28 d.
- TS: tercile RPSS per basin. **AI-WQ 3.37**: DJF26 scheme for inits 20261112–20270204, MAM27
  from 20270211 (`ts_days.ts_scheme`). From 11 Feb 2027 `hc_bc15.py` must pass the scheme.
  Re-run `ts-mjo/test_tercile_binning.py` against the installed package each season.
- When a week is published: `ts-mjo/replicate_leaderboard.py` re-scores our files with
  AI-WQ's code (pass `TS_DJF26=True` in DJF 2026/27).

## 8. Known failure modes (and what they looked like)

| Symptom | Cause | Fix |
|---|---|---|
| MJO all members in phase 8/1, P(inactive) ≈ 0 | basis fitted with the 120-day mean removed, forecast without | `mjo_anchor.py` (always on) |
| bring-up says "WORKER RUNNING", GPU idle | check read a missing log | check `pgrep` and `nvidia-smi` |
| first member after a restart: CUDA OOM | old `run_local_icechunk_v2.py` still on the GPU | kill it too |
| worker stops uploading | source.coop token expired | refresh just after expiry |
| stop job exits 144, runtime still up | `pkill -f` matched its own command line | match a narrower pattern |
| `mjo_anchor` PermissionError | overwrote a file still open | fixed: writes via a temp file |
| L4 "Service Unavailable" / ended during setup | Colab capacity | retry every 5 min; use the local box |
