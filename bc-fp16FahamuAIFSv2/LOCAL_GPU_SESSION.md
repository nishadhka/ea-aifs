# Local GPU session: join a weekly AI-WQ cycle from the RTX 5000 Ada box

Paste the block below into a Claude Code session started on the GPU box (user `ezra`, host
`crafd-gpu`), from the directory that holds `hc_bundle_1224.tgz`. It is self-contained.

---

```text
You are on the local GPU box (NVIDIA RTX 5000 Ada, 30 GB; micromamba env "aifs-gpu" at
/tank/projects/micromamba/envs/aifs-gpu, HF cache /tank/projects/hf_cache, see
fp16FahamuAIFSv2/LOCAL_GPU_RUN.md in the repo). Goal: run AIFS-ENS v2 fp16 members of the
24 Dec 2026 AI-WQ cycle (MMDD 1224) to help a Colab L4 finish before Sun 27 Dec 23:59 UTC.

How the work is shared: the worker bc-fp16FahamuAIFSv2/colab/hc_gpu_worker.py lists the input
pkls on source.coop (hc-inputs-tmp/1224/<YYYY>/input_state_member_NNN.pkl, ~1 GB each), takes
the next (year, member) that has no DONE and no fresh CLAIM under hc-products/1224/<YYYY>/mNNN/,
writes a CLAIM, downloads the pkl, runs hc_member.sh (792 h rollout to O96/N320 icechunk
stores, then the 1.5 deg NetCDF, ts_days.nc, mjo_probs.nc, mjo_bands.npz, indices.npz),
uploads ONLY those products (~30-40 MB per member, zlib) and DONE, and deletes the stores and
the pkl locally. Order: newest year first, so the 51 real-time members (2026) go first, then
2025, 2024, ... Colab runs the same worker; the markers keep them from duplicating work.

Steps:
1. tar xzf hc_bundle_1224.tgz        (aux/ files, sc.env = source.coop write credentials --
   secret: never print, commit or copy it elsewhere; local_gpu_worker.sh)
2. bash hc_bundle/local_gpu_worker.sh 1224 ./hc_bundle
   It clones branch bc-fp16fav2 of https://github.com/nishadhka/ea-aifs (commit 0bf800b or
   later) into /tank/projects/hc_run/ea-aifs, checks GPU and disk, starts the worker in the
   background (HC_BASE=/tank/projects/hc_run). Log: /tank/projects/hc_run/worker_1224.log
3. Watch the log. Expect per member: download ~1 GB, rollout, extraction, upload, then a line
   "[<date> m<NNN>] DONE {...timing...}". Report the first member's timing (member_s,
   download_s, upload_s) and then a count of DONE lines every hour or so.
4. When told, renew credentials: copy the new sc.env over /tank/projects/hc_run/sc.env
   (install -m 600). The worker rereads it on each upload; no restart. The first set expires
   27 Dec 09:31 UTC.
5. Stop at the time you are given (around 21:00 UTC): pkill -f "hc_gpu_worker.py --mmdd 1224".
   A member killed mid-run leaves a CLAIM that expires after 45 min; nothing else to clean.

Do not: change code on this box, run git push, start other GPU jobs, or upload anything else.
If a member FAILS, report the last 30 lines of the log and the failing stage log under
/tank/projects/hc_run/hc_work/<date>/ (rollout.log, ts.log, mjo.log, extract.log).
If GPU memory errors appear, report them; do not change chunking without being asked.
```

---

## Notes for the operator

- **Why the products must be uploaded.** The corrected entry is built from all members together
  on a Colab CPU runtime (`hc_cycle_eval.sh` → `hc_bundle.py`), which reads the 1.5° NetCDF
  (tas, mslp, pr) and the small TS/MJO files from source.coop. The upload is only those
  products: about 30–40 MB per member after zlib. The large stores never leave the box.
- **Bandwidth per member:** about 1 GB down (the pkl) and 30–40 MB up.
- **Disk:** one member's stores at a time (tens of GB under `/tank/projects/hc_run/hc_work`),
  deleted after each member.
- **Raw `fp16FahamuAIFSv2` entry history.** It has been built from the Colab real-time members
  since the 10 Dec cycle (10 Dec and 17 Dec, 9/9 each, `hc-products/<MMDD>/raw_out/`). Before
  that the entry came from the separate operational run, not from this pipeline.
