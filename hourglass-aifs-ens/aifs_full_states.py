"""AIFS-ENS v2 rollout for one member that keeps the FULL N320 state HourGlass needs at every
6-hour step (the operational run keeps only O96 + a 10-field N320 sidecar).

Runs in the operational AIFS env (anemoi-inference 0.8.3, /content/venv from hc_gpu_setup.sh).

    python aifs_full_states.py --pkl input_state_member_001.pkl --lead 72 --out /content/hg_states/m001

Writes step_<HHH>.npz (float32 -- msl and z exceed the float16 range, the 84 HourGlass inputs + tp/ssrd/strd for comparison) for
every step 6..lead, and const.npz (lat, lon, lsm, z from the input state).
"""
import argparse
import datetime as dt
import os
import pickle
import time

import numpy as np

LEV = [50, 100, 150, 200, 250, 300, 400, 500, 700, 850, 925, 1000]       # HourGlass levels
KEEP = {f"{v}_{p}" for v in ("z", "t", "u", "v", "w", "q") for p in LEV}
KEEP |= {"10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", "tcc", "hcc", "mcc", "lcc",
         "tp", "ssrd", "strd", "cp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--lead", type=int, default=72)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="local aifs-ens-crps-2.0.ckpt (default: HF)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from anemoi.inference.runners.simple import SimpleRunner

    st = pickle.load(open(a.pkl, "rb"))
    date = st["date"]
    f0 = st["fields"]
    lsm = np.asarray(f0["lsm"])[-1].astype(np.float32)
    zs = np.asarray(f0["z"])[-1].astype(np.float32)
    ckpt = a.ckpt or {"huggingface": "ecmwf/aifs-ens-2.0"}
    runner = SimpleRunner(ckpt, device="cuda", precision="16")
    runner.time_step = 6
    runner.lead_time = a.lead
    runner.reference_date = date
    t0 = time.time(); n = 0; const_done = False
    for state in runner.run(input_state=dict(date=date, fields=f0), lead_time=a.lead):
        h = int((state["date"] - date).total_seconds() // 3600)
        if not const_done:
            np.savez(f"{a.out}/const.npz", lat=np.asarray(state["latitudes"], np.float32),
                     lon=np.asarray(state["longitudes"], np.float32), lsm=lsm, z=zs,
                     init=np.array(date.isoformat()))
            const_done = True
        flds = {k: np.asarray(v).reshape(-1).astype(np.float32)
                for k, v in state["fields"].items() if k in KEEP}
        missing = sorted(KEEP - set(flds) - {"cp"})
        if missing:
            print(f"step {h}: MISSING {missing}", flush=True)
        np.savez(f"{a.out}/step_{h:03d}.npz", valid=np.array(state["date"].isoformat()), **flds)
        n += 1
        print(f"step {h:3d} h saved ({len(flds)} fields) {time.time() - t0:6.1f} s", flush=True)
    print(f"AIFS DONE {n} steps in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
