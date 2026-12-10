"""HourGlass (met-no/Bris-HourGlass N320) on AIFS-ENS v2 6-hourly states -> hourly states.

Runs in the HourGlass env (anemoi-core feature/ens_interp, env/setup_hg_env.sh).

    python hg_driver.py --states /content/hg_states/m001 --ckpt Bris-HourGlass_n320_inference.ckpt \
        --member 1 --out /content/hg_out/m001_hourly_ea.nc [--first 6 --last 72]

For each window [t, t+6] (t = first .. last-6): builds the (1, 2, 1, N, 98) batch in the
checkpoint's variable order (states at t and t+6, forcings computed for each valid time,
diagnostics zero -- they are not inputs), normalises with the checkpoint's pre-processors,
runs one forward pass (one sample; noise seeded by member and window), de-normalises, and
keeps hours t+1..t+6 over East Africa. Checks the hour-6 anchor against the AIFS state.
The first window starts at 6 h: the initial state has no w / clouds / q_50 (plan, gap 3).
"""
import argparse
import datetime as dt
import glob
import json
import os
import time

import numpy as np
import torch

EA = dict(lat=(-12.0, 18.0), lon=(22.0, 55.0))          # East Africa + margin
KEEP_OUT = ["2t", "2d", "10u", "10v", "msl", "tp", "ssrd", "strd", "tcc", "skt"]


def forcings(name, valid, lat, lon):
    """anemoi-datasets computed forcings (lat/lon in degrees, valid a datetime, UTC)."""
    if name == "cos_latitude":
        return np.cos(np.deg2rad(lat))
    if name == "sin_latitude":
        return np.sin(np.deg2rad(lat))
    if name == "cos_longitude":
        return np.cos(np.deg2rad(lon))
    if name == "sin_longitude":
        return np.sin(np.deg2rad(lon))
    jd = valid.timetuple().tm_yday + valid.hour / 24.0
    if name in ("cos_julian_day", "sin_julian_day"):
        ang = 2 * np.pi * jd / 365.25
        return np.full_like(lat, np.cos(ang) if name.startswith("cos") else np.sin(ang))
    if name in ("cos_local_time", "sin_local_time"):
        lt = (valid.hour + lon / 15.0) % 24.0
        ang = 2 * np.pi * lt / 24.0
        return np.cos(ang) if name.startswith("cos") else np.sin(ang)
    if name == "insolation":
        from earthkit.meteo.solar import cos_solar_zenith_angle
        return np.clip(cos_solar_zenith_angle(valid, lat, lon), 0, None)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--member", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=6)
    ap.add_argument("--last", type=int, default=72)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.dtype]

    from anemoi.utils.checkpoints import load_metadata
    md = load_metadata(a.ckpt)
    names = md["dataset"]["variables"]                       # data order (98)
    m = torch.load(a.ckpt, map_location="cpu", weights_only=False).to(dev).eval()
    di = m.data_indices
    in_full = di.data.input.full
    out_n2i = di.model.output.name_to_index
    out_names = sorted(out_n2i, key=out_n2i.get)
    diag = set(md["config"]["data"].get("diagnostic") or [])

    c = np.load(f"{a.states}/const.npz")
    lat, lon = c["lat"].astype(np.float64), c["lon"].astype(np.float64)
    init = dt.datetime.fromisoformat(str(c["init"]))
    ea = (lat >= EA["lat"][0]) & (lat <= EA["lat"][1]) & (((lon + 180) % 360 - 180) >= EA["lon"][0]) \
        & (((lon + 180) % 360 - 180) <= EA["lon"][1])
    N = lat.size

    def state(h):
        return np.load(f"{a.states}/step_{h:03d}.npz")

    def column(name, s, valid):
        if name in diag:
            return np.zeros(N, np.float32)
        if name == "lsm":
            return c["lsm"]
        if name == "z":
            return c["z"]
        if name in s.files:
            return s[name].astype(np.float32)
        return forcings(name, valid, lat, lon).astype(np.float32)

    hours, rows, anchor, tw = [], {k: [] for k in KEEP_OUT}, [], []
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    for t in range(a.first, a.last, 6):
        s0, s6 = state(t), state(t + 6)
        v0, v6 = init + dt.timedelta(hours=t), init + dt.timedelta(hours=t + 6)
        b = np.stack([np.stack([column(n, s0, v0) for n in names], -1),
                      np.stack([column(n, s6, v6) for n in names], -1)])          # (2, N, 98)
        x = torch.from_numpy(b)[None, :, None].to(dev)                          # (1, 2, 1, N, 98)
        torch.manual_seed(a.member * 100000 + t)
        t1 = time.time()
        with torch.no_grad(), torch.autocast(dev, dtype=amp, enabled=amp is not None):
            xn = m.pre_processors(x, in_place=False)
            y = m.model(xn[..., in_full])                                       # (1, 6, 1, N, nout)
        y = y.float()
        ys = [m.post_processors(y[:, k], in_place=False)[0, 0].cpu().numpy() for k in range(6)]
        if dev == "cuda":
            torch.cuda.synchronize()
        tw.append(time.time() - t1)
        for k in range(6):
            hours.append(t + k + 1)
            for v in KEEP_OUT:
                rows[v].append(ys[k][ea, out_n2i[v]].astype(np.float32))
        # anchor: hour 6 must equal the AIFS state at t+6 for prognostic fields
        anchor.append({v: float(np.max(np.abs(ys[5][:, out_n2i[v]] - s6[v].astype(np.float32))))
                       for v in ("2t", "msl", "10u") if v in s6.files})
        print(f"window {t:3d}-{t + 6:3d} h  {tw[-1]:5.2f} s  anchor {anchor[-1]}", flush=True)

    import xarray as xr
    ds = xr.Dataset({v: (("step", "cell"), np.stack(rows[v])) for v in KEEP_OUT},
                    coords=dict(step=np.array(hours), lat=("cell", lat[ea]), lon=("cell", lon[ea])))
    ds.attrs.update(init=init.isoformat(), member=a.member, model="met-no/Bris-HourGlass n320 @5dac352",
                    forecaster="ecmwf/aifs-ens-2.0", note="step = lead hour; tp is HourGlass's 1-h diagnosis")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ds.to_netcdf(a.out, encoding={v: {"zlib": True, "complevel": 4} for v in KEEP_OUT})
    rep = dict(member=a.member, windows=len(tw), s_per_window_mean=float(np.mean(tw)),
               s_per_window_first=float(tw[0]), peak_vram_gb=(torch.cuda.max_memory_allocated() / 1e9
                                                             if dev == "cuda" else None),
               anchor_max=dict((v, max(d[v] for d in anchor)) for v in anchor[0]), out=a.out,
               dtype=a.dtype, device=dev)
    json.dump(rep, open(a.out.replace(".nc", "_report.json"), "w"), indent=1)
    print("HG DONE", json.dumps(rep))


if __name__ == "__main__":
    main()
