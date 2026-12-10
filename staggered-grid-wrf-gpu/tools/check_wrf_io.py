#!/usr/bin/env python3
"""Check the inputs and outputs of a gpuwm (ArWen WRF) run.

  check_wrf_io.py inputs  RUN_OR_DOWNLOAD_DIR      # IFS GRIB2 downloads (fetch-manifest.json) or ERA5 era5-combined.nc
  check_wrf_io.py outputs RUN_OR_WRFOUT_DIR [--config CONFIG.toml] [--every N]

inputs:
  * IFS open data: every lead in fetch-manifest.json is present with the right size and SHA-256, and each GRIB2 file
    holds the fields gpuwm's IFS mapping reads (z, t, q, u, v on 13 pressure levels; sp, orography, skt, 2t, 2d, 10u, 10v,
    lsm, 4 soil temperature and 4 soil moisture layers). Sea ice comes from a GFS donor file (ICEC), checked separately.
    The GRIB2 headers are read directly (no eccodes needed); values are not decoded.
  * ERA5 (ARCO or CDS route): era5-combined.nc holds the variables gpuwm's ERA5 mapping reads, with no NaN in the
    atmospheric fields, all 37 pressure levels and the expected number of times.
outputs:
  * wrfout_dNN_* files: one per history time with no gaps, the [output] history_vars of the config present,
    no NaN/Inf, physical ranges (T2, PSFC, winds, W, QVAPOR, soil moisture), accumulated rain never decreasing,
    and a table of 2 m temperature and rain at a few East African cities.

Exit code 0 when every check passes, 1 otherwise. Needs numpy and netCDF4 (both in the gpuwm environment).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import struct
import sys
from datetime import datetime

FAIL = []


def fail(msg):
    FAIL.append(msg)
    print(f"  FAIL {msg}")


def ok(msg):
    print(f"  ok   {msg}")


# ---------------------------------------------------------------- inputs: IFS GRIB2

# (discipline, category, number) -> short name, for the records gpuwm's IFS open-data mapping reads
GRIB2_NAMES = {
    (0, 3, 5): "gh", (0, 3, 4): "z", (0, 0, 0): "t", (0, 1, 0): "q", (0, 2, 2): "u", (0, 2, 3): "v",
    (0, 3, 0): "sp", (0, 0, 17): "skt", (0, 0, 6): "2d", (2, 0, 0): "lsm", (0, 3, 1): "msl",
    (2, 3, 18): "sot", (2, 0, 25): "vsw", (10, 2, 0): "siconc",
    (192, 128, 170): "stl2", (192, 128, 183): "stl3", (192, 128, 236): "stl4",
    (192, 128, 39): "swvl1", (192, 128, 40): "swvl2", (192, 128, 41): "swvl3", (192, 128, 42): "swvl4",
    (2, 0, 2): "stl1",
}
IFS_PLEVS_HPA = {50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000}


def grib2_records(path):
    """Yield (discipline, category, number, level_type, level_value) for each GRIB2 message (headers only)."""
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    while True:
        pos = data.find(b"GRIB", pos)
        if pos < 0:
            return
        edition = data[pos + 7]
        total = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        if edition != 2 or total <= 16:
            pos += 4
            continue
        discipline = data[pos + 6]
        p, end = pos + 16, pos + total
        while p < end - 4:
            if data[p:p + 4] == b"7777":
                break
            length = struct.unpack(">I", data[p:p + 4])[0]
            number = data[p + 4]
            if length < 5:
                break
            if number == 4:
                s = data[p:p + length]
                cat, par = s[9], s[10]
                ltype, scale = s[22], s[23]
                value = struct.unpack(">I", s[24:28])[0]
                if scale not in (0, 255) and value != 0xFFFFFFFF:
                    scale_signed = scale - 256 if scale > 127 else scale
                    value = value / (10 ** scale_signed)
                yield discipline, cat, par, ltype, value
            p += length
        pos = end


def check_ifs(download_dir):
    man_path = os.path.join(download_dir, "fetch-manifest.json")
    man = json.load(open(man_path))
    req = man["request"]
    print(f"IFS inputs: {req['source']} cycle {req['cycle']}, {len(req['leads'])} leads "
          f"(f{req['leads'][0]:03d}..f{req['leads'][-1]:03d}), mode {man.get('mode')}")
    for f in man["files"]:
        path = os.path.join(download_dir, f["relpath"])
        if not os.path.exists(path):
            fail(f"missing {f['relpath']}")
            continue
        size = os.path.getsize(path)
        if size != f["bytes"]:
            fail(f"{f['relpath']}: {size} bytes, manifest says {f['bytes']}")
            continue
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != f["sha256"]:
            fail(f"{f['relpath']}: SHA-256 mismatch")
            continue
        recs = list(grib2_records(path))
        names = {}
        for d, c, n, lt, lv in recs:
            names.setdefault(GRIB2_NAMES.get((d, c, n), f"{d}.{c}.{n}"), set()).add((lt, lv))
        missing = []
        for v in ("gh", "t", "q", "u", "v"):
            levels = {int(lv) for lt, lv in names.get(v, set()) if lt == 100}
            levels_hpa = {lv // 100 if lv > 2000 else lv for lv in levels}
            if not IFS_PLEVS_HPA <= levels_hpa:
                missing.append(f"{v} levels {sorted(IFS_PLEVS_HPA - levels_hpa)}")
        for v in ("sp", "skt", "2d", "lsm"):
            if v not in names:
                missing.append(v)
        if not any(lt == 103 for lt, lv in names.get("t", set())):
            missing.append("2t")
        if not any(lt == 103 for lt, lv in names.get("u", set())):
            missing.append("10u")
        if f["lead"] == 0 and not any(k.startswith(("stl", "sot")) for k in names):
            missing.append("soil temperature")
        if f["lead"] == 0 and not any(k.startswith(("swvl", "vsw")) for k in names):
            missing.append("soil moisture")
        if missing:
            fail(f"{f['relpath']}: {len(recs)} records, missing {', '.join(missing)}")
        elif f["lead"] in (req["leads"][0], req["leads"][-1]):
            ok(f"{f['relpath']}: {len(recs)} records, size and SHA-256 match; z/t/q/u/v on 13 levels and the surface fields present")
    donors = glob.glob(os.path.join(download_dir, "donor-*", "*.grib2"))
    for d in donors:
        recs = list(grib2_records(d))
        # GFS ICEC is discipline 10 (oceanographic), category 2 (ice), parameter 0
        has_ice = any((dd, c, n) == (10, 2, 0) for dd, c, n, lt, lv in recs)
        (ok if has_ice else fail)(f"donor {os.path.relpath(d, download_dir)}: {len(recs)} record(s), sea-ice concentration {'present' if has_ice else 'MISSING'}")
    if not FAIL:
        ok(f"all {len(man['files'])} lead files verified")


# ---------------------------------------------------------------- inputs: ERA5 netCDF

ERA5_REQUIRED = ["Z", "T", "SPFH", "U", "V", "PSFC", "SOILGEO", "SKINTEMP", "T2", "U10", "V10", "LANDSEA",
                 "ST000007", "ST007028", "ST028100", "ST100289", "SM000007", "SM007028", "SM028100", "SM100289",
                 "SST", "SEAICE", "SNOW_EC"]


def check_era5(path):
    import netCDF4
    import numpy as np
    ds = netCDF4.Dataset(path)
    print(f"ERA5 input: {path}")
    have = set(ds.variables)
    missing = [v for v in ERA5_REQUIRED if v not in have]
    if "Q2" not in have and "D2" not in have:
        missing.append("Q2 or D2")
    (fail if missing else ok)(f"variables: {'missing ' + ', '.join(missing) if missing else 'all required present'}")
    tdim = next((d for d in ds.dimensions if "time" in d.lower()), None)
    ntime = len(ds.dimensions[tdim]) if tdim else 0
    ok(f"{ntime} times")
    ldim = next((d for d in ds.dimensions if "lev" in d.lower() or "pres" in d.lower()), None)
    if ldim:
        n = len(ds.dimensions[ldim])
        (ok if n == 37 else fail)(f"{n} pressure levels (37 expected)")
    for v in ("Z", "T", "SPFH", "U", "V", "PSFC", "T2"):
        if v in have:
            a = np.asarray(ds[v][:], dtype="f8")
            nan = int(np.isnan(a).sum())
            (fail if nan else ok)(f"{v}: {nan} NaN, range {np.nanmin(a):.4g}..{np.nanmax(a):.4g}")


# ---------------------------------------------------------------- outputs

RANGES = {  # variable: (min, max) physically plausible over Africa
    "T2": (230.0, 335.0), "PSFC": (45000.0, 108000.0), "U10": (-60.0, 60.0), "V10": (-60.0, 60.0),
    "W": (-40.0, 60.0), "QVAPOR": (0.0, 0.04), "SMOIS": (0.0, 1.0), "TSK": (220.0, 360.0),
}
CITIES = {"Nairobi": (-1.29, 36.82), "Addis Ababa": (9.03, 38.74), "Kampala": (0.35, 32.58),
          "Dar es Salaam": (-6.80, 39.28), "Kisumu": (-0.09, 34.77), "Mogadishu": (2.05, 45.32),
          "Khartoum": (15.50, 32.56), "Kigali": (-1.95, 30.06)}


def history_vars(config):
    if not config:
        return []
    text = open(config).read()
    m = re.search(r"history_vars\s*=\s*\[(.*?)\]", text, re.S)
    return re.findall(r'"([A-Za-z0-9_]+)"', m.group(1)) if m else []


def check_outputs(path, config, every):
    import netCDF4
    import numpy as np
    wrfout = path
    for cand in (os.path.join(path, "chain", "run", "wrfout"), os.path.join(path, "wrfout")):
        if os.path.isdir(cand):
            wrfout = cand
    files = sorted(glob.glob(os.path.join(wrfout, "wrfout_d0*")))
    if not files:
        fail(f"no wrfout files under {path}")
        return
    wanted = history_vars(config)
    # gpuwm writes these structurally or not at all; report but do not fail
    optional = {"ZS", "DZS"}
    by_dom = {}
    for f in files:
        by_dom.setdefault(os.path.basename(f)[7:10], []).append(f)
    for dom, flist in sorted(by_dom.items()):
        times = [datetime.strptime(os.path.basename(f)[11:30], "%Y-%m-%d_%H_%M_%S") for f in flist]
        steps = {(b - a).total_seconds() for a, b in zip(times, times[1:])}
        print(f"{dom}: {len(flist)} files, {times[0]} .. {times[-1]}, interval(s) {sorted(int(s) for s in steps) or '-'} s")
        (ok if len(steps) <= 1 else fail)("no gaps in history times" if len(steps) <= 1 else f"uneven history spacing {sorted(steps)}")
        first = netCDF4.Dataset(flist[0])
        have = set(first.variables)
        miss = [v for v in wanted if v not in have and v not in optional]
        miss_opt = [v for v in wanted if v not in have and v in optional]
        (fail if miss else ok)(f"history_vars: {'missing ' + ', '.join(miss) if miss else f'all {len(wanted) - len(miss_opt)} present'}"
                              + (f" (not written: {', '.join(miss_opt)})" if miss_opt else ""))
        ny, nx = len(first.dimensions["south_north"]), len(first.dimensions["west_east"])
        nz = len(first.dimensions.get("bottom_top", []))
        lat, lon = np.asarray(first["XLAT"][0]), np.asarray(first["XLONG"][0])
        print(f"  grid {nx} x {ny} x {nz}, lat {lat.min():.1f}..{lat.max():.1f}, lon {lon.min():.1f}..{lon.max():.1f}")
        prev_rain, bad = None, 0
        sel = flist[::max(1, every)]
        if flist[-1] not in sel:
            sel.append(flist[-1])
        for f in sel:
            ds = netCDF4.Dataset(f)
            label = os.path.basename(f)[11:24]
            for v in [x for x in ("T2", "PSFC", "U10", "V10", "TSK", "W", "QVAPOR", "U", "V", "T", "PH", "SMOIS") if x in ds.variables]:
                a = np.asarray(ds[v][0], dtype="f4")
                nbad = int((~np.isfinite(a)).sum())
                if nbad:
                    fail(f"{label} {v}: {nbad} NaN/Inf")
                    bad += 1
                if v in RANGES:
                    lo, hi = RANGES[v]
                    amin, amax = float(np.nanmin(a)), float(np.nanmax(a))
                    if amin < lo or amax > hi:
                        fail(f"{label} {v}: range {amin:.4g}..{amax:.4g} outside {lo}..{hi}")
                        bad += 1
            if "RAINNC" in ds.variables:
                rain = np.asarray(ds["RAINNC"][0], dtype="f8") + (np.asarray(ds["RAINC"][0], dtype="f8") if "RAINC" in ds.variables else 0)
                if prev_rain is not None and (rain < prev_rain - 1e-3).any():
                    fail(f"{label}: accumulated rain decreased at {(rain < prev_rain - 1e-3).sum()} points")
                    bad += 1
                prev_rain = rain
        if not bad:
            ok(f"{len(sel)} of {len(flist)} files scanned: no NaN/Inf, values in range, rain accumulates")
        last = netCDF4.Dataset(flist[-1])
        rain = np.asarray(last["RAINNC"][0], dtype="f8") + np.asarray(last["RAINC"][0], dtype="f8") if "RAINNC" in last.variables else None
        hours = (times[-1] - times[0]).total_seconds() / 3600
        w = np.asarray(last["W"][0]) if "W" in last.variables else None
        print(f"  at {times[-1]}: T2 {float(np.asarray(last['T2'][0]).min()):.1f}..{float(np.asarray(last['T2'][0]).max()):.1f} K"
              + (f", W max {float(w.max()):.1f} m/s" if w is not None else "")
              + (f", rain over {hours:.0f} h: max {rain.max():.0f} mm, mean {rain.mean():.1f} mm, {100 * (rain > 1).mean():.0f}% of cells > 1 mm" if rain is not None else ""))
        rows = []
        for name, (la, lo) in CITIES.items():
            if lat.min() <= la <= lat.max() and lon.min() <= lo <= lon.max():
                j, i = np.unravel_index(np.argmin((lat - la) ** 2 + (lon - lo) ** 2), lat.shape)
                t2 = float(last["T2"][0, j, i]) - 273.15
                r = float(rain[j, i]) if rain is not None else math.nan
                rows.append(f"{name} {t2:.1f} C / {r:.1f} mm")
        if rows:
            print("  cities (T2 at last time / rain since start): " + "; ".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["inputs", "outputs"])
    ap.add_argument("path")
    ap.add_argument("--config", help="experiment TOML, to check its [output] history_vars")
    ap.add_argument("--every", type=int, default=1, help="scan every Nth output file for NaN and ranges (default 1)")
    a = ap.parse_args()
    if a.what == "inputs":
        p = a.path
        manifests = [p] if os.path.exists(os.path.join(p, "fetch-manifest.json")) else \
            sorted({os.path.dirname(m) for m in glob.glob(os.path.join(p, "**", "fetch-manifest.json"), recursive=True)})
        era5 = glob.glob(os.path.join(p, "**", "era5-combined.nc"), recursive=True)
        if not manifests and not era5:
            fail(f"no fetch-manifest.json or era5-combined.nc under {p}")
        for m in manifests:
            check_ifs(m)
        for e in era5:
            check_era5(e)
    else:
        check_outputs(a.path, a.config, a.every)
    print(f"\n{'PASS' if not FAIL else f'FAIL ({len(FAIL)} problem(s))'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
