#!/usr/bin/env python3
"""Generate the per-segment configs for the 3-year ERA5-driven East Africa training set.

Each segment is a copy of a template TOML with its own start time, ERA5 fetch
window and data folder. The first SPINUP hours of every segment are thrown away
in post-processing; the kept windows tile 2023-01-01 00Z .. 2026-01-01 00Z with
no gaps and no overlaps.

  python3 make_segments.py reinit            # 6 km, a new start every 2 days, 60 h runs (recommended on the RTX 5000 Ada)
  python3 make_segments.py nudged6           # 6 km, weekly, 192 h, spectral nudging (needs a 48 GB card)
  python3 make_segments.py nudged7           # 7 km, weekly, 192 h, spectral nudging (fits the RTX 5000 Ada)

Writes segments/<design>/<segment-id>/{config.toml,namelist.wps} and segments/<design>/index.csv.
"""
import csv
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST_KEPT = datetime(2023, 1, 1)
END_KEPT = datetime(2026, 1, 1)

DESIGNS = {
    #           template stem,                    kept days, spin-up hours
    "reinit":  ("ea6_era5_reinit_template",          2, 12),
    "nudged6": ("ea6_era5_nudged_weekly_template",   7, 24),
    "nudged7": ("ea7_era5_nudged_weekly_template",   7, 24),
}


def render(text: str, seg_id: str, start: datetime, hours: int, namelist: str) -> str:
    sub = [
        (r'^name = ".*"$', f'name = "{seg_id}"'),
        (r"^start_time = .*$", f"start_time = {start:%Y-%m-%dT%H:%M:%S}"),
        (r"^run_seconds = .*$", f"run_seconds = {hours * 3600}.0"),
        (r'^cycle = ".*"$', f'cycle = "{start:%Y-%m-%dT%H}"'),
        (r"^hours = .*$", f"hours = {hours}"),
        (r'^wps_namelist = ".*"$', f'wps_namelist = "{namelist}"'),
    ]
    for pattern, repl in sub:
        text, n = re.subn(pattern, repl, text, flags=re.M)
        if n != 1:
            raise SystemExit(f"template edit failed for {pattern!r} ({n} matches)")
    return text.replace("data/era5-SEGMENT", f"data/{seg_id}")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in DESIGNS:
        raise SystemExit(__doc__)
    design = sys.argv[1]
    stem, kept_days, spinup_h = DESIGNS[design]
    template = (HERE / f"{stem}.toml").read_text()
    namelist = (HERE / f"{stem}.namelist.wps").read_text()
    hours = kept_days * 24 + spinup_h
    root = HERE / "segments" / design
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    kept = FIRST_KEPT
    while kept < END_KEPT:
        start = kept - timedelta(hours=spinup_h)
        seg_id = f"{design}-{kept:%Y%m%d}"
        out = root / seg_id
        out.mkdir(exist_ok=True)
        (out / "namelist.wps").write_text(namelist)
        (out / "config.toml").write_text(render(template, seg_id, start, hours, "namelist.wps"))
        rows.append({"segment": seg_id, "start": f"{start:%Y-%m-%dT%H}", "run_hours": hours,
                     "keep_from": f"{kept:%Y-%m-%dT%H}",
                     "keep_to": f"{min(kept + timedelta(days=kept_days), END_KEPT):%Y-%m-%dT%H}"})
        kept += timedelta(days=kept_days)
    with (root / "index.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sim_days = len(rows) * hours / 24
    print(f"{design}: {len(rows)} segments of {hours} h -> {sim_days:.0f} simulated days "
          f"for {(END_KEPT - FIRST_KEPT).days} kept days; index at {root / 'index.csv'}")


if __name__ == "__main__":
    main()
