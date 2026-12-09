#!/usr/bin/env python3
"""Generate the per-segment configs for the ERA5-driven East Africa training set.

Each segment is a copy of a template TOML with its own start time, ERA5 fetch
window and data folder. The first SPINUP hours of every segment are thrown away
in post-processing; the kept windows tile the period with no gaps and no overlaps
(the last one is clipped at --to).

  python3 make_segments.py reinit            # 6 km, a new start every 2 days, 60 h runs (recommended on the RTX 5000 Ada)
  python3 make_segments.py nudged6           # 6 km, weekly, 192 h, spectral nudging (needs a 48 GB card)
  python3 make_segments.py nudged7           # 7 km, weekly, 192 h, spectral nudging (fits the RTX 5000 Ada)

Default period: 2023-01-01 .. 2026-01-01 (3 years). The 8-year weekly Monday design (PLAN-ERA5-6KM.md section 9):

  python3 make_segments.py nudged6 --from 2019-01-01 --to 2027-01-01 --monday   # 418 segments, kept weeks start Monday 00Z

--monday moves the first kept window back to the Monday on or before --from (2018-12-31 for 2019),
so every kept week runs Monday 00Z to Monday 00Z and the run itself starts on the Sunday (spin-up).

Writes segments/<design>/<segment-id>/{config.toml,namelist.wps} and segments/<design>/index.csv.
Delete segments/<design>/ before regenerating it for a different period.
"""
import argparse
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent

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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", choices=sorted(DESIGNS))
    ap.add_argument("--from", dest="first", default="2023-01-01", help="first kept day, YYYY-MM-DD (default 2023-01-01)")
    ap.add_argument("--to", dest="end", default="2026-01-01", help="end of the kept period, exclusive (default 2026-01-01)")
    ap.add_argument("--monday", action="store_true", help="align kept windows to Monday 00Z (weekly designs)")
    args = ap.parse_args()
    design = args.design
    first_kept = datetime.strptime(args.first, "%Y-%m-%d")
    end_kept = datetime.strptime(args.end, "%Y-%m-%d")
    if args.monday:
        first_kept -= timedelta(days=first_kept.weekday())
    if end_kept <= first_kept:
        raise SystemExit("--to must be after --from")
    stem, kept_days, spinup_h = DESIGNS[design]
    template = (HERE / f"{stem}.toml").read_text()
    namelist = (HERE / f"{stem}.namelist.wps").read_text()
    hours = kept_days * 24 + spinup_h
    root = HERE / "segments" / design
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    kept = first_kept
    while kept < end_kept:
        start = kept - timedelta(hours=spinup_h)
        seg_id = f"{design}-{kept:%Y%m%d}"
        out = root / seg_id
        out.mkdir(exist_ok=True)
        (out / "namelist.wps").write_text(namelist)
        (out / "config.toml").write_text(render(template, seg_id, start, hours, "namelist.wps"))
        rows.append({"segment": seg_id, "start": f"{start:%Y-%m-%dT%H}", "run_hours": hours,
                     "keep_from": f"{kept:%Y-%m-%dT%H}",
                     "keep_to": f"{min(kept + timedelta(days=kept_days), end_kept):%Y-%m-%dT%H}"})
        kept += timedelta(days=kept_days)
    with (root / "index.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sim_days = len(rows) * hours / 24
    print(f"{design}: {len(rows)} segments of {hours} h -> {sim_days:.0f} simulated days "
          f"for {(end_kept - first_kept).days} kept days; index at {root / 'index.csv'}")


if __name__ == "__main__":
    main()
