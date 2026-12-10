"""Phase 0 (HOURGLASS_PLAN.md): read the Bris-HourGlass N320 checkpoint and check its inputs
against the fields AIFS-ENS v2 outputs.

    python hg_inspect.py CKPT [--out report.json] [--load-model]

1. metadata only (no unpickling): variables, which are prognostic / diagnostic / forcing,
   time indices, model class, whether a graph is stored
2. --load-model: unpickle the model (needs the feature/ens_interp env) and report its size
3. map each HourGlass input to an AIFS-ENS v2 output name; list anything missing
"""
import argparse
import json
import sys

# AIFS-ENS v2.0 output fields (model card, ecmwf/aifs-ens-2.0), anemoi naming
LEV = [10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
AIFS_V2 = {f"{v}_{p}" for v in ("z", "t", "u", "v", "w") for p in LEV}
AIFS_V2 |= {f"q_{p}" for p in LEV if p != 10}
AIFS_V2 |= {"sp", "msl", "sst", "skt", "2t", "2d", "10u", "10v", "tcw", "100u", "100v",
            "ssrd", "strd", "tcc", "hcc", "mcc", "lcc", "rowe", "sf", "tp", "cp", "fscov",
            "stl1", "stl2", "swvl1", "swvl2", "lsm", "z", "slor", "sdor",
            "mwp", "mwd", "cdww", "swh", "h1012", "h1214", "h1417", "h1721", "h2125", "h2530"}
COMPUTED = {"cos_julian_day", "sin_julian_day", "cos_local_time", "sin_local_time",
            "cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude", "insolation"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="hg_inspect_report.json")
    ap.add_argument("--load-model", action="store_true")
    a = ap.parse_args()

    from anemoi.utils.checkpoints import load_metadata
    md = load_metadata(a.ckpt)
    R = {"metadata_keys": sorted(md)}
    ds = md.get("dataset", {})
    variables = ds.get("variables") or md.get("data_indices", {}).get("variables")
    R["n_variables"] = len(variables or [])
    R["variables"] = variables
    cfg = md.get("config", {})
    R["model_target"] = cfg.get("model", {}).get("model", {}).get("_target_")
    R["explicit_times"] = cfg.get("training", {}).get("explicit_times")
    R["data_frequency"] = cfg.get("data", {}).get("frequency")
    R["forcing_cfg"] = cfg.get("data", {}).get("forcing")
    R["diagnostic_cfg"] = cfg.get("data", {}).get("diagnostic")
    R["graph_file"] = cfg.get("hardware", {}).get("files", {}).get("graph")
    R["supporting_arrays"] = sorted(md.get("supporting_arrays_paths", {}) or {})
    di = md.get("data_indices", {})
    R["data_indices_keys"] = sorted(di) if isinstance(di, dict) else str(type(di))

    forcing = set(R["forcing_cfg"] or [])
    diag = set(R["diagnostic_cfg"] or [])
    inputs = [v for v in (variables or []) if v not in diag]
    R["inputs_from_forecaster"] = [v for v in inputs if v not in forcing and v not in COMPUTED]
    R["missing_in_aifs_v2"] = [v for v in R["inputs_from_forecaster"] if v not in AIFS_V2]
    R["forcings_from_constants"] = sorted(forcing - COMPUTED)
    R["outputs_diagnosed"] = sorted(diag)

    if a.load_model:
        import torch
        m = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        R["model_type"] = type(m).__name__
        R["n_params"] = int(sum(p.numel() for p in m.parameters()))
        R["has_graph"] = any(hasattr(m, k) for k in ("graph_data", "_graph_data"))
        R["model_attrs"] = sorted(k for k in vars(m) if not k.startswith("__"))[:60]

    json.dump(R, open(a.out, "w"), indent=1, default=str)
    for k in ("n_variables", "model_target", "explicit_times", "data_frequency", "graph_file",
              "outputs_diagnosed", "forcings_from_constants", "missing_in_aifs_v2",
              "model_type", "n_params", "has_graph"):
        if k in R:
            print(f"{k}: {R[k]}")
    print(f"inputs_from_forecaster ({len(R['inputs_from_forecaster'])}):",
          " ".join(R["inputs_from_forecaster"]))
    sys.exit(1 if R["missing_in_aifs_v2"] else 0)


if __name__ == "__main__":
    main()
