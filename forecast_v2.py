#!/usr/bin/env python3
"""
Analyze site-level forecasting outputs (second run).

Reads:
  <OUTDIR>/metrics_overall.csv
  <OUTDIR>/metrics_by_site.csv

Writes (to <OUTDIR>_readout/):
  - best_vs_baseline.csv            (best non-baseline vs persistence, per label[/target])
  - aggregate_by_config.csv         (mean/median performance per config)
  - site_improvements.csv           (fraction of sites improved & avg gain, per label)
  - site_compare.csv                (best per site vs baseline, detailed)
  - top_site_gains.csv              (top 30 site×drug MAE improvements)
  - (optional) best_vs_baseline_with_deltas.csv if --compare_outdir is provided

Usage:
  python3 analyze_forecast_outputs.py
  python3 analyze_forecast_outputs.py --outdir ts_outputs_v2
  python3 analyze_forecast_outputs.py --outdir ts_outputs_v2_nonints --compare_outdir ts_outputs_v2
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def load_required(outdir: Path):
    mo = outdir / "metrics_overall.csv"
    ms = outdir / "metrics_by_site.csv"
    if not mo.exists() or not ms.exists():
        print(f"[ERROR] Could not find required files in {outdir}.\n"
              f" - metrics_overall.csv exists? {mo.exists()}\n"
              f" - metrics_by_site.csv exists? {ms.exists()}", file=sys.stderr)
        sys.exit(2)
    df_overall = pd.read_csv(mo)
    df_site    = pd.read_csv(ms)
    # normalize columns
    df_overall.columns = [c.strip() for c in df_overall.columns]
    df_site.columns    = [c.strip() for c in df_site.columns]
    return df_overall, df_site


def best_vs_baseline(df_overall: pd.DataFrame) -> pd.DataFrame:
    has_target = "target" in df_overall.columns
    group_keys = ["label", "target"] if has_target else ["label"]

    # Baseline
    base = df_overall[df_overall["config"].str.contains("baseline", case=False, na=False)].copy()
    base = base[group_keys + ["MAE","RMSE","R2","dir_acc","n_test"]]
    base = base.rename(columns={
        "MAE":"MAE_baseline", "RMSE":"RMSE_baseline",
        "R2":"R2_baseline", "dir_acc":"dir_acc_baseline",
        "n_test":"n_test_baseline"
    })

    # Best non-baseline by MAE
    nonbase = df_overall[~df_overall["config"].str.contains("baseline", case=False, na=False)].copy()
    if nonbase.empty:
        return pd.DataFrame(columns=group_keys + [
            "config","model","within_only","use_nonints","use_modules","max_lag",
            "MAE","RMSE","R2","dir_acc","n_test",
            "MAE_baseline","RMSE_baseline","R2_baseline","dir_acc_baseline","n_test_baseline",
            "MAE_improvement","MAE_improvement_pct","RMSE_improvement","R2_gain","dir_acc_gain"
        ])
    idx = nonbase.groupby(group_keys)["MAE"].idxmin()
    best_non = nonbase.loc[idx, group_keys + [
        "config","model","within_only","use_nonints","use_modules","max_lag",
        "MAE","RMSE","R2","dir_acc","n_test"
    ]]

    out = best_non.merge(base, on=group_keys, how="left")
    out["MAE_improvement"]     = out["MAE_baseline"] - out["MAE"]
    out["MAE_improvement_pct"] = 100.0 * out["MAE_improvement"] / out["MAE_baseline"]
    out["RMSE_improvement"]    = out["RMSE_baseline"] - out["RMSE"]
    out["R2_gain"]             = out["R2"] - out["R2_baseline"]
    out["dir_acc_gain"]        = out["dir_acc"] - out["dir_acc_baseline"]
    out = out.sort_values("MAE_improvement_pct", ascending=False).reset_index(drop=True)
    return out


def aggregate_by_config(df_overall: pd.DataFrame) -> pd.DataFrame:
    # summarize config performance (lower MAE is better)
    agg = df_overall.groupby("config").agg(
        mean_MAE=("MAE","mean"),
        median_MAE=("MAE","median"),
        mean_dir_acc=("dir_acc","mean"),
        mean_R2=("R2","mean"),
        count=("label","count")
    ).reset_index().sort_values("mean_MAE")
    return agg


def site_improvements(df_site: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    # per label+site, compare best non-baseline to baseline
    base_site = df_site[df_site["config"].str.contains("baseline", case=False, na=False)][
        ["label","site","MAE"]
    ].rename(columns={"MAE":"MAE_baseline_site"})
    nb_site = df_site[~df_site["config"].str.contains("baseline", case=False, na=False)].copy()
    if nb_site.empty:
        return pd.DataFrame(columns=["label","fraction_sites_improved","avg_MAE_gain_if_improved"]), pd.DataFrame()

    idx = nb_site.groupby(["label","site"])["MAE"].idxmin()
    best = nb_site.loc[idx, ["label","site","config","MAE","R2","dir_acc","n_test"]]\
                  .rename(columns={"MAE":"MAE_best_site","R2":"R2_best_site","dir_acc":"dir_acc_best_site"})
    comp = best.merge(base_site, on=["label","site"], how="left")
    comp["MAE_improvement_site"] = comp["MAE_baseline_site"] - comp["MAE_best_site"]
    comp["improved"] = comp["MAE_improvement_site"] > 0

    improve_rate = comp.groupby("label")["improved"].mean().reset_index().rename(
        columns={"improved":"fraction_sites_improved"}
    )
    avg_gain = comp[comp["improved"]].groupby("label")["MAE_improvement_site"].mean().reset_index().rename(
        columns={"MAE_improvement_site":"avg_MAE_gain_if_improved"}
    )
    summary = improve_rate.merge(avg_gain, on="label", how="left").sort_values("fraction_sites_improved", ascending=False)
    return summary, comp


def compare_runs(best_new: pd.DataFrame, prev_readout_dir: Path) -> pd.DataFrame:
    prev_path = prev_readout_dir / "best_vs_baseline.csv"
    if not prev_path.exists():
        print(f"[WARN] Previous readout not found at {prev_path}; skipping delta comparison.")
        return best_new
    prev = pd.read_csv(prev_path)
    prev.columns = [c.strip() for c in prev.columns]
    keep = ["label","MAE","MAE_baseline","MAE_improvement_pct","dir_acc","dir_acc_baseline",
            "config","model","use_nonints","use_modules","max_lag","n_test"]
    prev = prev[[c for c in keep if c in prev.columns]].copy()
    prev = prev.rename(columns={
        "MAE":"MAE_prev_best",
        "MAE_baseline":"MAE_baseline_prev",
        "MAE_improvement_pct":"MAE_impr_pct_prev",
        "dir_acc":"dir_acc_prev_best",
        "dir_acc_baseline":"dir_acc_baseline_prev",
        "config":"config_prev_best",
        "model":"model_prev_best",
        "use_nonints":"use_nonints_prev_best",
        "use_modules":"use_modules_prev_best",
        "max_lag":"max_lag_prev_best",
        "n_test":"n_test_prev"
    })
    comp = best_new.merge(prev, on="label", how="left", suffixes=("",""))
    comp["Δ_MAE_impr_pct"] = comp["MAE_improvement_pct"] - comp["MAE_impr_pct_prev"]
    comp["Δ_dir_acc"]      = comp["dir_acc"] - comp["dir_acc_prev_best"]
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="ts_outputs_v2", help="Folder with metrics_overall.csv and metrics_by_site.csv")
    ap.add_argument("--compare_outdir", type=str, default=None, help="Optional: previous run's outdir to compute deltas")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    df_overall, df_site = load_required(outdir)

    readout_dir = Path(f"{args.outdir}_readout")
    readout_dir.mkdir(parents=True, exist_ok=True)

    # 1) Best vs baseline
    best = best_vs_baseline(df_overall)
    best_path = readout_dir / "best_vs_baseline.csv"
    best.to_csv(best_path, index=False)

    # Optional deltas vs previous run
    if args.compare_outdir:
        prev_readout_dir = Path(f"{args.compare_outdir}_readout")
        comp = compare_runs(best, prev_readout_dir)
        comp.to_csv(readout_dir / "best_vs_baseline_with_deltas.csv", index=False)

    # 2) Aggregate by config
    cfg = aggregate_by_config(df_overall)
    cfg.to_csv(readout_dir / "aggregate_by_config.csv", index=False)

    # 3) Per-site improvements & detailed compare
    site_summary, site_detail = site_improvements(df_site)
    site_summary.to_csv(readout_dir / "site_improvements.csv", index=False)
    site_detail.to_csv(readout_dir / "site_compare.csv", index=False)

    # 4) Top 30 site×drug MAE gains
    if not site_detail.empty:
        site_detail.sort_values("MAE_improvement_site", ascending=False).head(30).to_csv(
            readout_dir / "top_site_gains.csv", index=False
        )

    # Print a concise summary
    print(f"\nWrote summaries to: {readout_dir.resolve()}")
    if not best.empty:
        print("\n=== Best vs baseline (per drug) ===")
        show = ["label","config","model","use_nonints","use_modules","max_lag",
                "MAE_baseline","MAE","MAE_improvement_pct","dir_acc","n_test"]
        print(best[show].round(4).to_string(index=False))
    else:
        print("\n[INFO] No non-baseline rows to compare.")

    print("\n=== Aggregate by config (lower mean MAE is better) ===")
    print(cfg.round(4).to_string(index=False))

    if not site_summary.empty:
        print("\n=== Per-site improvement rates (fraction improved, avg gain if improved) ===")
        print(site_summary.round(4).to_string(index=False))
    else:
        print("\n[INFO] No site-level improvements computed.")


if __name__ == "__main__":
    main()
