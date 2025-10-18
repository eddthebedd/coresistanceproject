#!/usr/bin/env python3
"""
forecast_v1.py  — MODEL + OUTPUTS (non-iNTS ALWAYS ON) + FEATURE IMPORTANCE
Delta-mode default (train on Δ = next - this; output next-month LEVEL = this + Δ̂)

Forecast next-month site-level prevalence per antibiotic.
- Always includes non-iNTS lag features (no flag needed).
- Optionally adds module features and/or restricts to within-module drugs.
- Writes metrics to ts_outputs_v2/ (or custom --outdir).
- Exports feature influence to <outdir>/feature_importance.csv:
  * ridge_coef        (signed coefficients; abs() used for ranking)
  * perm_importance   (permutation importance on the TEST split; robust, model-agnostic)
  * (HGB native importance is intentionally skipped; HistGradientBoostingRegressor
     does not expose feature_importances_ in sklearn)
"""

import sys, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from typing import List, Dict

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

# Antibiotic codes used in the panel and a readable mapping for outputs
ABX6 = ["l205d2","l205d5","l205d7","l205d8","l205d10","l205d12"]
LABEL_MAP = {
    "l205d2": "AMP",      # Ampicillin
    "l205d5": "CRO/CTX",  # Ceftriaxone/Cefotaxime
    "l205d7": "CHL",      # Chloramphenicol
    "l205d8": "CIP",      # Ciprofloxacin
    "l205d10":"SXT",      # Cotrimoxazole
    "l205d12":"GEN"       # Gentamicin
}

# default modules if clusters.csv not provided
DEFAULT_MODULES = {
    "l205d2": 0,  # AMP
    "l205d7": 0,  # CHL
    "l205d10":0,  # SXT
    "l205d5": 1,  # CRO/CTX
    "l205d12":1,  # GEN
    "l205d8": 1,  # CIP
}

def make_ohe():
    # scikit-learn compatibility: newer uses sparse_output, older uses sparse
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)

def clamp01(x: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.maximum(0.0, x))

def time_split_mask(df: pd.DataFrame, test_frac: float = 0.2) -> pd.Series:
    per = sorted(df['period_ts'].dropna().unique())
    if len(per) < 5:
        cut = max(1, len(per)-1)
    else:
        cut = max(1, int(len(per)*(1-test_frac)))
    test_periods = set(per[cut:])
    return df['period_ts'].isin(test_periods)

def direction_metrics(y_true, y_prev, y_pred, eps=0.005) -> Dict[str, float]:
    da = {}
    dt = y_true - y_prev
    dp = y_pred - y_prev
    mask = np.abs(dt) > eps
    if mask.sum() == 0:
        return {'dir_acc': np.nan, 'recall_up': np.nan, 'recall_down': np.nan}
    sign_match = np.sign(dt[mask]) == np.sign(dp[mask])
    da['dir_acc'] = float(np.mean(sign_match))
    up = dt > eps; down = dt < -eps
    pred_up = dp > eps; pred_down = dp < -eps
    up_mask = up & mask; down_mask = down & mask
    da['recall_up'] = float(np.mean(pred_up[up_mask])) if up_mask.sum() > 0 else np.nan
    da['recall_down'] = float(np.mean(pred_down[down_mask])) if down_mask.sum() > 0 else np.nan
    return da

def to_month_period(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, errors='coerce')
    return dt.dt.to_period('M').astype(str)

def ensure_period_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if 'period' not in out.columns:
        if 'PE05A' in out.columns:
            out['period'] = to_month_period(out['PE05A'])
        else:
            raise ValueError("No 'period' or 'PE05A' column found.")
    out['period_ts'] = pd.PeriodIndex(out['period'], freq='M').to_timestamp()
    return out

def load_clusters(cluster_path: Path) -> Dict[str,int]:
    if cluster_path is None or not cluster_path.exists():
        return DEFAULT_MODULES.copy()
    dfc = pd.read_csv(cluster_path)
    mod_col = 'module_id' if 'module_id' in dfc.columns else ('module' if 'module' in dfc.columns else None)
    lab_col = 'label' if 'label' in dfc.columns else None
    if lab_col is None or mod_col is None:
        return DEFAULT_MODULES.copy()
    return {str(row[lab_col]): int(row[mod_col]) for _, row in dfc.iterrows()}

def load_panels(p_i: Path, p_n: Path):
    pi = pd.read_csv(p_i)
    pn = pd.read_csv(p_n)
    pi = ensure_period_time(pi)
    pn = ensure_period_time(pn)
    # suffix non-iNTS cols to avoid collision
    base_keep = set(['site','period','period_ts','country']) & set(pn.columns)
    rename = {c: f"{c}_nonints" for c in pn.columns if c not in base_keep}
    pn = pn.rename(columns=rename)
    return pi, pn

def pick_feature_list(cols: List[str], target_label: str, modules: Dict[str,int],
                      within_only: bool, max_lag: int, use_modules: bool, target_key: str) -> List[str]:
    """Always include iNTS and non-iNTS lags up to max_lag. Modules optional."""
    feats = []
    def add_if(c):
        if c in cols: feats.append(c)
    # choose pool of drugs: within module or all
    if within_only:
        mod_id = modules.get(target_label, 0)
        drug_pool = [d for d in ABX6 if modules.get(d, 0) == mod_id]
    else:
        drug_pool = ABX6
    # iNTS lags
    for a in drug_pool:
        for k in range(1, max_lag+1):
            add_if(f"{target_key}{a}_lag{k}")
    # non-iNTS lags (ALWAYS ON)
    for a in drug_pool:
        for k in range(1, max_lag+1):
            add_if(f"{target_key}{a}_lag{k}_nonints")
    # module averages (if present & requested)
    if use_modules:
        mod_cols = [c for c in cols if c.startswith('module') and any(f"lag{j}" in c for j in range(1, max_lag+1))]
        feats.extend(mod_cols)
    # site as categorical
    if 'site' in cols:
        feats.append('site')
    # de-dupe preserving order
    return list(dict.fromkeys(feats))

def build_dataset_for_drug(pi: pd.DataFrame, pn: pd.DataFrame, label: str, target: str) -> pd.DataFrame:
    df = pi.merge(pn, how='left', on=['site','period','period_ts'])
    if target.upper() == 'R':
        key = 'prev_'       # e.g., prev_l205d2
    elif target.upper() == 'I':
        key = 'prevI_'      # e.g., prevI_l205d2
    elif target.upper() == 'S':
        key = 'prevS_'      # e.g., prevS_l205d2
    else:
        raise ValueError("target must be one of R, I, S")

    ycol = f"{key}{label}"
    if ycol not in df.columns:
        if target.upper() != 'R':
            raise ValueError(f"Target column {ycol} not found. Your panel may only include R (prev_*).")

    df = df.sort_values(['site','period_ts']).copy()
    base_series = df[ycol if ycol in df.columns else f"prev_{label}"]
    # target = next-month prevalence (we will *train* on delta by default)
    df['y_next'] = df.groupby('site')[base_series.name].shift(-1)
    df['prev_t'] = base_series

    return df

def key_for_target(t: str) -> str:
    t = t.upper()
    if t == 'R': return 'prev_'
    if t == 'I': return 'prevI_'
    if t == 'S': return 'prevS_'
    raise ValueError("target must be one of R, I, S")

# ---------------------- feature importance helpers ---------------------- #
def get_feature_names_from_pre(pre: ColumnTransformer) -> List[str]:
    """Extract final column names after the preprocessor (OneHot + numeric)."""
    names: List[str] = []
    for name, trans, cols in pre.transformers_:
        if name == 'remainder':
            continue
        if hasattr(trans, 'get_feature_names_out'):
            try:
                out = trans.get_feature_names_out(cols)
            except TypeError:
                out = trans.get_feature_names_out()
            names.extend(out.tolist())
        else:
            if isinstance(cols, (list, tuple)):
                names.extend(list(cols))
            else:
                names.append(cols)
    return names

def save_importances(out_path: Path, rows: List[dict]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out_path.exists():
        old = pd.read_csv(out_path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out_path, index=False)
# ----------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ints_panel', type=str, default='monthly_outputs/panel_iNTS_M.csv')
    ap.add_argument('--nonints_panel', type=str, default='monthly_outputs/panel_nonINTS_M.csv')
    ap.add_argument('--clusters', type=str, default='cluster_outputs/clusters.csv')
    ap.add_argument('--outdir', type=str, default='ts_outputs_v2')
    ap.add_argument('--drug', type=str, default='all', help='one of ABX6 or "all"')
    ap.add_argument('--target', type=str, default='R', choices=['R','I','S'])
    ap.add_argument('--max_lag', type=int, default=2)
    ap.add_argument('--within_module_only', action='store_true')
    ap.add_argument('--use_modules', action='store_true')
    ap.add_argument('--test_frac', type=float, default=0.2)
    # target_mode default = 'delta' (we still OUTPUT next-month LEVEL)
    ap.add_argument('--target_mode', choices=['level','delta'], default='delta',
                    help="Train on 'level' (y_next) or 'delta' (y_next - prev_t). Output is always next-month LEVEL.")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    p_i = Path(args.ints_panel); p_n = Path(args.nonints_panel)
    if not p_i.exists() or not p_n.exists():
        print(f"[ERROR] Missing panels. ints_panel={p_i} nonints_panel={p_n}", file=sys.stderr); sys.exit(2)

    pi, pn = load_panels(p_i, p_n)
    modules = load_clusters(Path(args.clusters)) if args.clusters else DEFAULT_MODULES.copy()

    labels = ABX6 if args.drug == 'all' else [args.drug]

    rows_overall, rows_site = [], []
    configs_used = set()
    imp_rows_all: List[dict] = []

    for lab in labels:
        try:
            df = build_dataset_for_drug(pi, pn, lab, args.target)
        except Exception as e:
            print(f"[WARN] Skipping {lab}: {e}")
            continue

        # derive lags up to max_lag for iNTS and non-iNTS *for the chosen target key*
        tkey = key_for_target(args.target)
        base = tkey + lab
        base_non = base + "_nonints"
        df = df.sort_values(['site','period_ts'])
        for k in range(1, args.max_lag+1):
            col = f"{base}_lag{k}"
            if col not in df.columns:
                df[col] = df.groupby('site')[base].shift(k)
            coln = f"{col}_nonints"
            if base_non in df.columns and coln not in df.columns:
                df[coln] = df.groupby('site')[base_non].shift(k)

        # Split by time (no leakage)
        te_mask = time_split_mask(df, test_frac=args.test_frac)
        tr_mask = ~te_mask
        keep = df['y_next'].notna() & df['prev_t'].notna()
        tr_mask = tr_mask & keep; te_mask = te_mask & keep
        if te_mask.sum() == 0 or tr_mask.sum() == 0:
            print(f"[WARN] Not enough data for {lab} ({args.target}); skipping.")
            continue

        # Configs: baseline, ridge_nonints1_mods*, hgb_nonints1_mods*
        configs = [('baseline', {'model':'baseline','use_modules':False,'within_only':args.within_module_only})]
        model_names = ['ridge','hgb']
        for m in model_names:
            for mods in ([False, True] if args.use_modules else [False]):
                cname = f"{m}_nonints1_mods{int(mods)}"
                configs.append((cname, {'model':m,'use_modules':mods,'within_only':args.within_module_only}))

        cols = df.columns.tolist()

        for name, opt in configs:
            configs_used.add(name)
            if opt['model'] == 'baseline':
                # persistence baseline stays the same
                prev_tr = df.loc[tr_mask, 'prev_t'].values
                prev_te = df.loc[te_mask, 'prev_t'].values
                y_hat_tr = prev_tr
                y_hat_te = prev_te
                feat_names = []
                pipe = None
            else:
                feats = pick_feature_list(cols, lab, modules, opt['within_only'],
                                          args.max_lag, opt['use_modules'], tkey)
                cat = [c for c in ['site'] if c in feats]
                num = [c for c in feats if c not in cat]
                steps = []
                if len(cat) > 0:
                    steps.append(('cat', make_ohe(), cat))
                if len(num) > 0:
                    steps.append(('num', SimpleImputer(strategy='median'), num))
                pre = ColumnTransformer(steps)
                est = RidgeCV(alphas=[0.1,1.0,10.0]) if opt['model']=='ridge' else HistGradientBoostingRegressor(random_state=0)
                pipe = Pipeline([('pre', pre), ('est', est)])

                Xtr = df.loc[tr_mask, feats]
                Xte = df.loc[te_mask, feats]
                prev_tr = df.loc[tr_mask, 'prev_t'].values
                prev_te = df.loc[te_mask, 'prev_t'].values

                # TRAINING TARGET: DELTA by default (still output next-month level)
                if args.target_mode == 'delta':
                    ytr = (df.loc[tr_mask, 'y_next'].values - prev_tr)
                    yte = (df.loc[te_mask, 'y_next'].values - prev_te)
                else:
                    ytr = df.loc[tr_mask, 'y_next'].values
                    yte = df.loc[te_mask, 'y_next'].values

                pipe.fit(Xtr, ytr)
                pred_tr = pipe.predict(Xtr)
                pred_te = pipe.predict(Xte)

                # Reconstruct next-month LEVEL if we trained on Δ
                if args.target_mode == 'delta':
                    y_hat_tr = prev_tr + pred_tr
                    y_hat_te = prev_te + pred_te
                else:
                    y_hat_tr = pred_tr
                    y_hat_te = pred_te

                feat_names = get_feature_names_from_pre(pipe.named_steps['pre'])

                # ---------- Feature importance export ----------
                # A) Ridge: signed coefficients
                if opt['model'] == 'ridge':
                    coefs = pipe.named_steps['est'].coef_.ravel()
                    for f, c in zip(feat_names, coefs):
                        imp_rows_all.append({
                            'label': lab,
                            'label_name': LABEL_MAP.get(lab, lab),
                            'config': name, 'model': opt['model'],
                            'use_nonints': True, 'use_modules': opt['use_modules'],
                            'max_lag': args.max_lag, 'feature': f,
                            'importance_type': 'ridge_coef',
                            'importance': abs(float(c)),  # for ranking
                            'signed_coef': float(c)
                        })
                else:
                    # HistGradientBoostingRegressor has no feature_importances_.
                    # We rely on permutation_importance below (model-agnostic).
                    pass

                # B) Permutation importance on TEST split (with the training target)
                try:
                    perm = permutation_importance(pipe, Xte, yte, n_repeats=10, random_state=0, scoring=None)
                    for f, m in zip(feat_names, perm.importances_mean):
                        imp_rows_all.append({
                            'label': lab,
                            'label_name': LABEL_MAP.get(lab, lab),
                            'config': name, 'model': opt['model'],
                            'use_nonints': True, 'use_modules': opt['use_modules'],
                            'max_lag': args.max_lag, 'feature': f,
                            'importance_type': 'perm_importance',
                            'importance': float(m), 'signed_coef': np.nan
                        })
                except Exception:
                    pass
                # ---------- end feature importance export ----------

            # Clamp and score (ALWAYS on LEVEL vs truth)
            y_hat_tr = clamp01(np.asarray(y_hat_tr))
            y_hat_te = clamp01(np.asarray(y_hat_te))

            y_tr_level = df.loc[tr_mask, 'y_next'].values
            y_te_level = df.loc[te_mask, 'y_next'].values

            mae = mean_absolute_error(y_te_level, y_hat_te)
            rmse = float(np.sqrt(mean_squared_error(y_te_level, y_hat_te)))
            r2 = r2_score(y_te_level, y_hat_te) if len(np.unique(y_te_level)) > 1 else np.nan
            dmet = direction_metrics(y_te_level, prev_te, y_hat_te, eps=0.005)

            rows_overall.append({
                'label': lab, 'label_name': LABEL_MAP.get(lab, lab),
                'target': args.target, 'config': name, 'model': opt['model'],
                'within_only': opt.get('within_only', False),
                'use_nonints': True, 'use_modules': opt['use_modules'],
                'max_lag': args.max_lag, 'target_mode': args.target_mode,
                'n_train': int(tr_mask.sum()), 'n_test': int(te_mask.sum()),
                'MAE': float(mae), 'RMSE': float(rmse), 'R2': float(r2),
                'dir_acc': dmet.get('dir_acc'), 'recall_up': dmet.get('recall_up'), 'recall_down': dmet.get('recall_down')
            })

            # by-site metrics on LEVEL
            te_df = df.loc[te_mask, ['site','y_next','prev_t']].copy()
            te_df['y_hat'] = y_hat_te
            for site, g in te_df.groupby('site'):
                mae_s = mean_absolute_error(g['y_next'], g['y_hat'])
                rmse_s = float(np.sqrt(mean_squared_error(g['y_next'], g['y_hat'])))
                r2_s = r2_score(g['y_next'], g['y_hat']) if len(np.unique(g['y_next'])) > 1 else np.nan
                dm = direction_metrics(g['y_next'].values, g['prev_t'].values, g['y_hat'].values, eps=0.005)
                rows_site.append({
                    'label': lab, 'label_name': LABEL_MAP.get(lab, lab),
                    'target': args.target, 'config': name, 'site': site,
                    'n_test': int(len(g)), 'MAE': float(mae_s), 'RMSE': float(rmse_s), 'R2': float(r2_s),
                    'dir_acc': dm.get('dir_acc'), 'recall_up': dm.get('recall_up'), 'recall_down': dm.get('recall_down'),
                    'use_nonints': True, 'use_modules': opt['use_modules'], 'max_lag': args.max_lag,
                    'target_mode': args.target_mode
                })

    # save metrics
    out_overall = Path(args.outdir) / 'metrics_overall.csv'
    out_site = Path(args.outdir) / 'metrics_by_site.csv'
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_overall).to_csv(out_overall, index=False)
    pd.DataFrame(rows_site).to_csv(out_site, index=False)

    # save feature importances (if any)
    if imp_rows_all:
        save_importances(Path(args.outdir) / 'feature_importance.csv', imp_rows_all)

    with open(Path(args.outdir) / 'config_log.txt', 'w') as f:
        f.write(str(vars(args)) + '\n')

    print("Wrote:")
    print(" ", out_overall.resolve())
    print(" ", out_site.resolve())
    if imp_rows_all:
        print(" ", (Path(args.outdir) / 'feature_importance.csv').resolve())
    print(" ", (Path(args.outdir) / 'config_log.txt').resolve())
    print("\nConfigs evaluated (unique):")
    for c in sorted(set([r['config'] for r in rows_overall])):
        print(" -", c)

if __name__ == '__main__':
    main()
