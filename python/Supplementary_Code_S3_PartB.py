"""
SUPPLEMENTARY CODE S3 - PART B (Python)

Support-sensitivity experiment (Supplementary Table S2).
Reads the seven CSV files exported by Supplementary Code S3, Part A and computes
- baseline performance of the support-sensitivity experiment
- Table S2a: footprint-trained models applied to alternative supports (Delta R2, 95% CI)
- Table S2b: models retrained and tested on the same alternative support (Delta R2, 95% CI)
- Table S2c: per-plot RMS change in predicted AGB (Mg ha-1) by plot area

Requirements: numpy, pandas, scikit-learn (>= 1.0)
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# ----
# Parameters
# ----
DATA_DIR = os.environ.get('S3_DATA_DIR', '.')
PREFIX = 'Hendek_SupportSensitivity'
BASELINE = 'baseline_footprint'
ALT_SUPPORTS = ['central_10m', 'window_30m',
                'shift_5m_E', 'shift_5m_W', 'shift_5m_N', 'shift_5m_S']
SHIFT_KEYS = ['shift_5m_E', 'shift_5m_W', 'shift_5m_N', 'shift_5m_S']
MODELS = ['RF', 'GBT']
PREDICTORS = ['B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'NDMI',
              'NDVI_mean', 'NDVI_max', 'VV', 'VH', 'VV_VH_ratio']
TARGET = 'AGB_Mg_ha'
ID_COLS = ['SamplePlotNo', 'FE', 'X_utm', 'Y_utm', 'Sample_Area_m2']
SEED = 42
N_BOOT = int(os.environ.get('S3_BOOT', 2000))
BLOCK_SIZE_M = 2000.0
R2_METHOD = 'sse'  # 'sse' = 1 - SSE/SST (manuscript definition) | 'pearson'

# Earth Engine smileRandomForest default: sqrt(p) variables per split.
# Note: scikit-learn bootstraps WITH replacement (max_samples = 0.632 of n),
# whereas Earth Engine draws bagFraction = 0.632 of the plots per tree without
# replacement, so the two forests are close but not identical.
RF_MAX_FEATURES = 'sqrt'

# GBT loss: Earth Engine smileGradientTreeBoost uses LeastAbsoluteDeviation by default;
# the matching scikit-learn loss is 'absolute_error' (use 'squared_error' for the
# scikit-learn default).
GBT_LOSS = os.environ.get('S3_GBT_LOSS', 'absolute_error')

# Tree size of the GBT: None limits trees only by max_leaf_nodes = 32 (as in the
# Earth Engine model). scikit-learn's default max_depth = 3 would cap trees at
# 8 leaves; set the environment variable S3_GBT_MAX_DEPTH=3 to use that instead.
depth = os.environ.get('S3_GBT_MAX_DEPTH', 'None')
GBT_MAX_DEPTH = None if depth == 'None' else int(depth)

PARTS = set(os.environ.get('S3_PARTS', 'baseline,a,b,c').split(','))


# ----
# Data loading and alignment
# ----
def load_support(name):
    df = pd.read_csv(os.path.join(DATA_DIR, f'{PREFIX}_{name}.csv'))
    df['plot_key'] = df[ID_COLS].astype(str).agg('|'.join, axis=1)
    if df['plot_key'].duplicated().any():
        raise ValueError(f'Duplicate plot keys in {name}: plots cannot be aligned unambiguously.')
    return df


def load_all():
    frames = {name: load_support(name) for name in [BASELINE] + ALT_SUPPORTS}
    for name, df in frames.items():
        print(f'{name}: {len(df)} rows')
    common = sorted(set.intersection(*[set(df['plot_key']) for df in frames.values()]))
    n_base = len(frames[BASELINE])
    if len(common) < n_base:
        print(f'WARNING: only {len(common)} of {n_base} plots have complete predictors under '
              f'all supports; all results use these common plots (baseline restated on them).')
    aligned = {}
    for name, df in frames.items():
        aligned[name] = df.set_index('plot_key').loc[common].reset_index()
    base = aligned[BASELINE]
    for name, df in aligned.items():
        assert np.allclose(df[TARGET], base[TARGET]), f'Response mismatch in {name}'
        assert (df['fold'].to_numpy() == base['fold'].to_numpy()).all(), f'Fold mismatch in {name}'
        assert np.allclose(df['Sample_Area_m2'], base['Sample_Area_m2']), f'Area mismatch in {name}'
    print(f'Plots analysed (common to all supports): {len(common)}\n')
    return aligned


# ----
# Models and metrics
# ----
def make_model(model_name):
    if model_name == 'RF':
        return RandomForestRegressor(
            n_estimators=500, min_samples_leaf=1, max_features=RF_MAX_FEATURES,
            bootstrap=True, max_samples=0.632, random_state=SEED, n_jobs=-1)
    return GradientBoostingRegressor(
        loss=GBT_LOSS, n_estimators=500, learning_rate=0.03, subsample=0.70,
        max_leaf_nodes=32, max_depth=GBT_MAX_DEPTH, random_state=SEED)


def r2_score(obs, pred):
    if R2_METHOD == 'pearson':
        return float(np.corrcoef(obs, pred)[0, 1] ** 2)
    sse = np.sum((obs - pred) ** 2)
    sst = np.sum((obs - obs.mean()) ** 2)
    return float(1.0 - sse / sst)


def oof_predict(train_df, test_dfs, model_name):
    """Spatial five-fold CV. For each fold the model is fitted once on the training
    folds of 'train_df' and used to predict the held-out plots of every data frame in
    'test_dfs' (dict name -> DataFrame, same row order). Returns dict name -> pooled
    out-of-fold predictions."""
    folds = train_df['fold'].to_numpy()
    X_tr = train_df[PREDICTORS].to_numpy()
    y_tr = train_df[TARGET].to_numpy()
    X_te = {k: df[PREDICTORS].to_numpy() for k, df in test_dfs.items()}
    out = {k: np.full(len(train_df), np.nan) for k in test_dfs}
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        model = make_model(model_name).fit(X_tr[tr], y_tr[tr])
        for k in test_dfs:
            out[k][te] = model.predict(X_te[k][te])
    assert not any(np.isnan(v).any() for v in out.values())
    return out


# ----
# Paired spatial block bootstrap
# ----
def make_bootstrap_indices(xy, block_m=BLOCK_SIZE_M, n_boot=N_BOOT, seed=SEED):
    bx = np.floor((xy[:, 0] - xy[:, 0].min()) / block_m).astype(np.int64)
    by = np.floor((xy[:, 1] - xy[:, 1].min()) / block_m).astype(np.int64)
    block_ids = bx * 1_000_000 + by
    uniq = np.unique(block_ids)
    block_idx = [np.where(block_ids == b)[0] for b in uniq]
    rng = np.random.default_rng(seed)
    n_blocks = len(block_idx)
    samples = [np.concatenate([block_idx[i] for i in rng.integers(0, n_blocks, n_blocks)])
               for _ in range(n_boot)]
    print(f'Spatial block bootstrap: {n_blocks} blocks of {block_m:.0f} m, {n_boot} resamples\n')
    return samples


def delta_r2_ci(obs, pred_base, pred_alt, boot_samples):
    d_obs = r2_score(obs, pred_alt) - r2_score(obs, pred_base)
    deltas = np.array([r2_score(obs[i], pred_alt[i]) - r2_score(obs[i], pred_base[i])
                       for i in boot_samples])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return d_obs, lo, hi


def fmt(d, lo, hi):
    return f'{d:.3f} [{lo:.3f}, {hi:.3f}]'


# ----
# Main
# ----
def main():
    dfs = load_all()
    base_df = dfs[BASELINE]
    obs = base_df[TARGET].to_numpy()
    xy = base_df[['X_utm', 'Y_utm']].to_numpy(dtype=float)
    areas = base_df['Sample_Area_m2'].to_numpy()
    boot = make_bootstrap_indices(xy)

    # Footprint-trained models: baseline + alternative supports (fitted once per fold)
    test_sets = {BASELINE: base_df, **{s: dfs[s] for s in ALT_SUPPORTS}}
    applied = {m: oof_predict(base_df, test_sets, m) for m in MODELS}
    base_pred = {m: applied[m][BASELINE] for m in MODELS}

    # Baseline performance of this implementation
    print(f'--- Baseline (footprint) performance, R2 = {R2_METHOD} ---')
    base_rows = []
    for m in MODELS:
        err = base_pred[m] - obs
        base_rows.append({'model': m, 'n': len(obs),
                          'RMSE': np.sqrt(np.mean(err ** 2)), 'MAE': np.mean(np.abs(err)),
                          'bias': np.mean(err), 'R2': r2_score(obs, base_pred[m])})
    base_tab = pd.DataFrame(base_rows)
    print(base_tab.round(3).to_string(index=False))
    base_tab.to_csv('S3_baseline_performance.csv', index=False)

    if 'a' in PARTS:
        print('\n--- Table S2a: footprint-trained model applied to alternative support ---')
        print('    (Delta R2, 95% CI)')
        rows_a = []
        for s in ALT_SUPPORTS:
            cells = [s]
            for m in MODELS:
                d, lo, hi = delta_r2_ci(obs, base_pred[m], applied[m][s], boot)
                rows_a.append({'support': s, 'model': m, 'delta_R2': d, 'ci_lo': lo, 'ci_hi': hi})
                cells.append(f'{m}: {fmt(d, lo, hi)}')
            print(' | '.join(cells))
        pd.DataFrame(rows_a).to_csv('S3_Table_S2a.csv', index=False)

    if 'b' in PARTS:
        print('\n--- Table S2b: model retrained and tested on the same alternative support ---')
        print('    (Delta R2, 95% CI)')
        rows_b = []
        for s in ALT_SUPPORTS:
            cells = [s]
            for m in MODELS:
                p_re = oof_predict(dfs[s], {'self': dfs[s]}, m)['self']
                d, lo, hi = delta_r2_ci(obs, base_pred[m], p_re, boot)
                rows_b.append({'support': s, 'model': m, 'delta_R2': d, 'ci_lo': lo, 'ci_hi': hi})
                cells.append(f'{m}: {fmt(d, lo, hi)}')
            print(' | '.join(cells))
        pd.DataFrame(rows_b).to_csv('S3_Table_S2b.csv', index=False)

    if 'c' in PARTS:
        print('\n=== Table S2c: per-plot RMS change in predicted AGB (Mg ha-1, RF / GBT) ===')
        rows_c = []
        labels = ['5 m shift', 'central pixel', '30x30 m window']
        for area in sorted(np.unique(areas)):
            mask = areas == area
            res = {}
            for m in MODELS:
                shift_sq = np.concatenate(
                    [(applied[m][k][mask] - base_pred[m][mask]) ** 2 for k in SHIFT_KEYS])
                res[m, '5 m shift'] = np.sqrt(shift_sq.mean())
                for k, label in [('central_10m', 'central pixel'),
                                 ('window_30m', '30x30 m window')]:
                    res[m, label] = np.sqrt(
                        np.mean((applied[m][k][mask] - base_pred[m][mask]) ** 2))
            for label in labels:
                rows_c.append({'plot_area_m2': area, 'n': int(mask.sum()), 'support': label,
                               'RF': res[('RF', label)], 'GBT': res[('GBT', label)]})
            print(f'{int(area)} m2 (n={int(mask.sum())}) | '
                  + ' | '.join(f'{lab}: {res[("RF", lab)]:.1f} / {res[("GBT", lab)]:.1f}'
                               for lab in labels))
        pd.DataFrame(rows_c).to_csv('S3_Table_S2c.csv', index=False)

    print('\nResults written to S3_baseline_performance.csv and S3_Table_S2a/b/c.csv')


if __name__ == '__main__':
    main()
