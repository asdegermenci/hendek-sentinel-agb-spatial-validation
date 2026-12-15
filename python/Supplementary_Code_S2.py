"""
SUPPLEMENTARY CODE S2 (Python)

Post-processing of the pooled out-of-fold (OOF) predictions exported by
Supplementary Code S1 (Google Earth Engine). Steps that cannot be run in GEE:

1. Paired bootstrap of pooled spatial-CV R2 and of the RF-GBT difference
   (2,000 resamples of plots with replacement; 95% percentile intervals).
   The intervals treat plots as independent units.
2. Moran's I of signed OOF residuals: 8 nearest neighbours (row-standardised
   weights), 999 permutations; 1 km and 2 km distance bands as sensitivity checks.
3. Ordinary Kriging (spherical variogram) of absolute OOF residuals; descriptive
   error surfaces, not formal prediction intervals, clamped at the 99th
   percentile for display.
4. RMSE by plot-area class with bootstrap intervals (Supplementary Table S1).
5. Kruskal-Wallis test and OLS of absolute error on plot-area class (Table S1 note).

R2 is 1 - SSE/SST (R2_MODE = 'sse_sst', as in the manuscript); set
R2_MODE = 'pearson' for the squared correlation.

Input:  Hendek_Spatial5Fold_RF_Pooled_OOF_preds.csv and
        Hendek_Spatial5Fold_GBT_Pooled_OOF_preds.csv (Code S1, Section 19)
Output: console summary; kriged surfaces Hendek_Spatial5Fold_Kriged_AbsError_<model>.asc
Requirements: numpy, pandas, scipy (steps 1-2, 4-5); pykrige (step 3, optional);
              statsmodels (OLS in step 5, optional)
Usage: python Supplementary_Code_S2.py (run in the folder holding the two CSV files)
"""
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.spatial import cKDTree

# ----
# Parameters
# ----
PREFIX = 'Hendek_Spatial5Fold'  # must equal drivePrefix in Code S1
RF_CSV = f'{PREFIX}_RF_Pooled_OOF_preds.csv'
GBT_CSV = f'{PREFIX}_GBT_Pooled_OOF_preds.csv'
SEED = 42
N_BOOT = 2000
K_NEIGHBOURS = 8
N_PERM = 999
DISTANCE_BANDS_M = (1000, 2000)
R2_MODE = 'sse_sst'  # 'sse_sst' = 1 - SSE/SST (manuscript) | 'pearson' = squared correlation

# Kriging (descriptive error surfaces)
VARIOGRAM_MODEL = 'spherical'
GRID_CELL_M = 250
N_CLOSEST = 50  # moving-window kriging for speed
RUN_KRIGING = True

# ----
# Load and align the two OOF tables
# ----
KEYS = ['X_utm', 'Y_utm', 'observed_Mg_ha', 'fold']


def load(path):
    df = pd.read_csv(path)
    return df.sort_values(KEYS).reset_index(drop=True)


rf, gbt = load(RF_CSV), load(GBT_CSV)
assert len(rf) == len(gbt), 'RF and GBT files contain different numbers of plots'
assert np.allclose(rf['observed_Mg_ha'], gbt['observed_Mg_ha']), 'Plots are not aligned'
assert np.allclose(rf[['X_utm', 'Y_utm']], gbt[['X_utm', 'Y_utm']]), 'Plot coordinates are not aligned'
assert (rf['fold'].to_numpy() == gbt['fold'].to_numpy()).all(), 'Fold labels are not aligned'

obs = rf['observed_Mg_ha'].to_numpy()
pred = {'RF': rf['predicted_Mg_ha'].to_numpy(), 'GBT': gbt['predicted_Mg_ha'].to_numpy()}
resid = {'RF': rf['residual_Mg_ha'].to_numpy(), 'GBT': gbt['residual_Mg_ha'].to_numpy()}
xy = rf[['X_utm', 'Y_utm']].to_numpy(dtype=float)  # float: required by the kriging grid
n = len(obs)


def r2(o, p):
    if R2_MODE == 'pearson':
        return np.corrcoef(o, p)[0, 1] ** 2
    return 1.0 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


# ----
# 1. Paired bootstrap (the same resampled plots are used for RF and GBT)
# ----
rng = np.random.default_rng(SEED)
idx = rng.integers(0, n, size=(N_BOOT, n))
boot = {m: np.array([r2(obs[i], pred[m][i]) for i in idx]) for m in ('RF', 'GBT')}
delta = boot['GBT'] - boot['RF']  # GBT - RF
d_obs = r2(obs, pred['GBT']) - r2(obs, pred['RF'])


def ci(x):
    return np.percentile(x, [2.5, 97.5])


print(f'n = {n}, R2 definition = {R2_MODE}')
for m in ('RF', 'GBT'):
    lo, hi = ci(boot[m])
    print(f'{m}: pooled spatial-CV R2 = {r2(obs, pred[m]):.3f} (95% CI [{lo:.3f} to {hi:.3f}])')
lo, hi = ci(delta)
print(f'Delta R2 (GBT - RF) = {d_obs:.3f} (95% CI [{lo:.3f} to {hi:.3f}])')


# ----
# 2. Moran's I of signed out-of-fold residuals
# ----
def knn_weights(coords, k):
    n_pts = len(coords)
    tree = cKDTree(coords)
    nbr = tree.query(coords, k=k + 1)[1]
    # drop the point itself; if duplicates push it out of the list, drop the farthest instead
    is_self = nbr == np.arange(n_pts)[:, None]
    keep = np.ones_like(nbr, dtype=bool)
    keep[is_self] = False
    keep[~is_self.any(axis=1), -1] = False
    nbr = nbr[keep].reshape(n_pts, k)
    rows = np.repeat(np.arange(n_pts), k)
    return sparse.csr_matrix((np.full(rows.size, 1.0 / k), (rows, nbr.ravel())),
                             shape=(n_pts, n_pts))


def band_weights(coords, radius):
    tree = cKDTree(coords)
    rows, cols = [], []
    for i, js in enumerate(tree.query_ball_point(coords, radius)):
        ja = [j for j in js if j != i]
        rows += [i] * len(ja)
        cols += ja
    w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(len(coords), len(coords)))
    deg = np.asarray(w.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0  # isolates keep zero rows
    return sparse.diags(1.0 / deg) @ w


def morans_i(z, w):
    z = z - z.mean()
    return (len(z) / w.sum()) * (z @ (w @ z)) / (z @ z)


def moran_test(z, w, n_perm, rng):
    i_obs = morans_i(z, w)
    perm = np.array([morans_i(rng.permutation(z), w) for _ in range(n_perm)])
    p = (1 + np.sum(perm >= i_obs)) / (n_perm + 1)  # one-sided, positive autocorrelation
    return i_obs, p


weights = {f'{K_NEIGHBOURS} nearest neighbours': knn_weights(xy, K_NEIGHBOURS)}
for r in DISTANCE_BANDS_M:
    weights[f'distance band {r / 1000:g} km'] = band_weights(xy, r)

rng = np.random.default_rng(SEED)
for label, w in weights.items():
    for m in ['RF', 'GBT']:
        i_obs, p = moran_test(resid[m], w, N_PERM, rng)
        print(f"Moran's I ({label}, {m}) = {i_obs:.3f}, p = {p:.3f}")

# ----
# 3. Ordinary Kriging of absolute OOF residuals (descriptive error surfaces)
# ----
if RUN_KRIGING:
    from pykrige.ok import OrdinaryKriging

    gx = np.arange(xy[:, 0].min(), xy[:, 0].max() + GRID_CELL_M, GRID_CELL_M)
    gy = np.arange(xy[:, 1].min(), xy[:, 1].max() + GRID_CELL_M, GRID_CELL_M)
    for m in ['RF', 'GBT']:
        abs_err = np.abs(resid[m])
        ok = OrdinaryKriging(xy[:, 0], xy[:, 1], abs_err,
                             variogram_model=VARIOGRAM_MODEL, verbose=False)
        # Fitted variogram parameters: [partial sill, range (m), nugget]
        print(f'Kriging {m}: {VARIOGRAM_MODEL} model (psill, range, nugget) = ',
              np.round(ok.variogram_model_parameters, 2))
        z, _ = ok.execute('grid', gx, gy, backend='loop', n_closest_points=N_CLOSEST)
        z = np.ma.filled(z, np.nan).astype(float)
        p99 = np.nanpercentile(z, 99)
        z_clamped = np.minimum(z, p99)  # for visualisation only
        z_out = np.where(np.isnan(z_clamped), -9999, z_clamped)
        header = (f'ncols {len(gx)}\n'
                  f'nrows {len(gy)}\n'
                  f'xllcorner {gx[0] - GRID_CELL_M / 2}\n'
                  f'yllcorner {gy[0] - GRID_CELL_M / 2}\n'
                  f'cellsize {GRID_CELL_M}\n'
                  'NODATA_VALUE -9999')
        # ESRI ASCII grid in the UTM CRS of the plots; clip to the study boundary in a GIS
        np.savetxt(f'{PREFIX}_Kriged_AbsError_{m}.asc', np.flipud(z_out),
                   header=header, comments='', fmt='%.3f')
        print(f'Kriged absolute error [{m}]: P99 = {p99:.2f} Mg/ha (used as display clamp)')

# ----
# 4. RMSE by plot-area class with bootstrap intervals (Supplementary Table S1)
# ----
# Note: plots are resampled independently within each class (no spatial blocks),
# so these intervals may be narrower than spatially dependent data would justify.
print('\nPlot-area classes (95% percentile bootstrap of RMSE; plots resampled within class):')
rng_area = np.random.default_rng(SEED)
for label, df in [('RF', rf), ('GBT', gbt)]:
    for area, g in df.groupby('Sample_Area_m2'):
        e = g['residual_Mg_ha'].to_numpy()
        idx_a = rng_area.integers(0, len(e), (N_BOOT, len(e)))
        boot_rmse = np.sqrt((e[idx_a] ** 2).mean(axis=1))
        lo, hi = np.percentile(boot_rmse, [2.5, 97.5])
        r2_area = r2(g['observed_Mg_ha'].to_numpy(), g['predicted_Mg_ha'].to_numpy())
        print(f'{label} | {int(area)} m2 (n={len(e)}): '
              f'mean observed AGB = {g["observed_Mg_ha"].mean():.1f}, '
              f'RMSE = {np.sqrt((e ** 2).mean()):.1f} ({lo:.1f}-{hi:.1f}), '
              f'bias = {e.mean():.1f}, R2 = {r2_area:.2f}')

# ----
# 5. Kruskal-Wallis and OLS of absolute error (Supplementary Table S1 note)
# ----
print('\nAbsolute error vs plot-area class:')
for label, df in [('RF', rf), ('GBT', gbt)]:
    df = df.copy()
    df['abs_err'] = df['residual_Mg_ha'].abs()
    groups = [g['abs_err'].to_numpy() for _, g in df.groupby('Sample_Area_m2')]
    h, p = stats.kruskal(*groups)
    print(f'{label}: Kruskal-Wallis H = {h:.2f}, p = {p:.3f}')
    try:
        import statsmodels.formula.api as smf
        fit = smf.ols('abs_err ~ C(Sample_Area_m2) + observed_Mg_ha + C(fold)', data=df).fit()
        for term in fit.params.index:
            if 'Sample_Area_m2' in term:
                print(f'  {term}: coef = {fit.params[term]:+.2f} Mg/ha, p = {fit.pvalues[term]:.3f}')
    except ImportError:
        print('  statsmodels not installed: OLS skipped')
