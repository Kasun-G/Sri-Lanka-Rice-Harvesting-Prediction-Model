"""
Sri Lanka Paddy Yield Prediction
=================================
Decision Tree  — baseline model
XGBoost        — primary model

Input  : Yield_Prediction_Dataset.xlsx  (ML_Prediction_Dataset sheet)
Target : Yield_Kg_per_Ha  (kg/ha)

Dataset: 150 rows (147 with valid yield), 24 districts, 6 seasons (2021-2023)
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.tree           import DecisionTreeRegressor, plot_tree
from sklearn.preprocessing  import LabelEncoder
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict
from sklearn.metrics        import mean_absolute_error, mean_squared_error, r2_score
try:
    from sklearn.metrics import root_mean_squared_error as _rmse_fn
except ImportError:
    def _rmse_fn(y_true, y_pred): return mean_squared_error(y_true, y_pred) ** 0.5

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    print("xgboost not installed. Run:  pip install xgboost")
    XGB_OK = False

DATA_FILE = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/Yield_Prediction_Dataset.xlsx"
OUT_FILE  = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/Model_Results.xlsx"
PLOTS_DIR = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/"

RANDOM   = 42
CV_FOLDS = 5

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  Sri Lanka Paddy Yield Prediction Model")
print("=" * 65)
print("\n[1] Loading data...")

wb  = openpyxl.load_workbook(DATA_FILE, read_only=True, data_only=True)
ws  = wb['ML_Prediction_Dataset']
rows = list(ws.iter_rows(values_only=True))
cols = [str(c or '').strip() for c in rows[0]]
df = pd.DataFrame(rows[1:], columns=cols)
wb.close()

def to_num(x):
    try:
        if x is None or str(x).strip() in ['','None','NA','..', '-']: return np.nan
        return float(str(x).replace(',',''))
    except: return np.nan

for c in df.columns:
    if c not in ['District','Nearest_Station','Season','Agricultural_Year']:
        df[c] = df[c].apply(to_num)

df = df[df['Yield_Kg_per_Ha'].notna()].copy()
print(f"  Loaded {len(df)} labelled samples | "
      f"{df['District'].nunique()} districts | "
      f"{df[['Season','Agricultural_Year']].drop_duplicates().shape[0]} seasons")

# ══════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
print("\n[2] Feature engineering...")

le_dist = LabelEncoder()
df['District_Enc'] = le_dist.fit_transform(df['District'])

FEATURES = [
    'Season_Encoded',
    'Year_Numeric',
    'District_Enc',
    'Seasonal_Avg_Temp_C',
    'Seasonal_Total_Rainfall_mm',
    'Seasonal_Avg_Humidity_Day',
    'Seasonal_Avg_Humidity_Night',
    'Annual_Avg_Temp_C',
    'Annual_Total_Rainfall_mm',
    'District_Total_Sown_Ha',
    'District_Harvest_Rate_Pct',
    'District_Pct_Major_Irr',
    'District_Pct_Minor_Irr',
    'District_Pct_Rainfed',
    'National_Pct_Major_Irr',
    'National_Pct_Minor_Irr',
    'National_Pct_Rainfed',
    'National_Harvest_Rate_Pct',
    'Hist_Avg_Pct_Chemical_Fert',
    'Hist_Avg_Pct_Organic_Fert',
    'Hist_Avg_Pct_Both_Fert',
]
TARGET = 'Yield_Kg_per_Ha'

X = df[FEATURES].copy()
y = df[TARGET].copy()

print(f"  Features : {len(FEATURES)}")
print(f"  Samples  : {len(y)}")
missing = X.isnull().sum()
miss_cols = missing[missing > 0]
if not miss_cols.empty:
    print("  Missing values per feature:")
    for c, n in miss_cols.items():
        print(f"    {c:<45} {n} ({100*n/len(X):.0f}%)")

# Decision Tree: impute median (sklearn cannot handle NaN)
X_dt = X.copy()
for c in X_dt.columns:
    if X_dt[c].isnull().any():
        X_dt[c].fillna(X_dt[c].median(), inplace=True)

# XGBoost handles NaN natively
X_xgb = X.copy()

# ══════════════════════════════════════════════════════════════════════
# 3. CROSS-VALIDATION HELPER
# ══════════════════════════════════════════════════════════════════════

def cv_metrics(model, Xf, yf, folds=CV_FOLDS, name='Model'):
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM)
    y_pred = cross_val_predict(model, Xf, yf, cv=kf)
    mae  = mean_absolute_error(yf, y_pred)
    rmse = _rmse_fn(yf, y_pred)
    r2   = r2_score(yf, y_pred)
    mape = 100 * np.mean(np.abs((yf - y_pred) / yf))
    print(f"\n  {name} -- {folds}-Fold CV Results:")
    print(f"    MAE   : {mae:>8.1f}  kg/ha")
    print(f"    RMSE  : {rmse:>8.1f}  kg/ha")
    print(f"    R2    : {r2:>8.3f}")
    print(f"    MAPE  : {mape:>7.1f}%")
    return y_pred, {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

# ══════════════════════════════════════════════════════════════════════
# 4. DECISION TREE (BASELINE)
# ══════════════════════════════════════════════════════════════════════
print("\n[3] Decision Tree (baseline)...")

best_depth, best_rmse_dt = 3, 1e9
depth_scores = {}
for d in range(2, 11):
    dt_try = DecisionTreeRegressor(max_depth=d, min_samples_leaf=3, random_state=RANDOM)
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM)
    scores = -cross_val_score(dt_try, X_dt, y, cv=kf,
                               scoring='neg_root_mean_squared_error')
    depth_scores[d] = scores.mean()
    if scores.mean() < best_rmse_dt:
        best_rmse_dt = scores.mean()
        best_depth   = d

print(f"  Best max_depth = {best_depth}  (RMSE={best_rmse_dt:.1f} kg/ha)")

dt_model = DecisionTreeRegressor(
    max_depth       = best_depth,
    min_samples_leaf= 3,
    random_state    = RANDOM,
)
y_pred_dt, metrics_dt = cv_metrics(dt_model, X_dt, y, name='Decision Tree')
dt_model.fit(X_dt, y)
dt_importances = pd.Series(dt_model.feature_importances_, index=FEATURES).sort_values(ascending=False)

print("\n  Decision Tree -- Top feature importances:")
for feat, imp in dt_importances.head(8).items():
    bar = 'X' * int(imp * 40)
    print(f"    {feat:<45} {imp:.3f}  {bar}")

# ══════════════════════════════════════════════════════════════════════
# 5. XGBOOST (PRIMARY)
# ══════════════════════════════════════════════════════════════════════
print("\n[4] XGBoost (primary)...")

if XGB_OK:
    best_params, best_rmse_xgb = {}, 1e9
    search_space = [
        dict(n_estimators=100, max_depth=4, learning_rate=0.1,  subsample=0.8, colsample_bytree=0.8),
        dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
        dict(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7),
        dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
        dict(n_estimators=100, max_depth=3, learning_rate=0.1,  subsample=1.0, colsample_bytree=1.0),
    ]
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM)
    for params in search_space:
        xgb_try = xgb.XGBRegressor(**params, random_state=RANDOM,
                                    tree_method='hist', verbosity=0)
        scores = -cross_val_score(xgb_try, X_xgb, y, cv=kf,
                                  scoring='neg_root_mean_squared_error')
        if scores.mean() < best_rmse_xgb:
            best_rmse_xgb = scores.mean()
            best_params   = params

    print(f"  Best params: {best_params}")
    xgb_model = xgb.XGBRegressor(**best_params, random_state=RANDOM,
                                  tree_method='hist', verbosity=0)
    y_pred_xgb, metrics_xgb = cv_metrics(xgb_model, X_xgb, y, name='XGBoost')
    xgb_model.fit(X_xgb, y)
    xgb_importances = pd.Series(xgb_model.feature_importances_, index=FEATURES).sort_values(ascending=False)

    print("\n  XGBoost -- Top feature importances:")
    for feat, imp in xgb_importances.head(8).items():
        bar = 'X' * int(imp * 40)
        print(f"    {feat:<45} {imp:.3f}  {bar}")
else:
    y_pred_xgb  = np.full(len(y), np.nan)
    metrics_xgb = {'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan, 'MAPE': np.nan}
    xgb_importances = pd.Series(dtype=float)

# ══════════════════════════════════════════════════════════════════════
# 6. COMPARISON
# ══════════════════════════════════════════════════════════════════════
print("\n[5] Model Comparison:")
print(f"  {'Metric':<12} {'Decision Tree':>18} {'XGBoost':>18}")
print(f"  {'-'*12} {'-'*18} {'-'*18}")
for m in ['MAE','RMSE','R2','MAPE']:
    unit = '%' if m == 'MAPE' else ('kg/ha' if m != 'R2' else '')
    fmt  = '.1f' if m != 'R2' else '.3f'
    print(f"  {m:<12} {metrics_dt[m]:>14{fmt}} {unit}   {metrics_xgb[m]:>14{fmt}} {unit}")

better_model = 'XGBoost' if (XGB_OK and metrics_xgb['RMSE'] < metrics_dt['RMSE']) else 'Decision Tree'
print(f"\n  -> Better model: {better_model}")

# ══════════════════════════════════════════════════════════════════════
# 7. PLOTS
# ══════════════════════════════════════════════════════════════════════
print("\n[6] Generating plots...")

MAHA_C = '#1F4E79'
YALA_C = '#375623'

fig = plt.figure(figsize=(22, 28))
fig.patch.set_facecolor('#FAFAFA')
gs = GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.38)

seasons = df['Season'].values
colors  = [MAHA_C if s == 'Maha' else YALA_C for s in seasons]

districts_ordered = sorted(df['District'].unique())
_all_dc = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
dist_color_map = {d: _all_dc[i] for i, d in enumerate(districts_ordered)}

# Actual vs Predicted — DT
ax1 = fig.add_subplot(gs[0, 0])
for d in districts_ordered:
    mask = df['District'].values == d
    ax1.scatter(y.values[mask], y_pred_dt[mask], color=dist_color_map[d],
                alpha=0.75, s=40, edgecolors='white', linewidth=0.4, label=d)
lim = (min(y.min(), y_pred_dt.min())*0.95, max(y.max(), y_pred_dt.max())*1.05)
ax1.plot(lim, lim, 'r--', lw=1.2, alpha=0.6)
ax1.set_xlim(lim); ax1.set_ylim(lim)
ax1.set_xlabel('Actual Yield (kg/ha)', fontsize=9)
ax1.set_ylabel('Predicted Yield (kg/ha)', fontsize=9)
ax1.set_title(f'Decision Tree\nActual vs Predicted  (R2={metrics_dt["R2"]:.3f})',
              fontsize=10, fontweight='bold')
ax1.legend(ncol=3, fontsize=5.5, loc='upper left', framealpha=0.88,
           handlelength=0.9, handleheight=0.9, handletextpad=0.4,
           columnspacing=0.6, labelspacing=0.2, title='Districts', title_fontsize=6)
ax1.grid(True, alpha=0.3)

# Actual vs Predicted — XGBoost
ax2 = fig.add_subplot(gs[0, 1])
if XGB_OK:
    for d in districts_ordered:
        mask = df['District'].values == d
        ax2.scatter(y.values[mask], y_pred_xgb[mask], color=dist_color_map[d],
                    alpha=0.75, s=40, edgecolors='white', linewidth=0.4, label=d)
    lim2 = (min(y.min(), y_pred_xgb.min())*0.95, max(y.max(), y_pred_xgb.max())*1.05)
    ax2.plot(lim2, lim2, 'r--', lw=1.2, alpha=0.6)
    ax2.set_xlim(lim2); ax2.set_ylim(lim2)
    ax2.legend(ncol=3, fontsize=5.5, loc='upper left', framealpha=0.88,
               handlelength=0.9, handleheight=0.9, handletextpad=0.4,
               columnspacing=0.6, labelspacing=0.2, title='Districts', title_fontsize=6)
ax2.set_xlabel('Actual Yield (kg/ha)', fontsize=9)
ax2.set_ylabel('Predicted Yield (kg/ha)', fontsize=9)
ax2.set_title(f'XGBoost\nActual vs Predicted  (R2={metrics_xgb["R2"]:.3f})',
              fontsize=10, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Error comparison bar chart
ax3 = fig.add_subplot(gs[0, 2])
x_pos = np.arange(2)
w = 0.35
bars_dt = ax3.bar(x_pos - w/2, [metrics_dt['MAE'], metrics_dt['RMSE']],
                  w, label='Decision Tree', color=MAHA_C, alpha=0.85)
if XGB_OK:
    bars_xgb = ax3.bar(x_pos + w/2, [metrics_xgb['MAE'], metrics_xgb['RMSE']],
                       w, label='XGBoost', color=YALA_C, alpha=0.85)
ax3.set_xticks(x_pos); ax3.set_xticklabels(['MAE', 'RMSE'], fontsize=9)
ax3.set_ylabel('Error (kg/ha)', fontsize=9)
ax3.set_title('Model Error Comparison\n(lower is better)', fontsize=10, fontweight='bold')
ax3.legend(fontsize=8)
for bar in bars_dt:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
             f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=8)
if XGB_OK:
    for bar in bars_xgb:
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                 f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=8)
ax3.grid(True, alpha=0.3, axis='y')

# DT Feature Importance
ax4 = fig.add_subplot(gs[1, :2])
top12_dt = dt_importances.head(12)
bar_c_dt = [MAHA_C if v > 0.05 else '#5B9BD5' for v in top12_dt.values]
ax4.barh(range(len(top12_dt)), top12_dt.values[::-1], color=bar_c_dt[::-1], alpha=0.85)
ax4.set_yticks(range(len(top12_dt)))
ax4.set_yticklabels([f.replace('_',' ') for f in top12_dt.index[::-1]], fontsize=8)
ax4.set_xlabel('Importance', fontsize=9)
ax4.set_title('Decision Tree -- Feature Importances (Top 12)', fontsize=10, fontweight='bold')
for i, v in enumerate(top12_dt.values[::-1]):
    ax4.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=7.5)
ax4.grid(True, alpha=0.3, axis='x')

# XGBoost Feature Importance
ax5 = fig.add_subplot(gs[1, 2])
if XGB_OK:
    top12_xgb = xgb_importances.head(12)
    ax5.barh(range(len(top12_xgb)), top12_xgb.values[::-1], color=YALA_C, alpha=0.8)
    ax5.set_yticks(range(len(top12_xgb)))
    ax5.set_yticklabels([f.replace('_',' ') for f in top12_xgb.index[::-1]], fontsize=8)
    ax5.set_xlabel('Importance', fontsize=9)
    ax5.set_title('XGBoost -- Feature Importances (Top 12)', fontsize=10, fontweight='bold')
    for i, v in enumerate(top12_xgb.values[::-1]):
        ax5.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=7.5)
    ax5.grid(True, alpha=0.3, axis='x')

# Residuals — DT
ax6 = fig.add_subplot(gs[2, 0])
res_dt = y - y_pred_dt
for d in districts_ordered:
    mask = df['District'].values == d
    ax6.scatter(y_pred_dt[mask], res_dt.values[mask], color=dist_color_map[d],
                alpha=0.75, s=35, edgecolors='white', linewidth=0.4, label=d)
ax6.axhline(0, color='red', linestyle='--', lw=1.2, alpha=0.7)
ax6.set_xlabel('Predicted Yield (kg/ha)', fontsize=9)
ax6.set_ylabel('Residual (kg/ha)', fontsize=9)
ax6.set_title('Decision Tree -- Residuals', fontsize=10, fontweight='bold')
ax6.legend(ncol=3, fontsize=5.5, loc='upper left', framealpha=0.88,
           handlelength=0.9, handleheight=0.9, handletextpad=0.4,
           columnspacing=0.6, labelspacing=0.2, title='Districts', title_fontsize=6)
ax6.grid(True, alpha=0.3)

# Residuals — XGBoost
ax7 = fig.add_subplot(gs[2, 1])
if XGB_OK:
    res_xgb = y - y_pred_xgb
    for d in districts_ordered:
        mask = df['District'].values == d
        ax7.scatter(y_pred_xgb[mask], res_xgb.values[mask], color=dist_color_map[d],
                    alpha=0.75, s=35, edgecolors='white', linewidth=0.4, label=d)
    ax7.axhline(0, color='red', linestyle='--', lw=1.2, alpha=0.7)
    ax7.set_xlabel('Predicted Yield (kg/ha)', fontsize=9)
    ax7.set_ylabel('Residual (kg/ha)', fontsize=9)
    ax7.set_title('XGBoost -- Residuals', fontsize=10, fontweight='bold')
    ax7.legend(ncol=3, fontsize=5.5, loc='upper left', framealpha=0.88,
               handlelength=0.9, handleheight=0.9, handletextpad=0.4,
               columnspacing=0.6, labelspacing=0.2, title='Districts', title_fontsize=6)
    ax7.grid(True, alpha=0.3)

# Yield distribution
ax8 = fig.add_subplot(gs[2, 2])
for s, c in [('Maha', MAHA_C), ('Yala', YALA_C)]:
    ax8.hist(y[df['Season']==s], bins=12, color=c, alpha=0.65,
             label=s, edgecolor='white', linewidth=0.5)
ax8.set_xlabel('Yield (kg/ha)', fontsize=9)
ax8.set_ylabel('Count', fontsize=9)
ax8.set_title('Yield Distribution by Season', fontsize=10, fontweight='bold')
ax8.legend(fontsize=8)
ax8.grid(True, alpha=0.3, axis='y')

# District average yield
ax9 = fig.add_subplot(gs[3, :])
dist_avg = df.groupby('District')['Yield_Kg_per_Ha'].mean().sort_values(ascending=False)
bar_c9 = [MAHA_C if v >= dist_avg.mean() else '#5B9BD5' for v in dist_avg.values]
ax9.bar(range(len(dist_avg)), dist_avg.values, color=bar_c9, alpha=0.85,
        edgecolor='white', linewidth=0.4)
ax9.set_xticks(range(len(dist_avg)))
ax9.set_xticklabels(dist_avg.index, rotation=45, ha='right', fontsize=7.5)
ax9.axhline(dist_avg.mean(), color='red', linestyle='--', lw=1.3, alpha=0.7)
ax9.set_ylabel('Average Yield (kg/ha)', fontsize=9)
ax9.set_title(f'Average Paddy Yield by District  (mean={dist_avg.mean():.0f} kg/ha)',
              fontsize=10, fontweight='bold')
ax9.legend(handles=[mpatches.Patch(color=MAHA_C,  label='Above average'),
                    mpatches.Patch(color='#5B9BD5', label='Below average')], fontsize=8)
ax9.grid(True, alpha=0.3, axis='y')

plt.suptitle("Sri Lanka Paddy Yield Prediction -- Decision Tree vs XGBoost\n"
             "6 Seasons: Maha 2020/21 to Yala 2023  |  24 Districts  |  147 Labelled Samples",
             fontsize=13, fontweight='bold', y=0.995)

plot_path = PLOTS_DIR + "Model_Analysis.png"
plt.savefig(plot_path, dpi=150, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print(f"  Saved: {plot_path}")

# ── Separate figure: district-coloured Actual vs Predicted & Residuals ──────
fig2, axes2 = plt.subplots(2, 2, figsize=(18, 14))
fig2.patch.set_facecolor('#FAFAFA')
fig2.subplots_adjust(hspace=0.38, wspace=0.32)

_legend_kw = dict(ncol=3, fontsize=6, loc='upper left', framealpha=0.88,
                  handlelength=0.9, handleheight=0.9, handletextpad=0.4,
                  columnspacing=0.6, labelspacing=0.25,
                  title='Districts', title_fontsize=6.5)

for d in districts_ordered:
    mask = df['District'].values == d
    c = dist_color_map[d]
    # AvP – DT
    axes2[0, 0].scatter(y.values[mask], y_pred_dt[mask], color=c,
                        alpha=0.8, s=55, edgecolors='white', linewidth=0.5, label=d)
    # AvP – XGB
    if XGB_OK:
        axes2[0, 1].scatter(y.values[mask], y_pred_xgb[mask], color=c,
                            alpha=0.8, s=55, edgecolors='white', linewidth=0.5, label=d)
    # Residuals – DT
    axes2[1, 0].scatter(y_pred_dt[mask], res_dt.values[mask], color=c,
                        alpha=0.8, s=55, edgecolors='white', linewidth=0.5, label=d)
    # Residuals – XGB
    if XGB_OK:
        axes2[1, 1].scatter(y_pred_xgb[mask], res_xgb.values[mask], color=c,
                            alpha=0.8, s=55, edgecolors='white', linewidth=0.5, label=d)

lim_a  = (min(y.min(), y_pred_dt.min())*0.95,  max(y.max(), y_pred_dt.max())*1.05)
lim_a2 = (min(y.min(), y_pred_xgb.min())*0.95, max(y.max(), y_pred_xgb.max())*1.05) if XGB_OK else lim_a

axes2[0, 0].plot(lim_a,  lim_a,  'r--', lw=1.2, alpha=0.6)
axes2[0, 0].set_xlim(lim_a);  axes2[0, 0].set_ylim(lim_a)
axes2[0, 0].set_xlabel('Actual Yield (kg/ha)', fontsize=10)
axes2[0, 0].set_ylabel('Predicted Yield (kg/ha)', fontsize=10)
axes2[0, 0].set_title(f'Decision Tree — Actual vs Predicted\nR² = {metrics_dt["R2"]:.3f}', fontsize=11, fontweight='bold')
axes2[0, 0].legend(**_legend_kw)
axes2[0, 0].grid(True, alpha=0.3)

if XGB_OK:
    axes2[0, 1].plot(lim_a2, lim_a2, 'r--', lw=1.2, alpha=0.6)
    axes2[0, 1].set_xlim(lim_a2); axes2[0, 1].set_ylim(lim_a2)
axes2[0, 1].set_xlabel('Actual Yield (kg/ha)', fontsize=10)
axes2[0, 1].set_ylabel('Predicted Yield (kg/ha)', fontsize=10)
axes2[0, 1].set_title(f'XGBoost — Actual vs Predicted\nR² = {metrics_xgb["R2"]:.3f}', fontsize=11, fontweight='bold')
if XGB_OK:
    axes2[0, 1].legend(**_legend_kw)
axes2[0, 1].grid(True, alpha=0.3)

axes2[1, 0].axhline(0, color='red', linestyle='--', lw=1.2, alpha=0.7)
axes2[1, 0].set_xlabel('Predicted Yield (kg/ha)', fontsize=10)
axes2[1, 0].set_ylabel('Residual (kg/ha)', fontsize=10)
axes2[1, 0].set_title('Decision Tree — Residuals', fontsize=11, fontweight='bold')
axes2[1, 0].legend(**_legend_kw)
axes2[1, 0].grid(True, alpha=0.3)

if XGB_OK:
    axes2[1, 1].axhline(0, color='red', linestyle='--', lw=1.2, alpha=0.7)
axes2[1, 1].set_xlabel('Predicted Yield (kg/ha)', fontsize=10)
axes2[1, 1].set_ylabel('Residual (kg/ha)', fontsize=10)
axes2[1, 1].set_title('XGBoost — Residuals', fontsize=11, fontweight='bold')
if XGB_OK:
    axes2[1, 1].legend(**_legend_kw)
axes2[1, 1].grid(True, alpha=0.3)

fig2.suptitle("Sri Lanka Paddy Yield — Actual vs Predicted & Residuals by District\n"
              "Decision Tree vs XGBoost  |  24 Districts  |  5-Fold CV Predictions",
              fontsize=13, fontweight='bold', y=1.01)

district_plot_path = PLOTS_DIR + "District_Scatter_Plots.png"
fig2.savefig(district_plot_path, dpi=150, bbox_inches='tight', facecolor='#FAFAFA')
plt.close(fig2)
print(f"  Saved: {district_plot_path}")

# Decision Tree visualization
fig_tree, ax_tree = plt.subplots(figsize=(28, 12))
fig_tree.patch.set_facecolor('#FAFAFA')
short_names = [f.replace('District_','D_').replace('National_','Nat_')
               .replace('Seasonal_','Seas_').replace('Annual_','Ann_')
               for f in FEATURES]
plot_tree(dt_model, feature_names=short_names, filled=True, rounded=True,
          ax=ax_tree, fontsize=7, max_depth=min(best_depth, 4),
          impurity=False, proportion=False)
ax_tree.set_title(f"Decision Tree Structure (max_depth={best_depth})\n"
                  "Target: Yield_Kg_per_Ha (kg/ha)", fontsize=12, fontweight='bold')
tree_path = PLOTS_DIR + "Decision_Tree_Structure.png"
plt.savefig(tree_path, dpi=120, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print(f"  Saved: {tree_path}")

# ══════════════════════════════════════════════════════════════════════
# 8. WRITE RESULTS TO EXCEL
# ══════════════════════════════════════════════════════════════════════
print("\n[7] Writing results to Excel...")

from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils  import get_column_letter

HDR_FILL = PatternFill("solid", fgColor="1F4E79")
GRN_FILL = PatternFill("solid", fgColor="375623")
RED_FILL = PatternFill("solid", fgColor="C00000")
ALT_FILL = PatternFill("solid", fgColor="EBF3FB")
ALT_GRN  = PatternFill("solid", fgColor="E2EFDA")
THICK    = PatternFill("solid", fgColor="2E4057")
HDR_FONT = Font(bold=True, color="FFFFFF", size=10)
RED_FONT = Font(bold=True, color="C00000")
THIN     = Side(style='thin', color="BFBFBF")
BORDER   = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

def hdr(ws, c, r, val, fill=None, font=HDR_FONT):
    cell = ws.cell(r, c, val)
    cell.fill = fill or HDR_FILL
    cell.font = font
    cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    cell.border = BORDER

def cel(ws, c, r, val, fill=None, font=None, align='center'):
    cl = ws.cell(r, c, val)
    if fill: cl.fill = fill
    if font: cl.font = font
    cl.alignment = Alignment(horizontal=align, vertical='center')
    cl.border = BORDER

wb_out = openpyxl.Workbook()

# Sheet 1: Predictions
ws1 = wb_out.active; ws1.title = "Predictions"
headers1 = ['District','Season','Agricultural Year',
            'Actual Yield\n(kg/ha)',
            'DT Predicted\n(kg/ha)','DT Residual\n(kg/ha)','DT |Error|\n(kg/ha)',
            'XGB Predicted\n(kg/ha)','XGB Residual\n(kg/ha)','XGB |Error|\n(kg/ha)']
fills1 = [THICK,THICK,THICK,
          PatternFill("solid",fgColor="2E4057"),
          HDR_FILL,HDR_FILL,HDR_FILL,
          GRN_FILL,GRN_FILL,GRN_FILL]
for c_idx, (h, f) in enumerate(zip(headers1, fills1), 1):
    hdr(ws1, c_idx, 1, h, fill=f)

for r_idx, (_, row) in enumerate(df.iterrows(), 2):
    i = r_idx - 2
    alt = r_idx % 2 == 0
    xgb_p = round(float(y_pred_xgb[i]), 1) if XGB_OK else 'N/A'
    xgb_r = round(float(y.iloc[i] - y_pred_xgb[i]), 1) if XGB_OK else 'N/A'
    xgb_e = round(abs(float(y.iloc[i] - y_pred_xgb[i])), 1) if XGB_OK else 'N/A'
    vals = [row['District'], row['Season'], row['Agricultural_Year'],
            round(row['Yield_Kg_per_Ha'], 1),
            round(float(y_pred_dt[i]), 1),
            round(float(y.iloc[i] - y_pred_dt[i]), 1),
            round(abs(float(y.iloc[i] - y_pred_dt[i])), 1),
            xgb_p, xgb_r, xgb_e]
    for c_idx, v in enumerate(vals, 1):
        bg = ALT_GRN if (alt and c_idx >= 8) else (ALT_FILL if alt else None)
        cel(ws1, c_idx, r_idx, v, fill=bg)

for i, w in enumerate([18,10,18,18,18,18,16,18,18,16], 1):
    ws1.column_dimensions[get_column_letter(i)].width = w
ws1.freeze_panes = 'D2'; ws1.row_dimensions[1].height = 45

# Sheet 2: Model Metrics
ws2 = wb_out.create_sheet("Model_Metrics")
for c_idx, (h, f) in enumerate(
    zip(['Metric','Description','Decision Tree','XGBoost','Better Model'],
        [THICK, THICK, HDR_FILL, GRN_FILL, PatternFill("solid",fgColor="833C00")]), 1):
    hdr(ws2, c_idx, 1, h, fill=f)

metric_rows = [
    ('MAE',  'Mean Absolute Error (kg/ha)',
     f'{metrics_dt["MAE"]:.1f}', f'{metrics_xgb["MAE"]:.1f}',
     'XGBoost' if XGB_OK and metrics_xgb['MAE'] < metrics_dt['MAE'] else 'DT'),
    ('RMSE', 'Root Mean Square Error (kg/ha)',
     f'{metrics_dt["RMSE"]:.1f}', f'{metrics_xgb["RMSE"]:.1f}',
     'XGBoost' if XGB_OK and metrics_xgb['RMSE'] < metrics_dt['RMSE'] else 'DT'),
    ('R2',   'Coefficient of Determination (higher = better)',
     f'{metrics_dt["R2"]:.3f}', f'{metrics_xgb["R2"]:.3f}',
     'XGBoost' if XGB_OK and metrics_xgb['R2'] > metrics_dt['R2'] else 'DT'),
    ('MAPE', 'Mean Absolute Percentage Error (%)',
     f'{metrics_dt["MAPE"]:.1f}%', f'{metrics_xgb["MAPE"]:.1f}%',
     'XGBoost' if XGB_OK and metrics_xgb['MAPE'] < metrics_dt['MAPE'] else 'DT'),
    ('CV Folds', f'{CV_FOLDS}-Fold Cross-Validation (shuffle, seed={RANDOM})',
     str(CV_FOLDS), str(CV_FOLDS), '--'),
    ('Samples',  'Total labelled samples', str(len(y)), str(len(y)), '--'),
    ('Features', 'Number of input features', str(len(FEATURES)), str(len(FEATURES)), '--'),
    ('NaN handling', 'How missing values are handled',
     'Median imputation', 'Native (no imputation)', '--'),
    ('DT max_depth', 'Best depth found by CV RMSE search', str(best_depth), '--', '--'),
    ('XGB best params', 'Best hyperparameters',
     '--', str(best_params) if XGB_OK else 'N/A', '--'),
]
for r_idx, row in enumerate(metric_rows, 2):
    alt = r_idx % 2 == 0
    for c_idx, val in enumerate(row, 1):
        bg = ALT_GRN if (alt and c_idx == 4) else (ALT_FILL if alt else None)
        cel(ws2, c_idx, r_idx, val, fill=bg, align='left' if c_idx == 2 else 'center')
for i, w in enumerate([14,50,20,24,16], 1):
    ws2.column_dimensions[get_column_letter(i)].width = w
ws2.row_dimensions[1].height = 35

# Sheet 3: Feature Importances
ws3 = wb_out.create_sheet("Feature_Importances")
for c_idx, (h, f) in enumerate(
    zip(['Rank','Feature','DT Importance','DT Rank','XGB Importance','XGB Rank'],
        [THICK,THICK,HDR_FILL,HDR_FILL,GRN_FILL,GRN_FILL]), 1):
    hdr(ws3, c_idx, 1, h, fill=f)
dt_rank  = {f: i+1 for i, f in enumerate(dt_importances.index)}
xgb_rank = {f: i+1 for i, f in enumerate(xgb_importances.index)} if XGB_OK else {}
for r_idx, (rank, feat) in enumerate(enumerate(dt_importances.index, 1), 2):
    alt = r_idx % 2 == 0
    xgb_imp = xgb_importances.get(feat, np.nan) if XGB_OK else np.nan
    row = [rank, feat,
           round(dt_importances[feat], 4), dt_rank.get(feat, ''),
           round(xgb_imp, 4) if not np.isnan(xgb_imp) else 'N/A',
           xgb_rank.get(feat, '')]
    for c_idx, val in enumerate(row, 1):
        bg = ALT_GRN if (alt and c_idx >= 5) else (ALT_FILL if alt else None)
        fn = Font(bold=True) if (rank <= 3 and c_idx == 2) else None
        cel(ws3, c_idx, r_idx, val, fill=bg, font=fn,
            align='left' if c_idx == 2 else 'center')
for i, w in enumerate([8,45,18,12,18,12], 1):
    ws3.column_dimensions[get_column_letter(i)].width = w
ws3.row_dimensions[1].height = 35

# Sheet 4: District Summary
ws4 = wb_out.create_sheet("District_Summary")
pivot_df = df.copy()
pivot_df['DT_Pred']  = y_pred_dt
pivot_df['XGB_Pred'] = y_pred_xgb if XGB_OK else np.nan
dist_summ = (pivot_df.groupby('District')
             .agg(Avg_Actual=('Yield_Kg_per_Ha','mean'),
                  Avg_DT=('DT_Pred','mean'),
                  Avg_XGB=('XGB_Pred','mean'),
                  Avg_Rain=('Seasonal_Total_Rainfall_mm','mean'),
                  Avg_Temp=('Seasonal_Avg_Temp_C','mean'),
                  Avg_HarvestRate=('District_Harvest_Rate_Pct','mean'),
                  Avg_Pct_Rainfed=('District_Pct_Rainfed','mean'),
                  Avg_Pct_Major=('District_Pct_Major_Irr','mean'),
                  N_Seasons=('Yield_Kg_per_Ha','count'))
             .round(1).sort_values('Avg_Actual', ascending=False).reset_index())

d_hdrs = ['District','Avg Actual\nYield (kg/ha)','Avg DT\nPred (kg/ha)',
          'Avg XGB\nPred (kg/ha)','Avg Seasonal\nRainfall (mm)',
          'Avg Seasonal\nTemp (C)','Avg Harvest\nRate (%)','Avg %\nRainfed',
          'Avg % Major\nIrrigation','Seasons\nCounted']
d_fills = [THICK,PatternFill("solid",fgColor="2E4057"),
           HDR_FILL,GRN_FILL,HDR_FILL,HDR_FILL,GRN_FILL,GRN_FILL,GRN_FILL,THICK]
for c_idx, (h, f) in enumerate(zip(d_hdrs, d_fills), 1):
    hdr(ws4, c_idx, 1, h, fill=f)
for r_idx, row in enumerate(dist_summ.itertuples(index=False), 2):
    alt = r_idx % 2 == 0
    for c_idx, val in enumerate(row, 1):
        bg = ALT_GRN if (alt and c_idx in [3,4,7,8,9]) else (ALT_FILL if alt else None)
        cel(ws4, c_idx, r_idx,
            None if (isinstance(val, float) and np.isnan(val)) else val,
            fill=bg, align='left' if c_idx == 1 else 'center')
for i, w in enumerate([18,16,16,16,18,14,14,12,18,12], 1):
    ws4.column_dimensions[get_column_letter(i)].width = w
ws4.row_dimensions[1].height = 50; ws4.freeze_panes = 'B2'

wb_out.save(OUT_FILE)
print(f"  Saved: {OUT_FILE}")

# ══════════════════════════════════════════════════════════════════════
# 9. FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  FINAL SUMMARY")
print("="*65)
print(f"\n  Dataset  : {len(y)} samples | {df['District'].nunique()} districts | 6 seasons")
print(f"  Target   : Yield_Kg_per_Ha  "
      f"(range {y.min():.0f}-{y.max():.0f} kg/ha, mean {y.mean():.0f})")
print(f"\n  {'':20} {'MAE':>10} {'RMSE':>10} {'R2':>8} {'MAPE':>8}")
print(f"  {'---'*18}")
print(f"  {'Decision Tree':20} {metrics_dt['MAE']:>9.1f} {metrics_dt['RMSE']:>9.1f} "
      f"{metrics_dt['R2']:>8.3f} {metrics_dt['MAPE']:>7.1f}%")
if XGB_OK:
    print(f"  {'XGBoost':20} {metrics_xgb['MAE']:>9.1f} {metrics_xgb['RMSE']:>9.1f} "
          f"{metrics_xgb['R2']:>8.3f} {metrics_xgb['MAPE']:>7.1f}%")
print(f"\n  Top 3 predictors (Decision Tree):")
for i, (feat, imp) in enumerate(dt_importances.head(3).items(), 1):
    print(f"    {i}. {feat}  (importance={imp:.3f})")
print(f"\n  Output files:")
print(f"    {OUT_FILE}")
print(f"    {plot_path}")
print(f"    {tree_path}")
