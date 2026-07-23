"""
Rice Yield Prediction — Sri Lanka
==================================
Models  : Decision Tree  &  XGBoost
Dataset : Training Dataset.csv
Target  : Yield_Kg_per_Ha  (kg / ha)

Workflow
--------
1.  Import libraries
2.  Load & read dataset
3.  Clean & optimise dataset
4.  Correlation / coefficient analysis
5.  Train / Validation / Test split  (65 / 15 / 20 %)
6.  Hyperparameter-tuned model training
7.  Feature importance plots
8.  Save models
9.  predict_harvest() — manual input → yield + district harvest estimate
"""

import warnings
warnings.filterwarnings('ignore')

# ─── Import Libraries ───────────────────────────────────────────────────────
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                       # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree            import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (mean_absolute_error,
                                     mean_squared_error,
                                     r2_score)
import xgboost as xgb
import joblib
import os

# -- Set base path for dataset and model files ----------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))

# ═════════════════════════════════════════════════════════════════════════════
# 2. LOAD DATASET
# ═════════════════════════════════════════════════════════════════════════════

df = pd.read_csv( os.path.join(BASE, 'Training Dataset.csv'),sep=';', decimal=',', encoding='utf-8-sig')

print(f"\n[1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"    Columns : {list(df.columns)}")

# ═════════════════════════════════════════════════════════════════════════════
# 3. CLEAN & OPTIMISE
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2] Cleaning & Optimising")

# ── Missing values ────────────────────────────────────────────────────────────
mv = df.isnull().sum()
if mv.sum() == 0:
    print("    No missing values found.")
else:
    print("    Missing values:\n", mv[mv > 0])

# ── Label-encode District ─────────────────────────────────────────────────────
le_district = LabelEncoder()
df['District_Encoded'] = le_district.fit_transform(df['District'])

# ── Derive cultivated area (Ha) from production and yield ────────────────────
#    Production_000_MT × 10^6 kg ÷ Yield_Kg_per_Ha  =  Area_Ha
df['Area_Ha'] = (df['Production_000_MT'] * 1_000_000) / df['Yield_Kg_per_Ha']

print(f"    Districts ({len(le_district.classes_)}): {list(le_district.classes_)}")
print(f"    Seasons   : {sorted(df['Season'].unique())}")
print(f"    Years     : {df['Year_Numeric'].min()} – {df['Year_Numeric'].max()}")
print(f"\n    Yield summary (Kg/Ha):")
print(df['Yield_Kg_per_Ha'].describe().rename('').to_string())
print(f"\n    Cultivated area summary (Ha):")
print(df['Area_Ha'].describe().round(0).rename('').to_string())

# ═════════════════════════════════════════════════════════════════════════════
# 4. FEATURES & TARGET
# ═════════════════════════════════════════════════════════════════════════════
FEATURES = [
    'District_Encoded',
    'Season_Encoded',           # 0 = Maha, 1 = Yala  (already numeric in CSV)
    'Year_Numeric',
    'Seasonal_Avg_Temp',
    'Seasonal_Total_Rainfall',
    'Seasonal_Avg_Humidity',
    'Annual_Avg_Temp',
    'Annual_Total_Rainfall',
    'Major_Irrigation',
    'Minor_Irrigation',
    'Rainfed',
    'Harvest_Rate',
    'Short_Grain_Red',
    'Long_Grain_Red',
    'Short_Grain_White',
    'Long_Grain_White',
]
TARGET = 'Yield_Kg_per_Ha'

LABELS = [
    'District', 'Season', 'Year',
    'Seasonal Temp', 'Seasonal Rainfall', 'Seasonal Humidity',
    'Annual Temp', 'Annual Rainfall',
    'Major Irrigation', 'Minor Irrigation', 'Rainfed',
    'Harvest Rate', 'Short Grain Red', 'Long Grain Red',
    'Short Grain White', 'Long Grain White',
]

X = df[FEATURES].copy()
y = df[TARGET].copy()

print(f"\n[3] Feature matrix : {X.shape}  |  Target : {TARGET}")

# ═════════════════════════════════════════════════════════════════════════════
# 5. CORRELATION / COEFFICIENT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print("\n[4] Correlation Analysis")

num_cols = [c for c in FEATURES if c != 'District_Encoded'] + [TARGET]
corr = df[num_cols].corr()
corr_tgt = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)

print(f"\n    Pearson r  vs  {TARGET}:")
for col, val in corr_tgt.items():
    bar = '█' * int(abs(val) * 30)
    print(f"    {col:<30} {val:+.3f}  {bar}")

# Heatmap
fig_corr, ax_corr = plt.subplots(figsize=(14, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
    center=0, linewidths=0.4, square=True,
    cbar_kws={'shrink': 0.75, 'label': 'Pearson r'},
    ax=ax_corr
)
ax_corr.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=12)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
_corr_path = os.path.join(BASE, 'correlation_heatmap.png')
plt.savefig(_corr_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n    Saved → {_corr_path}")

# ═════════════════════════════════════════════════════════════════════════════
# 6. TRAIN / VALIDATION / TEST SPLIT
# ═════════════════════════════════════════════════════════════════════════════
# Split:  65 % train  |  15 % validation  |  20 % test
X_tv, X_test, y_tv, y_test  = train_test_split(X, y, test_size=0.20,  random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.1875, random_state=42)
# 0.1875 × 0.80 = 0.15 overall

print(f"\n[5] Dataset split")
print(f"    Train      : {len(X_train):>3} samples ({len(X_train)/len(X)*100:.0f} %)")
print(f"    Validation : {len(X_val):>3} samples ({len(X_val)/len(X)*100:.0f} %)")
print(f"    Test       : {len(X_test):>3} samples ({len(X_test)/len(X)*100:.0f} %)")


# ─── helper ──────────────────────────────────────────────────────────────────
def _metrics(model, Xtr, ytr, Xv, yv, Xte, yte):
    out = {}
    for tag, Xs, ys in [('Train', Xtr, ytr), ('Val', Xv, yv), ('Test', Xte, yte)]:
        yp = model.predict(Xs)
        out[tag] = {
            'MAE':  mean_absolute_error(ys, yp),
            'RMSE': np.sqrt(mean_squared_error(ys, yp)),
            'R2':   r2_score(ys, yp),
        }
    return out

def _print_metrics(name, m):
    print(f"\n    {name} Performance:")
    print(f"    {'Metric':<8} {'Train':>10} {'Validation':>12} {'Test':>10}")
    print(f"    {'-'*43}")
    for key in ['MAE', 'RMSE', 'R2']:
        print(f"    {key:<8} "
              f"{m['Train'][key]:>10.2f} "
              f"{m['Val'][key]:>12.2f} "
              f"{m['Test'][key]:>10.2f}")

# ═════════════════════════════════════════════════════════════════════════════
# 7a. DECISION TREE  (GridSearchCV)
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6a] Training Decision Tree …")

dt_grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid={
        'max_depth':         [3, 4, 5, 6, None],
        'min_samples_split': [2, 4, 6],
        'min_samples_leaf':  [1, 2, 3],
        'criterion':         ['squared_error', 'friedman_mse'],
    },
    cv=5, scoring='neg_mean_absolute_error', n_jobs=-1,
)
dt_grid.fit(X_train, y_train)
dt_model = dt_grid.best_estimator_

print(f"    Best params : {dt_grid.best_params_}")
dt_m = _metrics(dt_model, X_train, y_train, X_val, y_val, X_test, y_test)
_print_metrics('Decision Tree', dt_m)

# ═════════════════════════════════════════════════════════════════════════════
# 7b. XGBOOST  (GridSearchCV)
# ═════════════════════════════════════════════════════════════════════════════
print("\n[6b] Training XGBoost …")

xgb_grid = GridSearchCV(
    xgb.XGBRegressor(
        objective='reg:squarederror',
        tree_method='hist',
        random_state=42,
        verbosity=0,
    ),
    param_grid={
        'n_estimators':     [100, 200, 300],
        'max_depth':        [3, 4, 5],
        'learning_rate':    [0.05, 0.1, 0.2],
        'subsample':        [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'reg_alpha':        [0, 0.1],
        'reg_lambda':       [1, 1.5],
    },
    cv=5, scoring='neg_mean_absolute_error', n_jobs=-1,
)
xgb_grid.fit(X_train, y_train)
xgb_model = xgb_grid.best_estimator_

print(f"    Best params : {xgb_grid.best_params_}")
xgb_m = _metrics(xgb_model, X_train, y_train, X_val, y_val, X_test, y_test)
_print_metrics('XGBoost', xgb_m)

# ═════════════════════════════════════════════════════════════════════════════
# 8. FEATURE IMPORTANCE
# ═════════════════════════════════════════════════════════════════════════════
print("\n[7] Feature Importance")

fig_fi, axes = plt.subplots(1, 2, figsize=(16, 6))
fig_fi.patch.set_facecolor('#FAFAFA')

for ax, model, title, color in zip(
    axes,
    [dt_model,    xgb_model],
    ['Decision Tree', 'XGBoost'],
    ['#1F4E79',   '#375623'],
):
    imp   = model.feature_importances_
    order = np.argsort(imp)
    ax.barh(
        [LABELS[i] for i in order], imp[order],
        color=color, alpha=0.85, edgecolor='white'
    )
    for i, idx in enumerate(order):
        ax.text(imp[idx] + 0.003, i, f'{imp[idx]:.3f}', va='center', fontsize=8)
    ax.set_title(f'{title}\nFeature Importance', fontsize=12, fontweight='bold')
    ax.set_xlabel('Importance Score', fontsize=9)
    ax.grid(True, alpha=0.25, axis='x')

plt.tight_layout()
_fi_path = os.path.join(BASE, 'feature_importance.png')
plt.savefig(_fi_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved → {_fi_path}")

print(f"\n    {'Feature':<22} {'DT Imp':>8} {'XGB Imp':>9}")
print(f"    {'-'*42}")
for i in np.argsort(dt_model.feature_importances_)[::-1]:
    print(f"    {LABELS[i]:<22} "
          f"{dt_model.feature_importances_[i]:>8.4f} "
          f"{xgb_model.feature_importances_[i]:>9.4f}")

# ═════════════════════════════════════════════════════════════════════════════
# 9. ACTUAL vs PREDICTED  (test set)
# ═════════════════════════════════════════════════════════════════════════════
fig_ap, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig_ap.patch.set_facecolor('#FAFAFA')

for ax, model, title, color in zip(
    axes2,
    [dt_model,    xgb_model],
    ['Decision Tree', 'XGBoost'],
    ['#1F4E79',   '#375623'],
):
    yp  = model.predict(X_test)
    lo  = min(float(y_test.min()), float(yp.min())) - 100
    hi  = max(float(y_test.max()), float(yp.max())) + 100
    ax.scatter(y_test, yp, s=70, alpha=0.75, color=color,
               edgecolors='white', linewidth=0.5, zorder=3)
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.4, label='Perfect fit')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('Actual Yield (Kg/Ha)', fontsize=9)
    ax.set_ylabel('Predicted Yield (Kg/Ha)', fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.text(0.05, 0.88,
            f"R²  = {r2_score(y_test, yp):.3f}\n"
            f"MAE = {mean_absolute_error(y_test, yp):.0f} Kg/Ha",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

fig_ap.suptitle('Actual vs Predicted — Test Set', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
_ap_path = os.path.join(BASE, 'actual_vs_predicted.png')
plt.savefig(_ap_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved → {_ap_path}")

# ═════════════════════════════════════════════════════════════════════════════
# 10. RESIDUAL PLOTS
# ═════════════════════════════════════════════════════════════════════════════
fig_res, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig_res.patch.set_facecolor('#FAFAFA')
for ax, model, title, color in zip(
    axes3,
    [dt_model,    xgb_model],
    ['Decision Tree', 'XGBoost'],
    ['#1F4E79',   '#375623'],
):
    yp  = model.predict(X_test)
    res = np.array(y_test) - yp
    ax.scatter(yp, res, s=70, alpha=0.75, color=color,
               edgecolors='white', linewidth=0.5, zorder=3)
    ax.axhline(0, color='red', linestyle='--', lw=1.3, alpha=0.7)
    ax.set_xlabel('Predicted Yield (Kg/Ha)', fontsize=9)
    ax.set_ylabel('Residual (Kg/Ha)', fontsize=9)
    ax.set_title(f'{title} — Residuals', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.25)

plt.tight_layout()
_res_path = os.path.join(BASE, 'residuals.png')
plt.savefig(_res_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"    Saved → {_res_path}")

# ═════════════════════════════════════════════════════════════════════════════
# 11. SAVE MODELS & ENCODERS
# ═════════════════════════════════════════════════════════════════════════════
joblib.dump(dt_model,    os.path.join(BASE, 'dt_yield_model.pkl'))
joblib.dump(xgb_model,   os.path.join(BASE, 'xgb_yield_model.pkl'))
joblib.dump(le_district, os.path.join(BASE, 'le_district.pkl'))
print("\n[8] Models saved:")
print(f"    dt_yield_model.pkl | xgb_yield_model.pkl | le_district.pkl")

# ═════════════════════════════════════════════════════════════════════════════
# 12. MODEL COMPARISON SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
print("\n[9] Model Comparison Summary")
print(f"\n    {'Metric':<8} {'DT-Train':>10} {'DT-Val':>8} {'DT-Test':>8} "
      f"{'XGB-Train':>11} {'XGB-Val':>9} {'XGB-Test':>9}")
print(f"    {'-'*68}")
for key in ['MAE', 'RMSE', 'R2']:
    print(f"    {key:<8} "
          f"{dt_m['Train'][key]:>10.2f} {dt_m['Val'][key]:>8.2f} {dt_m['Test'][key]:>8.2f}"
          f"  {xgb_m['Train'][key]:>11.2f} {xgb_m['Val'][key]:>9.2f} {xgb_m['Test'][key]:>9.2f}")

better = 'XGBoost' if xgb_m['Test']['R2'] > dt_m['Test']['R2'] else 'Decision Tree'
print(f"\n    Best model on test R² → {better}")


# ═════════════════════════════════════════════════════════════════════════════
# 13. INTERACTIVE PREDICTION FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def predict_harvest(
    district: str,
    season: str,
    year: int,
    seasonal_avg_temp: float,
    seasonal_total_rainfall: float,
    seasonal_avg_humidity: float,
    annual_avg_temp: float,
    annual_total_rainfall: float,
    major_irrigation: float,
    minor_irrigation: float,
    rainfed: float,
    harvest_rate: float      = None,
    short_grain_red: float   = None,
    long_grain_red: float    = None,
    short_grain_white: float = None,
    long_grain_white: float  = None,
    model_choice: str        = 'both',
) -> dict:
    """
    Predict rice yield (Kg/Ha) and expected district harvest for given inputs.

    Parameters
    ----------
    district                : District name, e.g. 'Ampara', 'Polonnaruwa'
    season                  : 'Maha' or 'Yala'
    year                    : Calendar year, e.g. 2024
    seasonal_avg_temp       : Seasonal average temperature (°C)
    seasonal_total_rainfall : Seasonal total rainfall (mm)
    seasonal_avg_humidity   : Seasonal average humidity (%)
    annual_avg_temp         : Annual average temperature (°C)
    annual_total_rainfall   : Annual total rainfall (mm)
    major_irrigation        : Major irrigation coverage (%)
    minor_irrigation        : Minor irrigation coverage (%)
    rainfed                 : Rainfed coverage (%)
                              [major + minor + rainfed should ≈ 100]
    harvest_rate            : Harvest rate (%) — uses district mean if None
    short_grain_red         : Short grain red variety share (%) — district mean if None
    long_grain_red          : Long grain red variety share (%) — district mean if None
    short_grain_white       : Short grain white variety share (%) — district mean if None
    long_grain_white        : Long grain white variety share (%) — district mean if None
    model_choice            : 'dt'  |  'xgb'  |  'both'

    Returns
    -------
    dict  {model_name: (predicted_yield_KgHa, expected_production_MT)}
    """

    known = list(le_district.classes_)
    if district not in known:
        raise ValueError(
            f"Unknown district '{district}'.\n  Valid options: {known}"
        )

    dist_enc   = int(le_district.transform([district])[0])
    season_enc = 0 if season.strip().lower() == 'maha' else 1

    # Historical slice for this district + season to fill optional inputs
    mask = (df['District'] == district) & (df['Season_Encoded'] == season_enc)
    hist = df[mask] if mask.sum() > 0 else df[df['District'] == district]

    def _fill(val, col):
        return val if val is not None else float(hist[col].mean())

    hr  = _fill(harvest_rate,      'Harvest_Rate')
    sgr = _fill(short_grain_red,   'Short_Grain_Red')
    lgr = _fill(long_grain_red,    'Long_Grain_Red')
    sgw = _fill(short_grain_white, 'Short_Grain_White')
    lgw = _fill(long_grain_white,  'Long_Grain_White')

    row = pd.DataFrame([{
        'District_Encoded':        dist_enc,
        'Season_Encoded':          season_enc,
        'Year_Numeric':            year,
        'Seasonal_Avg_Temp':       seasonal_avg_temp,
        'Seasonal_Total_Rainfall': seasonal_total_rainfall,
        'Seasonal_Avg_Humidity':   seasonal_avg_humidity,
        'Annual_Avg_Temp':         annual_avg_temp,
        'Annual_Total_Rainfall':   annual_total_rainfall,
        'Major_Irrigation':        major_irrigation,
        'Minor_Irrigation':        minor_irrigation,
        'Rainfed':                 rainfed,
        'Harvest_Rate':            hr,
        'Short_Grain_Red':         sgr,
        'Long_Grain_Red':          lgr,
        'Short_Grain_White':       sgw,
        'Long_Grain_White':        lgw,
    }])

    # Historical average cultivated area for that district+season
    avg_area_ha = float(hist['Area_Ha'].mean()) if len(hist) > 0 \
                  else float(df['Area_Ha'].mean())

    print("\n" + "=" * 68)
    print("  HARVEST YIELD PREDICTION")
    print("=" * 68)
    print(f"  District  : {district:<22}  Season : {season:<6}  Year : {year}")
    print("  " + "─" * 64)
    print(f"  {'Seasonal Avg Temp':<28}: {seasonal_avg_temp:>8.2f} °C")
    print(f"  {'Seasonal Total Rainfall':<28}: {seasonal_total_rainfall:>8.1f} mm")
    print(f"  {'Seasonal Avg Humidity':<28}: {seasonal_avg_humidity:>8.1f} %")
    print(f"  {'Annual Avg Temp':<28}: {annual_avg_temp:>8.2f} °C")
    print(f"  {'Annual Total Rainfall':<28}: {annual_total_rainfall:>8.1f} mm")
    print(f"  {'Major Irrigation':<28}: {major_irrigation:>8.1f} %")
    print(f"  {'Minor Irrigation':<28}: {minor_irrigation:>8.1f} %")
    print(f"  {'Rainfed':<28}: {rainfed:>8.1f} %")
    print(f"  {'Harvest Rate (auto-fill)':<28}: {hr:>8.1f} %")
    print(f"  {'Hist. Avg Cultivated Area':<28}: {avg_area_ha:>8,.0f} Ha")
    print("  " + "─" * 64)

    results = {}

    if model_choice in ('dt', 'both'):
        y_hat = float(dt_model.predict(row)[0])
        prod_mt = (y_hat * avg_area_ha) / 1000          # metric tons
        results['Decision Tree'] = (y_hat, prod_mt)
        print(f"  [Decision Tree]")
        print(f"    Predicted Yield  : {y_hat:>10,.0f} Kg/Ha")
        print(f"    Expected Harvest : {prod_mt:>10,.0f} MT  "
              f"({prod_mt / 1000:,.3f} × 10³ MT)")

    if model_choice in ('xgb', 'both'):
        y_hat = float(xgb_model.predict(row)[0])
        prod_mt = (y_hat * avg_area_ha) / 1000
        results['XGBoost'] = (y_hat, prod_mt)
        print(f"  [XGBoost]")
        print(f"    Predicted Yield  : {y_hat:>10,.0f} Kg/Ha")
        print(f"    Expected Harvest : {prod_mt:>10,.0f} MT  "
              f"({prod_mt / 1000:,.3f} × 10³ MT)")

    if model_choice == 'both':
        avg_y = float(np.mean([v[0] for v in results.values()]))
        avg_p = float(np.mean([v[1] for v in results.values()]))
        results['Ensemble'] = (avg_y, avg_p)
        print(f"  [Ensemble Average]")
        print(f"    Predicted Yield  : {avg_y:>10,.0f} Kg/Ha")
        print(f"    Expected Harvest : {avg_p:>10,.0f} MT  "
              f"({avg_p / 1000:,.3f} × 10³ MT)")

    print("=" * 68)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# 14. EXAMPLE PREDICTIONS  — edit freely to test different scenarios
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 68)
print("  EXAMPLE PREDICTIONS")
print("=" * 68)

# ── Example 1: Ampara – Yala 2024 (major irrigation, dry season) ─────────────
predict_harvest(
    district='Ampara', season='Yala', year=2024,
    seasonal_avg_temp=30.0,
    seasonal_total_rainfall=250.0,
    seasonal_avg_humidity=70.0,
    annual_avg_temp=28.5,
    annual_total_rainfall=1700.0,
    major_irrigation=90.0,
    minor_irrigation=5.0,
    rainfed=5.0,
)

# ── Example 2: Polonnaruwa – Maha 2024 (heavy rain, high irrigation) ─────────
predict_harvest(
    district='Polonnaruwa', season='Maha', year=2024,
    seasonal_avg_temp=27.0,
    seasonal_total_rainfall=1800.0,
    seasonal_avg_humidity=78.0,
    annual_avg_temp=28.8,
    annual_total_rainfall=2000.0,
    major_irrigation=85.0,
    minor_irrigation=10.0,
    rainfed=5.0,
)

# ── Example 3: Kurunegala – Maha 2024 (mixed irrigation, moderate rain) ───────
predict_harvest(
    district='Kurunegala', season='Maha', year=2024,
    seasonal_avg_temp=27.5,
    seasonal_total_rainfall=1300.0,
    seasonal_avg_humidity=71.0,
    annual_avg_temp=27.8,
    annual_total_rainfall=2400.0,
    major_irrigation=22.0,
    minor_irrigation=44.0,
    rainfed=34.0,
)

# ── Example 4: Hambantota – Yala 2024 (low rainfall, major irrigation) ────────
predict_harvest(
    district='Hambantota', season='Yala', year=2024,
    seasonal_avg_temp=29.0,
    seasonal_total_rainfall=400.0,
    seasonal_avg_humidity=77.0,
    annual_avg_temp=28.2,
    annual_total_rainfall=1200.0,
    major_irrigation=85.0,
    minor_irrigation=12.0,
    rainfed=3.0,
)

print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Model ready.  Import and call predict_harvest() with your own values.

  Valid districts:
""" + "\n".join(f"    {d}" for d in le_district.classes_) + """

  Usage:
    predict_harvest(
        district='Ampara', season='Maha', year=2025,
        seasonal_avg_temp=27.5,
        seasonal_total_rainfall=1400.0,
        seasonal_avg_humidity=76.0,
        annual_avg_temp=28.5,
        annual_total_rainfall=1750.0,
        major_irrigation=75.0,
        minor_irrigation=6.0,
        rainfed=19.0,
    )
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
