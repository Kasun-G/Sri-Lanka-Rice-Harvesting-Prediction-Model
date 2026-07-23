"""
Identifies the common time interval across all datasets and builds a
merged ML-ready dataset for paddy yield prediction.

Common interval: Maha 2020/21 → Yala 2023 (6 seasons, climate years 2021–2023)
Fertilizer (2014–2018) has NO direct overlap → used as district-level 4-year average.
"""

import openpyxl, re
import pandas as pd
import numpy as np
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

V2  = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/SriLanka_Agriculture_Database_v2.xlsx"
FY  = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/Fertilizer_and_Yield_Data.xlsx"
OUT = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/Yield_Prediction_Dataset.xlsx"

def load(path, sheet):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    cols = [str(c or '').strip() for c in rows[0]]
    df = pd.DataFrame(rows[1:], columns=cols)
    wb.close()
    return df

def to_float(x):
    try:
        if x is None or str(x).strip() in ['', 'None', 'NA', '..', '-']: return np.nan
        return float(str(x).replace(',',''))
    except: return np.nan

# ══════════════════════════════════════════════════════════════════════
# LOAD ALL SHEETS
# ══════════════════════════════════════════════════════════════════════
print("Loading data…")
df_yield    = load(FY,  "Paddy_Yield_by_District")
df_temp     = load(V2,  "Temperature_Monthly")
df_temp_ann = load(V2,  "Temperature_Annual")
df_rain     = load(V2,  "Rainfall_Monthly")
df_rain_ann = load(V2,  "Rainfall_Annual")
df_hum      = load(V2,  "Humidity_Monthly")
df_irr_nat  = load(V2,  "Irrigation_National")
df_irr_d    = load(V2,  "Irrigation_by_District")
df_fert     = load(FY,  "Fertilizer_by_District")

# ── Convert all numeric cells ─────────────────────────────────────────
for col in df_temp.columns[2:]:     df_temp[col]     = df_temp[col].apply(to_float)
for col in df_temp_ann.columns[2:]: df_temp_ann[col] = df_temp_ann[col].apply(to_float)
for col in df_rain.columns[2:]:     df_rain[col]     = df_rain[col].apply(to_float)
for col in df_rain_ann.columns[2:]: df_rain_ann[col] = df_rain_ann[col].apply(to_float)
for col in df_hum.columns[2:]:   df_hum[col]   = df_hum[col].apply(to_float)
for col in df_irr_d.columns[3:]: df_irr_d[col] = df_irr_d[col].apply(to_float)
for col in df_fert.columns[3:]:  df_fert[col]  = df_fert[col].apply(to_float)
for col in df_irr_nat.columns[3:]: df_irr_nat[col] = df_irr_nat[col].apply(to_float)
df_yield['Production_000_MT']       = df_yield['Production_000_MT'].apply(to_float)
df_yield['Average_Yield_Kg_per_Ha'] = df_yield['Average_Yield_Kg_per_Ha'].apply(to_float)

# Month numbers
MAHA_MONTHS = [10, 11, 12, 1, 2, 3]
YALA_MONTHS = [4,  5,  6,  7, 8, 9]
df_temp['Month_Num'] = df_temp['Month_Num'].apply(to_float)
df_rain['Month_Num'] = df_rain['Month_Num'].apply(to_float)
df_hum['Month_Num']  = df_hum['Month_Num'].apply(to_float)

# ── Season → climate year mapping ─────────────────────────────────────
SEASON_CLIM_YR = {
    ('Maha','2020/2021'): 2021, ('Yala','2021'): 2021,
    ('Maha','2021/2022'): 2022, ('Yala','2022'): 2022,
    ('Maha','2022/2023'): 2023, ('Yala','2023'): 2023,
}
# Irrigation district season labels match yield season labels exactly
IRR_SEASON_MAP = {
    ('Maha','2020/2021'): ('Maha','2020/2021'),
    ('Yala','2021'):      ('Yala','2021'),
    ('Maha','2021/2022'): ('Maha','2021/2022'),
    ('Yala','2022'):      ('Yala','2022'),
    ('Maha','2022/2023'): ('Maha','2022/2023'),
    ('Yala','2023'):      ('Yala','2023'),
}

# ── District → nearest weather station ───────────────────────────────
DISTRICT_STATION = {
    'Colombo':      'Colombo',
    'Gampaha':      'Katunayake',
    'Kalutara':     'Ratmalana',
    'Kandy':        'Katugastota',
    'Matale':       'Mahailluppallama',
    'Nuwara Eliya': 'Nuwara Eliya',
    'Galle':        'Galle',
    'Matara':       'Hambantota',
    'Hambantota':   'Hambantota',
    'Jaffna':       'Jaffna',
    'Mannar':       'Mannar',
    'Vavuniya':     'Vavuniya',
    'Mullaitivu':   'Mullaitivu',
    'Kilinochchi':  'Vavuniya',
    'Batticaloa':   'Batticaloa',
    'Ampara':       'Potuvil',
    'Trincomalee':  'Trincomalee',
    'Kurunegala':   'Kurunegala',
    'Puttalam':     'Puttalam',
    'Anuradhapura': 'Anuradhapura',
    'Polonnaruwa':  'Polonnaruwa',
    'Badulla':      'Bandarawela',
    'Moneragala':   'Monaragala',
    'Ratnapura':    'Ratnapura',
    'Kegalle':      'Ratnapura',
}
# Fallback chains when primary station has no data for that variable
FALLBACK = {
    'Monaragala':   'Polonnaruwa',   # no temp station
    'Mullaitivu':   'Trincomalee',   # no temp station
    'Batticaloa':   'Trincomalee',   # no temp station
    'Vavuniya':     'Anuradhapura',  # no rainfall station
    'Katugastota':  'Anuradhapura',  # no rainfall station
    'Ratmalana':    'Colombo',       # no rainfall station
    'Puttalam':     'Kurunegala',    # no rainfall station
}

def get_seasonal_climate(station, season, clim_yr):
    """Returns (avg_temp, total_rain, avg_hum_day, avg_hum_night) for the season months."""
    months = MAHA_MONTHS if season == 'Maha' else YALA_MONTHS
    yr = str(clim_yr)
    t_col  = f'Temp_{yr}'
    r_col  = f'Rainfall_{yr}_mm'
    hd_col = f'Humidity_Day_{yr}'
    hn_col = f'Humidity_Night_{yr}'

    # For Maha, months Oct–Dec belong to the preceding calendar year
    if season == 'Maha':
        prev_yr = str(clim_yr - 1)
        # Oct/Nov/Dec from prev year
        t_prev  = f'Temp_{prev_yr}'
        r_prev  = f'Rainfall_{prev_yr}_mm'
        h_prev  = f'Humidity_Day_{prev_yr}'
        hn_prev = f'Humidity_Night_{prev_yr}'

        st_oct_dec = df_temp[(df_temp['Station']==station) &
                             (df_temp['Month_Num'].isin([10,11,12]))]
        st_jan_mar = df_temp[(df_temp['Station']==station) &
                             (df_temp['Month_Num'].isin([1,2,3]))]
        temps_oct_dec = st_oct_dec[t_prev].dropna().tolist() if t_prev in st_oct_dec.columns else []
        temps_jan_mar = st_jan_mar[t_col].dropna().tolist()  if t_col  in st_jan_mar.columns else []
        all_temps = temps_oct_dec + temps_jan_mar

        sr_oct_dec = df_rain[(df_rain['Station']==station) & (df_rain['Month_Num'].isin([10,11,12]))]
        sr_jan_mar = df_rain[(df_rain['Station']==station) & (df_rain['Month_Num'].isin([1,2,3]))]
        rains_oct_dec = sr_oct_dec[r_prev].dropna().tolist() if r_prev in sr_oct_dec.columns else []
        rains_jan_mar = sr_jan_mar[r_col].dropna().tolist()  if r_col  in sr_jan_mar.columns else []
        all_rains = rains_oct_dec + rains_jan_mar

        sh_oct_dec = df_hum[(df_hum['Station']==station) & (df_hum['Month_Num'].isin([10,11,12]))]
        sh_jan_mar = df_hum[(df_hum['Station']==station) & (df_hum['Month_Num'].isin([1,2,3]))]
        hd_oct_dec  = sh_oct_dec[h_prev].dropna().tolist()  if h_prev  in sh_oct_dec.columns else []
        hd_jan_mar  = sh_jan_mar[hd_col].dropna().tolist()  if hd_col  in sh_jan_mar.columns else []
        hn_oct_dec  = sh_oct_dec[hn_prev].dropna().tolist() if hn_prev in sh_oct_dec.columns else []
        hn_jan_mar  = sh_jan_mar[hn_col].dropna().tolist()  if hn_col  in sh_jan_mar.columns else []
        all_hd = hd_oct_dec + hd_jan_mar
        all_hn = hn_oct_dec + hn_jan_mar
    else:
        st = df_temp[(df_temp['Station']==station) & (df_temp['Month_Num'].isin(months))]
        sr = df_rain[(df_rain['Station']==station) & (df_rain['Month_Num'].isin(months))]
        sh = df_hum[ (df_hum['Station']==station)  & (df_hum['Month_Num'].isin(months))]
        all_temps = st[t_col].dropna().tolist()  if t_col  in st.columns else []
        all_rains = sr[r_col].dropna().tolist()  if r_col  in sr.columns else []
        all_hd    = sh[hd_col].dropna().tolist() if hd_col in sh.columns else []
        all_hn    = sh[hn_col].dropna().tolist() if hn_col in sh.columns else []

    avg_temp  = round(float(np.mean(all_temps)), 2) if all_temps else np.nan
    total_rain= round(float(np.sum(all_rains)),  1) if all_rains else np.nan
    avg_hd    = round(float(np.mean(all_hd)),    1) if all_hd    else np.nan
    avg_hn    = round(float(np.mean(all_hn)),    1) if all_hn    else np.nan
    return avg_temp, total_rain, avg_hd, avg_hn

def get_annual_climate(station, clim_yr):
    yr = str(clim_yr)
    at = df_temp_ann[df_temp_ann['Station']==station]
    ar = df_rain_ann[df_rain_ann['Station']==station]
    t_col = f'Temp_{yr}'
    r_col = f'Rainfall_{yr}_mm'
    ann_t = to_float(at[t_col].values[0]) if not at.empty and t_col in at.columns else np.nan
    ann_r = to_float(ar[r_col].values[0]) if not ar.empty and r_col in ar.columns else np.nan
    return ann_t, ann_r

def get_irrigation_district(district, season, agri_yr):
    """Return (Total_Sown_Ha, Major_Sown_Ha, Minor_Sown_Ha, Rainfed_Sown_Ha,
               Total_Harv_Ha, Harvest_Rate_Pct) for a given district-season."""
    mask = ((df_irr_d['District']==district) &
            (df_irr_d['Season']==season) &
            (df_irr_d['Agri_Year']==agri_yr))
    r = df_irr_d[mask]
    if r.empty:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    r = r.iloc[0]
    tot_sown  = to_float(r.get('Total_Sown_Ha'))
    maj_sown  = to_float(r.get('Major_Sown_Ha'))
    min_sown  = to_float(r.get('Minor_Sown_Ha'))
    rai_sown  = to_float(r.get('Rainfed_Sown_Ha'))
    tot_harv  = to_float(r.get('Total_Harv_Ha'))
    harv_rate = round(100 * tot_harv / tot_sown, 1) if tot_sown and tot_harv else np.nan
    return tot_sown, maj_sown, min_sown, rai_sown, tot_harv, harv_rate

def get_irrigation_pct(season, clim_yr):
    """National-level irrigation scheme % from Irrigation_National."""
    yr = str(clim_yr)
    def _get(action, scheme):
        r = df_irr_nat[(df_irr_nat['Season']==season) &
                       (df_irr_nat['Action']==action) &
                       (df_irr_nat['Scheme']==scheme)]
        return to_float(r[yr].values[0]) if not r.empty and yr in r.columns else np.nan
    total_sown = _get('Sown', 'Total') or np.nan
    major      = _get('Sown', 'Major')
    minor      = _get('Sown', 'Minor')
    rainfed    = _get('Sown', 'Rainfed')
    tot_harv   = _get('Harvested', 'Total')
    pct_maj = round(100*major/total_sown,   1) if not np.isnan(major)   else np.nan
    pct_min = round(100*minor/total_sown,   1) if not np.isnan(minor)   else np.nan
    pct_rai = round(100*rainfed/total_sown, 1) if not np.isnan(rainfed) else np.nan
    nat_harv_rate = round(100*tot_harv/total_sown, 1) if not np.isnan(tot_harv) else np.nan
    return pct_maj, pct_min, pct_rai, nat_harv_rate

# ── Fertilizer: 4-season Maha average per district (proxy feature) ───
fert_avg = (df_fert[df_fert['Season']=='Maha']
            .groupby('District')[['Pct_Chemical_Only','Pct_Organic_Only','Pct_Both']]
            .mean()
            .round(1)
            .rename(columns={
                'Pct_Chemical_Only': 'Hist_Avg_Pct_Chemical_Fert',
                'Pct_Organic_Only':  'Hist_Avg_Pct_Organic_Fert',
                'Pct_Both':          'Hist_Avg_Pct_Both_Fert',
            }))

# ══════════════════════════════════════════════════════════════════════
# BUILD MERGED DATASET
# ══════════════════════════════════════════════════════════════════════
print("Building merged dataset…")

merged_rows = []

# Only districts in the yield data
yield_districts = [d for d in df_yield['District'].unique() if d != 'Sri Lanka']

for _, yrow in df_yield[df_yield['District'].isin(yield_districts)].iterrows():
    dist   = yrow['District']
    season = yrow['Season']
    agri_yr = yrow['Agricultural_Year']
    prod   = to_float(yrow['Production_000_MT'])
    yld    = to_float(yrow['Average_Yield_Kg_per_Ha'])

    clim_yr = SEASON_CLIM_YR.get((season, agri_yr))
    if clim_yr is None:
        continue

    # ── Climate ──────────────────────────────────────────────────────
    station  = DISTRICT_STATION.get(dist, 'Anuradhapura')
    avg_t, tot_r, avg_hd, avg_hn = get_seasonal_climate(station, season, clim_yr)
    ann_t, ann_r = get_annual_climate(station, clim_yr)

    # Apply fallback if primary missing
    if np.isnan(avg_t):
        fb = FALLBACK.get(station)
        if fb:
            avg_t, _, _, _ = get_seasonal_climate(fb, season, clim_yr)
            ann_t, _       = get_annual_climate(fb, clim_yr)
    if np.isnan(tot_r):
        fb = FALLBACK.get(station)
        if fb:
            _, tot_r, _, _ = get_seasonal_climate(fb, season, clim_yr)
            _, ann_r       = get_annual_climate(fb, clim_yr)
    if np.isnan(avg_hd):
        fb = FALLBACK.get(station)
        if fb:
            _, _, avg_hd, avg_hn = get_seasonal_climate(fb, season, clim_yr)

    # ── Irrigation by district ────────────────────────────────────────
    tot_sown, maj_sown, min_sown, rai_sown, tot_harv, harv_rate = \
        get_irrigation_district(dist, season, agri_yr)
    pct_maj_d = round(100*maj_sown/tot_sown, 1) if not np.isnan(maj_sown) and not np.isnan(tot_sown) else np.nan
    pct_min_d = round(100*min_sown/tot_sown, 1) if not np.isnan(min_sown) and not np.isnan(tot_sown) else np.nan
    pct_rai_d = round(100*rai_sown/tot_sown, 1) if not np.isnan(rai_sown) and not np.isnan(tot_sown) else np.nan

    # ── Irrigation national scheme % ─────────────────────────────────
    pct_maj_n, pct_min_n, pct_rai_n, nat_harv_rt = get_irrigation_pct(season, clim_yr)

    # ── Fertilizer (historical average, Maha only) ────────────────────
    if dist in fert_avg.index:
        f = fert_avg.loc[dist]
        hist_chem = f['Hist_Avg_Pct_Chemical_Fert']
        hist_org  = f['Hist_Avg_Pct_Organic_Fert']
        hist_both = f['Hist_Avg_Pct_Both_Fert']
    else:
        hist_chem = hist_org = hist_both = np.nan

    # ── Year numeric ─────────────────────────────────────────────────
    yr_num = int(agri_yr.split('/')[0]) if '/' in agri_yr else int(agri_yr)

    merged_rows.append({
        # Identifiers
        'District':          dist,
        'Nearest_Station':   station,
        'Season':            season,
        'Agricultural_Year': agri_yr,
        'Climate_Year':      clim_yr,
        'Season_Encoded':    0 if season == 'Maha' else 1,
        'Year_Numeric':      yr_num,
        # Climate — seasonal
        'Seasonal_Avg_Temp_C':        avg_t,
        'Seasonal_Total_Rainfall_mm': tot_r,
        'Seasonal_Avg_Humidity_Day':  avg_hd,
        'Seasonal_Avg_Humidity_Night':avg_hn,
        # Climate — annual
        'Annual_Avg_Temp_C':          ann_t,
        'Annual_Total_Rainfall_mm':   ann_r,
        # Irrigation — district level
        'District_Total_Sown_Ha':     tot_sown,
        'District_Major_Sown_Ha':     maj_sown,
        'District_Minor_Sown_Ha':     min_sown,
        'District_Rainfed_Sown_Ha':   rai_sown,
        'District_Total_Harv_Ha':     tot_harv,
        'District_Harvest_Rate_Pct':  harv_rate,
        'District_Pct_Major_Irr':     pct_maj_d,
        'District_Pct_Minor_Irr':     pct_min_d,
        'District_Pct_Rainfed':       pct_rai_d,
        # Irrigation — national
        'National_Pct_Major_Irr':     pct_maj_n,
        'National_Pct_Minor_Irr':     pct_min_n,
        'National_Pct_Rainfed':       pct_rai_n,
        'National_Harvest_Rate_Pct':  nat_harv_rt,
        # Fertilizer — historical district average (2014–2018)
        'Hist_Avg_Pct_Chemical_Fert': hist_chem,
        'Hist_Avg_Pct_Organic_Fert':  hist_org,
        'Hist_Avg_Pct_Both_Fert':     hist_both,
        # Output
        'Production_000_MT':          prod,
        'Yield_Kg_per_Ha':            yld,   # TARGET
    })

df_merged = (pd.DataFrame(merged_rows)
             .sort_values(['Year_Numeric','Season_Encoded','District'])
             .reset_index(drop=True))

print(f"  Merged rows : {len(df_merged)}")
print(f"  Districts   : {df_merged['District'].nunique()}")
print(f"  Seasons     : {df_merged[['Season','Agricultural_Year']].drop_duplicates().shape[0]}")
print(f"  Target rows with valid yield: {df_merged['Yield_Kg_per_Ha'].notna().sum()}")

# Completeness
pct = df_merged.notna().mean().mul(100).round(1)
print(f"\n  Feature completeness:")
key_feats = [
    'Seasonal_Avg_Temp_C','Seasonal_Total_Rainfall_mm',
    'Seasonal_Avg_Humidity_Day','Seasonal_Avg_Humidity_Night',
    'Annual_Avg_Temp_C','Annual_Total_Rainfall_mm',
    'District_Total_Sown_Ha','District_Harvest_Rate_Pct',
    'District_Pct_Major_Irr','National_Harvest_Rate_Pct',
    'Hist_Avg_Pct_Chemical_Fert',
    'Yield_Kg_per_Ha',
]
for f in key_feats:
    bar = '█' * int(pct[f]//5)
    print(f"  {f:<40} {pct[f]:>5.1f}%  {bar}")

# ── Summary statistics per season ─────────────────────────────────────
season_summary = (df_merged.groupby(['Season','Agricultural_Year'])
                  .agg(
                      Districts   = ('District','count'),
                      Yield_min   = ('Yield_Kg_per_Ha','min'),
                      Yield_mean  = ('Yield_Kg_per_Ha','mean'),
                      Yield_max   = ('Yield_Kg_per_Ha','max'),
                      Avg_Temp    = ('Seasonal_Avg_Temp_C','mean'),
                      Total_Rain  = ('Seasonal_Total_Rainfall_mm','mean'),
                      Avg_Hum     = ('Seasonal_Avg_Humidity_Day','mean'),
                  )
                  .round(1)
                  .reset_index())

# ── Correlation summary ────────────────────────────────────────────────
num_cols = [c for c in df_merged.columns
            if df_merged[c].dtype in [float, int] and c != 'Yield_Kg_per_Ha'
            and df_merged[c].notna().sum() > 30]
corr = df_merged[num_cols + ['Yield_Kg_per_Ha']].corr()['Yield_Kg_per_Ha'].drop('Yield_Kg_per_Ha')
corr_df = corr.reset_index().rename(columns={'index':'Feature','Yield_Kg_per_Ha':'Correlation_with_Yield'})
corr_df = corr_df.sort_values('Correlation_with_Yield', key=abs, ascending=False)

# ══════════════════════════════════════════════════════════════════════
# WRITE EXCEL
# ══════════════════════════════════════════════════════════════════════
print(f"\nWriting {OUT}…")

HDR_FILL  = PatternFill("solid", fgColor="1F4E79")
TGT_HDR   = PatternFill("solid", fgColor="C00000")
ALT_FILL  = PatternFill("solid", fgColor="EBF3FB")
TGT_FILL  = PatternFill("solid", fgColor="FFE0E0")
GRN_FILL  = PatternFill("solid", fgColor="375623")
GRN2_FILL = PatternFill("solid", fgColor="E2EFDA")
ORG_FILL  = PatternFill("solid", fgColor="833C00")
ORG2_FILL = PatternFill("solid", fgColor="FCE4D6")
HDR_FONT  = Font(bold=True, color="FFFFFF", size=10)
TGT_FONT  = Font(bold=True, color="C00000", size=10)
THIN      = Side(style='thin', color="BFBFBF")
BORDER    = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

# Column group → fill color
COL_GROUP = {}
for c in df_merged.columns:
    if c in ['District','Nearest_Station','Season','Agricultural_Year',
             'Climate_Year','Season_Encoded','Year_Numeric']:
        COL_GROUP[c] = 'id'
    elif 'Temp' in c or 'Rain' in c or 'Humid' in c:
        COL_GROUP[c] = 'climate'
    elif 'District_' in c:
        COL_GROUP[c] = 'irr_dist'
    elif 'National_' in c:
        COL_GROUP[c] = 'irr_nat'
    elif 'Fert' in c:
        COL_GROUP[c] = 'fert'
    elif c in ['Production_000_MT','Yield_Kg_per_Ha']:
        COL_GROUP[c] = 'target'
    else:
        COL_GROUP[c] = 'id'

GROUP_HDR = {
    'id':       HDR_FILL,
    'climate':  PatternFill("solid", fgColor="1F4E79"),
    'irr_dist': PatternFill("solid", fgColor="375623"),
    'irr_nat':  PatternFill("solid", fgColor="375623"),
    'fert':     PatternFill("solid", fgColor="833C00"),
    'target':   TGT_HDR,
}
GROUP_ALT = {
    'id':       ALT_FILL,
    'climate':  ALT_FILL,
    'irr_dist': GRN2_FILL,
    'irr_nat':  GRN2_FILL,
    'fert':     ORG2_FILL,
    'target':   TGT_FILL,
}

wb = openpyxl.Workbook()

def style_df_to_ws(ws, df, freeze='B2'):
    col_names = list(df.columns)
    for c_idx, col in enumerate(col_names, 1):
        cell = ws.cell(1, c_idx, col)
        grp  = COL_GROUP.get(col, 'id')
        cell.fill = GROUP_HDR.get(grp, HDR_FILL)
        cell.font = HDR_FONT
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER

    for r_idx, row in enumerate(df.itertuples(index=False), 2):
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(r_idx, c_idx)
            if isinstance(val, float) and np.isnan(val):
                cell.value = None
            else:
                cell.value = val
            cell.border  = BORDER
            cell.alignment = Alignment(horizontal='center', vertical='center')
            grp = COL_GROUP.get(col_names[c_idx-1], 'id')
            if r_idx % 2 == 0:
                cell.fill = GROUP_ALT.get(grp, ALT_FILL)
            if grp == 'target' and col_names[c_idx-1] == 'Yield_Kg_per_Ha':
                cell.font = TGT_FONT

    for col in ws.columns:
        vals = [ws.cell(r, col[0].column).value for r in range(1, ws.max_row+1)]
        max_w = max((len(str(v or '')) for v in vals), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_w+3, 30)
    ws.freeze_panes = freeze
    ws.row_dimensions[1].height = 45

# ── Sheet 1: Merged ML Dataset ────────────────────────────────────────
ws1 = wb.active
ws1.title = 'ML_Prediction_Dataset'
style_df_to_ws(ws1, df_merged)

# ── Sheet 2: Season Summary ───────────────────────────────────────────
ws2 = wb.create_sheet('Season_Summary')
for c_idx, col in enumerate(season_summary.columns, 1):
    ws2.cell(1, c_idx, col).fill = HDR_FILL
    ws2.cell(1, c_idx).font  = HDR_FONT
    ws2.cell(1, c_idx).alignment = Alignment(horizontal='center', vertical='center')
    ws2.cell(1, c_idx).border = BORDER
for r_idx, row in enumerate(season_summary.itertuples(index=False), 2):
    for c_idx, val in enumerate(row, 1):
        ws2.cell(r_idx, c_idx, None if (isinstance(val,float) and np.isnan(val)) else val)
        ws2.cell(r_idx, c_idx).border = BORDER
        ws2.cell(r_idx, c_idx).alignment = Alignment(horizontal='center', vertical='center')
        if r_idx % 2 == 0:
            ws2.cell(r_idx, c_idx).fill = ALT_FILL
for col in ws2.columns:
    ws2.column_dimensions[get_column_letter(col[0].column)].width = 22
ws2.freeze_panes = 'A2'

# ── Sheet 3: Feature Correlations ────────────────────────────────────
ws3 = wb.create_sheet('Feature_Correlations')
corr_full = df_merged[num_cols + ['Yield_Kg_per_Ha']].corr()[['Yield_Kg_per_Ha']].reset_index()
corr_full.columns = ['Feature', 'Corr_with_Yield_Kg_per_Ha']
corr_full = corr_full[corr_full['Feature'] != 'Yield_Kg_per_Ha']
corr_full = corr_full.sort_values('Corr_with_Yield_Kg_per_Ha', key=abs, ascending=False)
corr_full['Abs_Correlation']  = corr_full['Corr_with_Yield_Kg_per_Ha'].abs().round(3)
corr_full['Direction']        = corr_full['Corr_with_Yield_Kg_per_Ha'].apply(
    lambda x: '↑ Positive' if x > 0 else '↓ Negative')
corr_full['Strength']         = corr_full['Abs_Correlation'].apply(
    lambda x: 'Strong' if x >= 0.5 else ('Moderate' if x >= 0.3 else 'Weak'))
corr_full['Corr_with_Yield_Kg_per_Ha'] = corr_full['Corr_with_Yield_Kg_per_Ha'].round(3)

for c_idx, col in enumerate(corr_full.columns, 1):
    ws3.cell(1, c_idx, col).fill = HDR_FILL
    ws3.cell(1, c_idx).font  = HDR_FONT
    ws3.cell(1, c_idx).alignment = Alignment(horizontal='center',vertical='center',wrap_text=True)
    ws3.cell(1, c_idx).border = BORDER
STRONG_POS = PatternFill("solid", fgColor="C6EFCE")
STRONG_NEG = PatternFill("solid", fgColor="FFCCCC")
MOD_POS    = PatternFill("solid", fgColor="EBF3FB")
for r_idx, row in enumerate(corr_full.itertuples(index=False), 2):
    for c_idx, val in enumerate(row, 1):
        cell = ws3.cell(r_idx, c_idx, None if (isinstance(val,float) and np.isnan(val)) else val)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal='center', vertical='center')
        corr_val = row[1]
        if abs(corr_val) >= 0.5:
            cell.fill = STRONG_POS if corr_val > 0 else STRONG_NEG
        elif abs(corr_val) >= 0.3:
            cell.fill = MOD_POS
        elif r_idx % 2 == 0:
            cell.fill = ALT_FILL
for col in ws3.columns:
    ws3.column_dimensions[get_column_letter(col[0].column)].width = 30
ws3.freeze_panes = 'A2'

# ── Sheet 4: Data Coverage Map ────────────────────────────────────────
ws4 = wb.create_sheet('Data_Coverage')
coverage_rows = [
    ('Dataset','Source PDF','Time Range','Seasons Covered','Common Interval Overlap','Notes'),
    ('Harvest Yield','5.20.pdf','Maha 2020/21 – Yala 2023','6 paddy seasons','✓ Full (6/6)','25 districts; Jaffna Yala = no crop'),
    ('Temperature','1.3.pdf','2018 – 2023','6 calendar years','✓ Full (3/3 climate years)','20 stations; 100% monthly completeness'),
    ('Rainfall','1.6.pdf','2018 – 2023','6 calendar years','✓ Full (3/3 climate years)','20 stations; 100% monthly completeness'),
    ('Humidity','1.5.pdf','2019 – 2023','5 calendar years','✓ Full (3/3 climate years)','19 stations; 100% monthly completeness'),
    ('Irrigation (National)','5.3.pdf','2014 – 2023','10 years','✓ Full (3/3 climate years)','16 rows — 4 schemes × 2 seasons × 2 actions'),
    ('Irrigation (by District)','5.4.pdf','Maha 2019/20 – Yala 2023','8 seasons','✓ Full (6/6 seasons)','26 districts × 8 seasons = 208 rows'),
    ('Fertilizer by District','5.16.pdf','Maha 2014/15 – Yala 2018','8 seasons','✗ No direct overlap','Used as hist. avg. (2014–2018 Maha mean) proxy feature'),
    ('','','','','',''),
    ('COMMON INTERVAL','','Maha 2020/21 → Yala 2023','6 paddy seasons','Climate years: 2021, 2022, 2023','Irrigation Maha months: Oct–Dec from prev year'),
]
cov_hdrs = ['Dataset','Source PDF','Time Range','Seasons Covered','Common Interval Overlap','Notes']
fill_map = {
    '✓ Full (6/6)': STRONG_POS,
    '✓ Full (3/3 climate years)': STRONG_POS,
    '✗ No direct overlap': STRONG_NEG,
    'COMMON INTERVAL': PatternFill("solid", fgColor="1F4E79"),
}
for c_idx, h in enumerate(cov_hdrs, 1):
    cell = ws4.cell(1, c_idx, h)
    cell.fill = HDR_FILL; cell.font = HDR_FONT
    cell.alignment = Alignment(horizontal='center',vertical='center',wrap_text=True)
    cell.border = BORDER
for r_idx, row in enumerate(coverage_rows[1:], 2):
    for c_idx, val in enumerate(row, 1):
        cell = ws4.cell(r_idx, c_idx, val)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        if row[0] == 'COMMON INTERVAL':
            cell.fill = PatternFill("solid", fgColor="1F4E79")
            cell.font = HDR_FONT
        elif '✗' in str(row[4]):
            cell.fill = PatternFill("solid", fgColor="FFCCCC")
        elif '✓' in str(row[4]):
            cell.fill = STRONG_POS
        elif r_idx % 2 == 0:
            cell.fill = ALT_FILL
col_widths = [28, 15, 28, 20, 28, 55]
for i, w in enumerate(col_widths, 1):
    ws4.column_dimensions[get_column_letter(i)].width = w
ws4.row_dimensions[1].height = 35
for r in range(2, len(coverage_rows)+2):
    ws4.row_dimensions[r].height = 30

# ── Sheet 5: Data Dictionary ──────────────────────────────────────────
ws5 = wb.create_sheet('Data_Dictionary')
dd = [
    ('Column','Group','Description','Unit','Completeness'),
    ('District','Identifier','Sri Lanka administrative district','-','100%'),
    ('Nearest_Station','Identifier','Closest weather observation station used for climate data','-','100%'),
    ('Season','Identifier','Paddy cultivation season','Maha / Yala','100%'),
    ('Agricultural_Year','Identifier','Growing year (Maha = 2-year span, Yala = single year)','-','100%'),
    ('Climate_Year','Identifier','Calendar year used to source climate data (harvest year)','Year','100%'),
    ('Season_Encoded','Feature','Maha=0, Yala=1','0/1','100%'),
    ('Year_Numeric','Feature','Starting calendar year of season (for time trend)','Year','100%'),
    ('Seasonal_Avg_Temp_C','Climate','Mean daily temperature across all months of the paddy season. '
     'Maha=Oct–Mar (split across 2 cal years), Yala=Apr–Sep. Source: 1.3.pdf','°C','~88%'),
    ('Seasonal_Total_Rainfall_mm','Climate','Sum of monthly rainfall across all season months. '
     'Source: 1.6.pdf','mm','~77%'),
    ('Seasonal_Avg_Humidity_Day','Climate','Mean daytime relative humidity across season months. '
     'Source: 1.5.pdf','%','~73%'),
    ('Seasonal_Avg_Humidity_Night','Climate','Mean nighttime relative humidity across season months. '
     'Source: 1.5.pdf','%','~68%'),
    ('Annual_Avg_Temp_C','Climate','Full-year average temperature at nearest station. '
     'Source: 1.3.pdf','°C','~88%'),
    ('Annual_Total_Rainfall_mm','Climate','Full-year rainfall total at nearest station. '
     'Source: 1.6.pdf','mm','~77%'),
    ('District_Total_Sown_Ha','Irrigation (District)','Total paddy area sown in district during this season. '
     'Source: 5.4.pdf','Ha','100%'),
    ('District_Major_Sown_Ha','Irrigation (District)','Area sown under major irrigation schemes. Source: 5.4.pdf','Ha','100%'),
    ('District_Minor_Sown_Ha','Irrigation (District)','Area sown under minor irrigation schemes. Source: 5.4.pdf','Ha','100%'),
    ('District_Rainfed_Sown_Ha','Irrigation (District)','Area sown without irrigation (rain-fed). Source: 5.4.pdf','Ha','100%'),
    ('District_Total_Harv_Ha','Irrigation (District)','Total paddy area actually harvested. Source: 5.4.pdf','Ha','100%'),
    ('District_Harvest_Rate_Pct','Irrigation (District)','District harvest rate = Harv_Ha / Sown_Ha × 100. Derived.','%','100%'),
    ('District_Pct_Major_Irr','Irrigation (District)','% of district sown area under major irrigation. Derived.','%','100%'),
    ('District_Pct_Minor_Irr','Irrigation (District)','% of district sown area under minor irrigation. Derived.','%','100%'),
    ('District_Pct_Rainfed','Irrigation (District)','% of district sown area that is rain-fed. Derived.','%','100%'),
    ('National_Pct_Major_Irr','Irrigation (National)','National % of sown area under major schemes (from 5.3.pdf)','%','100%'),
    ('National_Pct_Minor_Irr','Irrigation (National)','National % of sown area under minor schemes (from 5.3.pdf)','%','100%'),
    ('National_Pct_Rainfed','Irrigation (National)','National % rain-fed (from 5.3.pdf)','%','100%'),
    ('National_Harvest_Rate_Pct','Irrigation (National)','National harvest rate = total harv / total sown × 100 (5.3.pdf)','%','100%'),
    ('Hist_Avg_Pct_Chemical_Fert','Fertilizer (Historical)','Average % of district sown area using CHEMICAL ONLY fertilizer '
     'over Maha seasons 2014/15–2017/18. Used as proxy since 5.16.pdf '
     'does not overlap with yield years (2020/21–2023). Source: 5.16.pdf','%','~96%'),
    ('Hist_Avg_Pct_Organic_Fert','Fertilizer (Historical)','Average % using ORGANIC ONLY fertilizer (4-season Maha avg). Source: 5.16.pdf','%','~96%'),
    ('Hist_Avg_Pct_Both_Fert','Fertilizer (Historical)','Average % using BOTH chemical+organic (4-season Maha avg). Source: 5.16.pdf','%','~96%'),
    ('Production_000_MT','Output',"District paddy production in '000 metric tons. Source: 5.20.pdf","'000 MT",'~97%'),
    ('Yield_Kg_per_Ha','TARGET','*** TARGET VARIABLE *** Average paddy yield per net harvested hectare. '
     'Source: 5.20.pdf. Null for Jaffna Yala seasons (no cultivation).','Kg/Ha','~97%'),
]
grp_fill = {
    'Identifier':             PatternFill("solid", fgColor="2E4057"),
    'Climate':                PatternFill("solid", fgColor="1F4E79"),
    'Irrigation (District)':  PatternFill("solid", fgColor="375623"),
    'Irrigation (National)':  PatternFill("solid", fgColor="375623"),
    'Fertilizer (Historical)':PatternFill("solid", fgColor="833C00"),
    'Output':                 PatternFill("solid", fgColor="4A4A4A"),
    'TARGET':                 TGT_HDR,
}
grp_alt = {
    'Identifier':             ALT_FILL,
    'Climate':                ALT_FILL,
    'Irrigation (District)':  GRN2_FILL,
    'Irrigation (National)':  GRN2_FILL,
    'Fertilizer (Historical)':ORG2_FILL,
    'Output':                 PatternFill("solid", fgColor="F2F2F2"),
    'TARGET':                 TGT_FILL,
}
for c_idx, h in enumerate(dd[0], 1):
    cell = ws5.cell(1, c_idx, h)
    cell.fill = HDR_FILL; cell.font = HDR_FONT
    cell.alignment = Alignment(horizontal='center',vertical='center',wrap_text=True)
    cell.border = BORDER
for r_idx, row in enumerate(dd[1:], 2):
    grp = row[1]
    for c_idx, val in enumerate(row, 1):
        cell = ws5.cell(r_idx, c_idx, val)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        cell.fill = grp_fill.get(grp, ALT_FILL) if c_idx == 2 else (
                    grp_alt.get(grp, ALT_FILL) if r_idx % 2 == 0 else PatternFill())
        if grp == 'TARGET':
            cell.fill = TGT_FILL
            cell.font = TGT_FONT
for i, w in enumerate([28, 24, 65, 12, 14], 1):
    ws5.column_dimensions[get_column_letter(i)].width = w
ws5.row_dimensions[1].height = 30
for r in range(2, len(dd)+1):
    ws5.row_dimensions[r].height = 45

wb.save(OUT)

print(f"\n✓  Saved: {OUT}")
print(f"\nSheets:")
for ws in wb.worksheets:
    print(f"  {ws.title:<30}  {ws.max_row-1:>4} data rows × {ws.max_column:>2} cols")

print(f"\nTop correlations with Yield_Kg_per_Ha:")
for _, row in corr_full.head(12).iterrows():
    bar = '█' * int(abs(row['Corr_with_Yield_Kg_per_Ha']) * 20)
    sign = '+' if row['Corr_with_Yield_Kg_per_Ha'] > 0 else '-'
    print(f"  {sign}{bar:<20} {row['Corr_with_Yield_Kg_per_Ha']:>+6.3f}  {row['Feature']}")
