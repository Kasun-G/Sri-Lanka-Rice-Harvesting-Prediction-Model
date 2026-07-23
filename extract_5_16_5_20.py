"""
Extract complete data from 5.16.pdf (Fertilizer by District) and
5.20.pdf (Paddy Yield by District) into a single Excel file.
"""

import re
import pdfplumber
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

FOLDER = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/"
OUTPUT = FOLDER + "Fertilizer_and_Yield_Data.xlsx"

# ── Known district/entity names (English) ──────────────────────────────
DISTRICT_NAMES = [
    'Sri Lanka', 'Colombo', 'Gampaha', 'Kalutara', 'Kandy', 'Matale',
    'Nuwara Eliya', 'Galle', 'Matara', 'Hambantota', 'Jaffna', 'Mannar',
    'Vavuniya', 'Mullaitivu', 'Kilinochchi', 'Batticaloa', 'Ampara',
    'Trincomalee', 'Kurunegala', 'Puttalam', 'Anuradhapura', 'Polonnaruwa',
    'Badulla', 'Moneragala', 'Ratnapura', 'Kegalle',
    'Udawalawe', 'Mahaweli',
]

def clean_num(s):
    if s is None: return None
    s = str(s).strip().replace(',','').replace(' ','')
    if s in ['-', '..', '_', '', 'None', 'NA']: return None
    try: return float(s)
    except: return None

def extract_district_name(text):
    """Pull the English district name out of a trilingual label."""
    text = str(text or '')
    # Remove footnote markers like (1)
    text = re.sub(r'\(\d+\)', '', text)
    # National aggregate rows contain 'Total' in English — map to 'Sri Lanka'
    if re.search(r'\bTotal\b', text) or re.search(r'\btl;=j\b', text):
        return 'Sri Lanka'
    for name in DISTRICT_NAMES:
        if name.lower() in text.lower():
            return name
    # Fallback: last English-looking word group
    m = re.findall(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)*', text)
    skip = {'Maha','Yala','Average','Production','District','Area','Project'}
    for tok in reversed(m):
        if tok not in skip and len(tok) > 3:
            return tok
    return text.strip()[:30]

def extract_season_label(header_text):
    """Parse 'Maha 2014/2015' or 'Yala 2015' from a header cell."""
    t = str(header_text or '')
    season = 'Maha' if 'Maha' in t else ('Yala' if 'Yala' in t else 'Unknown')
    yr_match = re.search(r'(\d{4}(?:/\d{2,4})?)', t)
    year = yr_match.group(1) if yr_match else '?'
    return season, year

# ══════════════════════════════════════════════════════════════════════
# 1. PARSE 5.16.pdf — Fertilizer by District
# ══════════════════════════════════════════════════════════════════════
print("Parsing 5.16.pdf (Fertilizer by District)…")

# Page order in the PDF:
PAGE_SEASONS_5_16 = [
    ('Maha', '2014/2015'),
    ('Yala', '2015'),
    ('Maha', '2015/2016'),
    ('Yala', '2016'),
    ('Maha', '2016/2017'),
    ('Yala', '2017'),
    ('Maha', '2017/2018'),
    ('Yala', '2018'),
]

fert_rows = []

with pdfplumber.open(FOLDER + "5.16.pdf") as doc:
    for p_idx, page in enumerate(doc.pages):
        tables = page.extract_tables()
        if not tables:
            print(f"  Page {p_idx+1}: no table found")
            continue
        tbl = tables[0]

        # Determine season label from page header (row 0, col 1)
        header_cell = str(tbl[0][1] if len(tbl[0]) > 1 else '')
        season, year = extract_season_label(header_cell)

        # Find the data row (contains district names stacked in col0)
        data_row = None
        for row in tbl:
            cell0 = str(row[0] or '')
            if 'Total' in cell0 or any(d.lower() in cell0.lower()
                                        for d in ['Colombo','Jaffna','Hambantota']):
                data_row = row
                break

        if data_row is None:
            print(f"  Page {p_idx+1}: could not find data row")
            continue

        # col0: district names, one per line
        # col1: "Total_Sown Chemical_Only Organic_Only Both_ChemOrg Other" per line
        district_lines = str(data_row[0] or '').split('\n')
        value_lines    = str(data_row[1] or '').split('\n') if len(data_row) > 1 else []

        for d_line, v_line in zip(district_lines, value_lines):
            d_line = d_line.strip()
            v_line = v_line.strip()
            if not d_line and not v_line:
                continue

            dist_name = extract_district_name(d_line)
            parts = v_line.replace(',','').split()
            # 5 columns: Total, Chemical_Only, Organic_Only, Both_ChemOrg, Other
            nums = [clean_num(p) for p in parts]
            while len(nums) < 5:
                nums.append(None)

            fert_rows.append({
                'Season':           season,
                'Agricultural_Year': year,
                'District':         dist_name,
                'Total_Sown_Ha':           nums[0],
                'Chemical_Fertilizer_Ha':  nums[1],
                'Organic_Fertilizer_Ha':   nums[2],
                'Both_Chemical_Organic_Ha':nums[3],
                'Other_Fertilizer_Ha':     nums[4],
            })

df_fert = pd.DataFrame(fert_rows)

# Compute derived columns
df_fert['Pct_Chemical_Only'] = (
    df_fert['Chemical_Fertilizer_Ha'] / df_fert['Total_Sown_Ha'] * 100
).round(1)
df_fert['Pct_Organic_Only'] = (
    df_fert['Organic_Fertilizer_Ha'] / df_fert['Total_Sown_Ha'] * 100
).round(1)
df_fert['Pct_Both'] = (
    df_fert['Both_Chemical_Organic_Ha'] / df_fert['Total_Sown_Ha'] * 100
).round(1)

print(f"  → {len(df_fert)} rows | {df_fert['District'].nunique()} entities | "
      f"{df_fert['Season'].value_counts().to_dict()}")

# ══════════════════════════════════════════════════════════════════════
# 2. PARSE 5.20.pdf — Paddy Yield & Production by District
# ══════════════════════════════════════════════════════════════════════
print("Parsing 5.20.pdf (Paddy Yield by District)…")

yield_rows = []

with pdfplumber.open(FOLDER + "5.20.pdf") as doc:
    for p_idx, page in enumerate(doc.pages):
        tables = page.extract_tables()
        if not tables:
            continue
        tbl = tables[0]

        # Row 0 has season labels in cols 1, 3, 5
        season_header = tbl[0]
        seasons_on_page = []
        for col_idx in [1, 3, 5]:
            if col_idx < len(season_header):
                season, year = extract_season_label(str(season_header[col_idx] or ''))
                seasons_on_page.append((season, year, col_idx))

        # Data rows start at row 2
        for row in tbl[2:]:
            if row is None or not row[0]:
                continue
            dist_name = extract_district_name(str(row[0] or ''))
            if not dist_name:
                continue

            for season, year, prod_col in seasons_on_page:
                yield_col = prod_col + 1
                prod = clean_num(str(row[prod_col] if prod_col < len(row) else ''))
                yld  = clean_num(str(row[yield_col] if yield_col < len(row) else ''))
                yield_rows.append({
                    'District':              dist_name,
                    'Season':                season,
                    'Agricultural_Year':     year,
                    'Production_000_MT':     prod,
                    'Average_Yield_Kg_per_Ha': yld,
                })

df_yield = pd.DataFrame(yield_rows)

print(f"  → {len(df_yield)} rows | {df_yield['District'].nunique()} districts | "
      f"seasons: {sorted(df_yield['Agricultural_Year'].unique())}")
print(f"  Yield range: "
      f"{df_yield['Average_Yield_Kg_per_Ha'].dropna().min():.0f} – "
      f"{df_yield['Average_Yield_Kg_per_Ha'].dropna().max():.0f} Kg/Ha")

# ══════════════════════════════════════════════════════════════════════
# 3. PIVOT VIEWS
# ══════════════════════════════════════════════════════════════════════

# Yield pivot: districts as rows, season-years as columns
yield_pivot_prod = (df_yield[df_yield['District'] != 'Sri Lanka']
                   .pivot_table(index='District',
                                columns=['Season','Agricultural_Year'],
                                values='Production_000_MT')
                   .reset_index())
yield_pivot_prod.columns = [
    f"{s}_{y}_Prod" if isinstance(s, str) and s != '' else str(y)
    for s, y in yield_pivot_prod.columns
]

yield_pivot_yld = (df_yield[df_yield['District'] != 'Sri Lanka']
                  .pivot_table(index='District',
                               columns=['Season','Agricultural_Year'],
                               values='Average_Yield_Kg_per_Ha')
                  .reset_index())
yield_pivot_yld.columns = [
    f"{s}_{y}_Yield" if isinstance(s, str) and s != '' else str(y)
    for s, y in yield_pivot_yld.columns
]

# Fertilizer pivot: national totals across seasons
fert_national = df_fert[df_fert['District'] == 'Sri Lanka'].copy()
fert_national['Season_Year'] = fert_national['Season'] + '_' + fert_national['Agricultural_Year']

# ══════════════════════════════════════════════════════════════════════
# 4. WRITE EXCEL
# ══════════════════════════════════════════════════════════════════════
print(f"\nWriting {OUTPUT}…")

# Styling
HDR_FILL  = PatternFill("solid", fgColor="1F4E79")
ALT_FILL  = PatternFill("solid", fgColor="EBF3FB")
TGT_FILL  = PatternFill("solid", fgColor="C00000")
TGT_CELL  = PatternFill("solid", fgColor="FFE0E0")
GRN_FILL  = PatternFill("solid", fgColor="375623")
GRN2_FILL = PatternFill("solid", fgColor="E2EFDA")
HDR_FONT  = Font(bold=True, color="FFFFFF", size=10)
TGT_FONT  = Font(bold=True, color="C00000", size=10)
GRN_FONT  = Font(bold=True, color="FFFFFF", size=10)
THIN      = Side(style='thin', color="BFBFBF")
BORDER    = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

def style_sheet(ws, target_col=None, header_color='blue'):
    fill = HDR_FILL if header_color == 'blue' else GRN_FILL
    font = HDR_FONT if header_color == 'blue' else GRN_FONT
    alt  = ALT_FILL if header_color == 'blue' else GRN2_FILL
    tgt_idx = None
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = BORDER
        if target_col and cell.value == target_col:
            cell.fill = TGT_FILL
            tgt_idx = cell.column

    for r_idx, row in enumerate(ws.iter_rows(min_row=2), 2):
        for c_idx, cell in enumerate(row, 1):
            cell.border = BORDER
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if tgt_idx and c_idx == tgt_idx:
                cell.fill = TGT_CELL
                cell.font = TGT_FONT
            elif r_idx % 2 == 0:
                cell.fill = alt

    for col in ws.columns:
        max_w = max((len(str(c.value or '')) for c in col), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_w + 3, 32)

    ws.freeze_panes = 'B2'
    ws.row_dimensions[1].height = 40

def df_to_sheet(ws, df, target_col=None, header_color='blue'):
    for c_idx, col_name in enumerate(df.columns, 1):
        ws.cell(row=1, column=c_idx, value=col_name)
    for r_idx, row in enumerate(df.itertuples(index=False), 2):
        for c_idx, val in enumerate(row, 1):
            ws.cell(row=r_idx, column=c_idx,
                    value=None if (isinstance(val, float) and pd.isna(val)) else val)
    style_sheet(ws, target_col=target_col, header_color=header_color)

wb = openpyxl.Workbook()

# ── Sheet 1: Fertilizer (all districts, all seasons) ─────────────────
ws1 = wb.active
ws1.title = "Fertilizer_by_District"
df_to_sheet(ws1, df_fert, header_color='blue')
ws1.freeze_panes = 'D2'

# ── Sheet 2: Fertilizer National Totals ───────────────────────────────
ws2 = wb.create_sheet("Fertilizer_National")
df_to_sheet(ws2, fert_national[['Season','Agricultural_Year',
                                  'Total_Sown_Ha','Chemical_Fertilizer_Ha',
                                  'Organic_Fertilizer_Ha','Both_Chemical_Organic_Ha',
                                  'Other_Fertilizer_Ha',
                                  'Pct_Chemical_Only','Pct_Organic_Only','Pct_Both']],
            header_color='blue')

# ── Sheet 3: Yield (all districts, all seasons — long format) ─────────
ws3 = wb.create_sheet("Paddy_Yield_by_District")
df_to_sheet(ws3, df_yield, target_col='Average_Yield_Kg_per_Ha', header_color='green')

# ── Sheet 4: Yield Pivot (district × season) ─────────────────────────
ws4 = wb.create_sheet("Yield_Pivot_by_District")
# Build a clean pivot
pivot_data = []
for dist in sorted(df_yield['District'].unique()):
    row_entry = {'District': dist}
    for _, r in df_yield[df_yield['District'] == dist].iterrows():
        key_p = f"{r['Season']}_{r['Agricultural_Year']}_Production"
        key_y = f"{r['Season']}_{r['Agricultural_Year']}_Yield_KgHa"
        row_entry[key_p] = r['Production_000_MT']
        row_entry[key_y] = r['Average_Yield_Kg_per_Ha']
    pivot_data.append(row_entry)
df_pivot = pd.DataFrame(pivot_data)
# Sort columns: District, then season-year pairs
season_cols = [c for c in df_pivot.columns if c != 'District']
season_cols_sorted = sorted(season_cols, key=lambda x: (
    re.search(r'\d{4}', x).group() if re.search(r'\d{4}', x) else x,
    'Production' in x
))
df_pivot = df_pivot[['District'] + season_cols_sorted]
df_to_sheet(ws4, df_pivot, header_color='green')

# ── Sheet 5: Data Dictionary ──────────────────────────────────────────
ws5 = wb.create_sheet("Data_Dictionary")
dict_data = [
    ('Sheet', 'Column', 'Source', 'Description', 'Unit', 'Coverage'),
    ('Fertilizer_by_District', 'Season', '5.16.pdf',
     'Paddy cultivation season', 'Maha / Yala', '2014/15 – 2018'),
    ('Fertilizer_by_District', 'Agricultural_Year', '5.16.pdf',
     'Paddy agricultural year (Maha = 2-year span, Yala = single year)', 'e.g. 2014/2015', '2014/15 – 2018'),
    ('Fertilizer_by_District', 'District', '5.16.pdf',
     'Sri Lanka administrative district (also includes Udawalawe and Mahaweli special areas)', '-', '28 entities'),
    ('Fertilizer_by_District', 'Total_Sown_Ha', '5.16.pdf',
     'Total paddy area sown in district during season', 'Hectares', ''),
    ('Fertilizer_by_District', 'Chemical_Fertilizer_Ha', '5.16.pdf',
     'Area where chemical fertilizer ONLY was applied', 'Hectares', ''),
    ('Fertilizer_by_District', 'Organic_Fertilizer_Ha', '5.16.pdf',
     'Area where organic fertilizer ONLY was applied', 'Hectares', ''),
    ('Fertilizer_by_District', 'Both_Chemical_Organic_Ha', '5.16.pdf',
     'Area where BOTH chemical and organic fertilizer were applied', 'Hectares', ''),
    ('Fertilizer_by_District', 'Other_Fertilizer_Ha', '5.16.pdf',
     'Area with other / unknown fertilizer type', 'Hectares', ''),
    ('Fertilizer_by_District', 'Pct_Chemical_Only', 'Derived',
     'Chemical_Fertilizer_Ha / Total_Sown_Ha × 100', '%', ''),
    ('Fertilizer_by_District', 'Pct_Organic_Only', 'Derived',
     'Organic_Fertilizer_Ha / Total_Sown_Ha × 100', '%', ''),
    ('Fertilizer_by_District', 'Pct_Both', 'Derived',
     'Both_Chemical_Organic_Ha / Total_Sown_Ha × 100', '%', ''),
    ('Paddy_Yield_by_District', 'District', '5.20.pdf',
     'Sri Lanka administrative district + national aggregate (Sri Lanka row)', '-', '26 districts'),
    ('Paddy_Yield_by_District', 'Season', '5.20.pdf',
     'Paddy cultivation season', 'Maha / Yala', '2020/21 – 2023'),
    ('Paddy_Yield_by_District', 'Agricultural_Year', '5.20.pdf',
     'Agricultural year of the season', 'e.g. 2020/2021 or 2021', ''),
    ('Paddy_Yield_by_District', 'Production_000_MT', '5.20.pdf',
     "District paddy production", "'000 Metric Tons", ''),
    ('Paddy_Yield_by_District', 'Average_Yield_Kg_per_Ha', '5.20.pdf',
     '*** TARGET for ML model *** Average paddy yield per net harvested hectare.'
     ' Null = Jaffna Yala seasons (no cultivation recorded).', 'Kg/Ha', ''),
    ('Yield_Pivot_by_District', '*_Production', '5.20.pdf',
     "Production for that season in '000 MT", "'000 MT", ''),
    ('Yield_Pivot_by_District', '*_Yield_KgHa', '5.20.pdf',
     'Average yield for that season', 'Kg/Ha', ''),
]
for r_idx, row in enumerate(dict_data, 1):
    for c_idx, val in enumerate(row, 1):
        cell = ws5.cell(row=r_idx, column=c_idx, value=val)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        if r_idx == 1:
            cell.fill = HDR_FILL; cell.font = HDR_FONT
        elif r_idx % 2 == 0:
            cell.fill = ALT_FILL

for col in ws5.columns:
    max_w = max((len(str(c.value or '')) for c in col), default=8)
    ws5.column_dimensions[get_column_letter(col[0].column)].width = min(max_w + 3, 60)
ws5.row_dimensions[1].height = 30
ws5.freeze_panes = 'A2'

# Save
wb.save(OUTPUT)

# ── Summary ────────────────────────────────────────────────────────────
print(f"\n✓  Saved: {OUTPUT}")
print(f"\nSheets:")
for ws in wb.worksheets:
    print(f"  {ws.title:40s}  {ws.max_row-1:>4} rows × {ws.max_column:>2} cols")

print(f"\n── Fertilizer Summary (national totals, Pct Chemical fertilizer) ──")
for _, r in fert_national.iterrows():
    print(f"  {r['Season']:5s} {r['Agricultural_Year']:10s}  "
          f"Total={int(r['Total_Sown_Ha']):>8,} Ha   "
          f"Chem={r['Pct_Chemical_Only']:>5.1f}%  "
          f"Org={r['Pct_Organic_Only']:>4.1f}%  "
          f"Both={r['Pct_Both']:>5.1f}%")

print(f"\n── Yield Summary (national, Sri Lanka row) ──")
for _, r in df_yield[df_yield['District'] == 'Sri Lanka'].iterrows():
    y = f"{r['Average_Yield_Kg_per_Ha']:.0f}" if r['Average_Yield_Kg_per_Ha'] else 'N/A'
    p = f"{r['Production_000_MT']:.0f}" if r['Production_000_MT'] else 'N/A'
    print(f"  {r['Season']:5s} {r['Agricultural_Year']:12s}  "
          f"Production={p:>5} '000MT   Yield={y} Kg/Ha")

print(f"\n── Per-District Yield Range ──")
dist_stats = (df_yield[df_yield['District'] != 'Sri Lanka']
              .groupby('District')['Average_Yield_Kg_per_Ha']
              .agg(['min','max','mean'])
              .dropna()
              .sort_values('mean', ascending=False))
print(dist_stats.round(0).to_string())
