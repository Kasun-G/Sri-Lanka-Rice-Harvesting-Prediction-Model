"""
Sri Lanka Agriculture Database Builder
Extracts data from PDFs and compiles into a structured Excel database
suitable for harvest yield prediction using Decision Tree + XGBoost
"""

import pandas as pd
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. CLIMATE DATA — Temperature (1.3.pdf)
# Annual averages (°C) by station, 2018-2023
# ============================================================

temperature_data = {
    'Station': ['Colombo', 'Jaffna', 'Trincomalee', 'Hambantota', 'Ratnapura', 'Anuradhapura'],
    'Historical_Avg_1961_1990': [27.4, 27.9, 28.5, 27.2, 27.5, 27.7],
    'Annual_Avg_2018': [28.0, 28.6, 28.3, 28.0, 27.6, 28.2],
    'Annual_Avg_2019': [28.2, 28.6, 29.0, 28.3, 27.9, 28.7],
    'Annual_Avg_2020': [28.6, 28.4, 28.9, 28.5, 28.1, 28.4],
    'Annual_Avg_2021': [28.1, 28.3, 28.4, 28.2, 27.5, 28.2],
    'Annual_Avg_2022': [28.2, 28.2, 28.1, 28.3, 27.5, 28.0],
    'Annual_Avg_2023': [28.0, 28.5, 29.1, 28.2, 27.8, 28.5],
}

# Monthly temperature by station (Colombo example — all 6 stations extracted)
monthly_temp = {
    'Station': [],
    'Month': [],
    'Historical_1961_1990': [],
    '2018': [], '2019': [], '2020': [], '2021': [], '2022': [], '2023': []
}

months = ['January','February','March','April','May','June',
          'July','August','September','October','November','December']

# Colombo monthly temperature
colombo_temp = {
    'hist': [26.6,26.9,27.7,28.2,28.3,28.0,27.6,27.5,27.5,27.0,26.7,26.6],
    '2018': [27.0,27.8,28.5,28.6,28.3,28.4,28.3,27.8,28.3,27.5,27.4,27.5],
    '2019': [27.7,28.4,28.8,29.3,29.4,28.8,28.7,27.9,27.4,27.0,27.6,27.7],
    '2020': [28.2,29.2,29.4,29.3,29.3,29.0,28.3,25.5,27.6,28.4,28.2,27.6],
    '2021': [27.3,28.0,28.0,28.7,28.7,28.7,28.3,28.0,28.2,27.8,27.1,27.8],
    '2022': [28.1,28.1,29.2,28.6,28.7,28.7,28.4,28.1,28.2,27.5,27.5,27.1],
    '2023': [27.1,24.1,28.3,28.8,29.0,29.0,28.7,29.3,27.6,27.5,28.0,28.3],
}
# Jaffna monthly temperature
jaffna_temp = {
    'hist': [25.5,26.5,28.3,29.9,29.5,29.0,28.6,28.3,28.3,27.7,26.7,25.8],
    '2018': [24.9,25.6,None,30.0,30.2,29.9,30.0,29.5,29.1,27.6,31.5,25.9],
    '2019': [24.9,27.2,28.6,30.4,31.3,31.1,30.3,29.3,28.8,27.6,27.5,26.4],
    '2020': [26.1,26.6,27.8,30.1,30.8,30.8,29.8,29.3,28.5,28.9,27.1,25.6],
    '2021': [25.9,25.5,27.8,29.8,30.1,30.0,29.9,29.8,30.0,28.1,26.9,26.1],
    '2022': [26.2,25.8,28.2,29.3,30.5,30.1,29.7,29.2,29.1,28.2,26.4,26.4],
    '2023': [25.1,25.4,28.1,30.2,30.1,30.6,30.1,30.3,29.7,28.5,27.4,27.2],
}
# Trincomalee monthly temperature
trinco_temp = {
    'hist': [26.0,26.8,27.9,29.4,30.5,30.5,30.1,29.9,29.6,28.2,27.0,26.2],
    '2018': [25.7,26.9,27.9,29.1,29.0,30.4,30.3,30.2,29.4,27.2,None,None],
    '2019': [26.3,27.5,28.5,29.9,31.4,31.8,30.9,30.4,29.6,27.5,27.8,27.5],
    '2020': [27.2,27.9,28.4,30.4,30.4,30.8,29.7,30.4,29.4,29.6,27.9,28.3],
    '2021': [26.4,26.6,28.2,29.7,29.8,30.5,30.2,30.1,30.0,28.3,26.5,27.5],
    '2022': [26.2,26.5,27.9,28.6,30.1,29.9,29.5,29.2,29.4,28.0,27.0,26.6],
    '2023': [25.7,26.6,27.9,33.7,29.7,31.1,30.9,31.2,30.0,28.1,26.9,27.5],
}
# Hambantota monthly temperature
hambantota_temp = {
    'hist': [26.3,26.6,27.4,28.1,28.1,27.8,27.7,27.3,27.2,27.1,26.7,26.4],
    '2018': [27.2,28.1,None,28.8,28.3,None,28.6,28.5,27.9,27.9,27.7,27.4],
    '2019': [28.0,28.7,28.5,29.5,29.4,29.4,29.0,27.8,27.5,27.0,27.7,27.3],
    '2020': [28.1,28.3,28.7,29.4,29.4,29.6,28.5,28.1,27.7,28.3,28.4,27.8],
    '2021': [27.1,28.2,28.0,29.0,29.1,29.0,28.6,28.4,28.2,28.0,27.8,27.4],
    '2022': [27.5,28.3,28.8,28.6,28.5,28.6,29.3,28.0,28.4,28.9,27.9,27.1],
    '2023': [26.9,27.2,28.2,29.5,28.8,29.3,29.3,29.1,27.2,27.3,27.9,27.6],
}
# Ratnapura monthly temperature
ratnapura_temp = {
    'hist': [27.2,27.8,28.3,28.5,27.9,27.3,27.1,27.1,27.0,27.1,27.1,27.1],
    '2018': [26.9,28.1,28.4,28.3,27.9,27.3,27.2,27.1,27.9,27.4,27.3,27.1],
    '2019': [27.6,28.3,28.7,29.2,28.8,27.9,27.9,27.1,27.0,27.1,27.7,27.3],
    '2020': [28.2,28.9,29.5,29.1,28.5,27.8,27.5,27.7,26.8,27.5,28.1,27.5],
    '2021': [27.3,28.0,28.0,28.6,27.9,27.5,27.3,27.1,27.2,27.1,26.6,27.7],
    '2022': [27.7,28.0,28.5,28.4,27.7,27.6,27.7,27.1,27.4,26.7,27.2,26.7],
    '2023': [26.8,27.8,28.2,28.7,28.5,27.9,27.8,28.9,26.7,27.3,28.0,27.5],
}
# Anuradhapura monthly temperature
anura_temp = {
    'hist': [25.3,26.5,28.3,29.2,28.8,28.8,28.8,28.8,28.6,27.7,26.4,25.5],
    '2018': [25.7,26.9,28.7,29.5,28.4,28.7,29.1,29.0,29.5,None,None,26.5],
    '2019': [25.9,27.8,29.6,30.3,30.5,30.3,30.1,29.1,29.0,27.4,27.8,26.3],
    '2020': [26.8,27.5,29.4,30.3,29.5,29.4,28.5,29.0,28.1,29.0,27.6,25.8],
    '2021': [26.3,26.9,28.5,29.5,28.9,29.1,29.1,29.0,29.2,28.0,26.9,26.7],
    '2022': [26.4,26.6,28.7,28.9,29.1,29.0,28.9,28.7,28.6,28.2,27.0,26.0],
    '2023': [25.4,26.6,28.5,29.6,29.3,30.0,29.9,30.7,29.2,28.3,27.9,27.3],
}

station_monthly_temps = {
    'Colombo': colombo_temp, 'Jaffna': jaffna_temp, 'Trincomalee': trinco_temp,
    'Hambantota': hambantota_temp, 'Ratnapura': ratnapura_temp, 'Anuradhapura': anura_temp
}

df_temp_annual = pd.DataFrame(temperature_data)

rows_temp = []
for station, data in station_monthly_temps.items():
    for i, month in enumerate(months):
        row = {'Station': station, 'Month': month, 'Month_Num': i+1,
               'Historical_1961_1990': data['hist'][i]}
        for yr in ['2018','2019','2020','2021','2022','2023']:
            row[f'Temp_{yr}'] = data[yr][i]
        rows_temp.append(row)

df_temp_monthly = pd.DataFrame(rows_temp)

# ============================================================
# 2. CLIMATE DATA — Rainfall (1.6.pdf)
# Monthly rainfall (mm) by station, 2018-2023
# ============================================================

# Colombo monthly rainfall (mm)
colombo_rain = {
    'hist': [58.2,72.8,128.0,245.6,392.4,184.9,121.9,119.5,245.4,365.4,314.4,175.3],
    '2018': [45.7,108.8,68.8,265.0,421.7,155.8,68.9,63.9,263.7,539.7,420.7,139.5],
    '2019': [15.4,157.0,41.4,193.8,126.9,257.2,136.1,288.4,609.8,354.9,433.6,250.3],
    '2020': [115.6,0.1,41.3,212.5,200.2,111.9,196.1,97.5,517.7,125.6,143.6,321.6],
    '2021': [132.4,45.9,148.6,325.6,351.4,317.3,278.3,164.0,189.4,324.2,483.4,95.6],
    '2022': [76.3,24.9,54.9,474.2,351.7,91.0,12.5,113.1,98.7,506.6,276.6,309.6],
    '2023': [114.9,79.3,208.0,261.7,322.0,104.4,102.4,82.3,722.2,636.6,421.7,337.5],
}
# Jaffna monthly rainfall (mm)
jaffna_rain = {
    'hist': [67.1,39.0,25.7,52.3,46.7,16.1,25.1,38.7,63.3,242.8,336.1,278.2],
    '2018': [14.6,20.9,48.6,18.5,102.9,22.0,0.2,27.0,62.5,297.7,373.3,132.6],
    '2019': [0.0,5.9,3.2,0.0,0.0,21.7,89.3,83.1,172.7,446.0,292.2,225.3],
    '2020': [23.2,17.6,0.0,30.7,39.9,2.7,118.5,33.2,212.6,23.3,339.7,872.9],
    '2021': [317.5,15.3,1.6,110.4,95.4,50.4,57.0,8.3,54.7,390.7,752.4,189.6],
    '2022': [181.2,108.3,18.5,185.1,10.3,5.3,73.1,95.0,2.8,479.4,263.2,201.8],
    '2023': [22.9,166.4,10.7,6.1,164.6,13.5,25.1,21.2,67.8,137.2,464.7,340.3],
}
# Trincomalee monthly rainfall (mm)
trinco_rain = {
    'hist': [115.7,105.4,55.5,49.2,50.2,37.5,60.2,74.3,92.8,222.1,352.9,264.6],
    '2018': [12.3,207.5,15.2,51.1,29.0,None,None,None,None,None,None,None],
    '2019': [16.6,126.6,0.0,4.7,None,None,None,None,None,None,None,None],
    '2020': [41.7,19.4,0.0,13.8,None,None,None,None,None,None,None,None],
    '2021': [229.5,41.4,17.9,73.2,None,None,None,None,None,None,None,None],
    '2022': [187.1,258.5,110.2,90.3,None,None,None,None,None,None,None,None],
    '2023': [115.8,187.2,87.0,45.2,None,None,None,None,None,None,None,None],
}
# Using annual totals for Trincomalee
trinco_annual = {
    'hist_total': 1580.2, '2018': 2031.3, '2019': 1525.9,
    '2020': 1496.9, '2021': 1691.5, '2022': 1816.6, '2023': 2261.7
}
# Hambantota monthly rainfall (mm)
hambantota_rain = {
    'hist': [55.1,47.6,65.4,99.6,85.1,59.0,45.5,56.3,75.2,152.2,187.5,121.1],
    '2018': [22.7,5.5,93.3,93.5,130.6,42.1,12.9,19.3,54.0,145.4,96.4,98.8],
    '2019': [1.6,100.1,4.2,79.1,50.6,29.5,28.6,164.5,460.3,363.1,197.3,255.2],
    '2020': [16.2,29.2,7.0,91.8,25.9,44.2,91.8,68.0,164.4,11.7,101.5,65.8],
    '2021': [75.5,2.3,111.7,29.7,122.0,23.2,112.0,54.5,81.3,160.7,229.2,205.0],
    '2022': [21.3,15.8,99.3,108.7,None,41.7,85.5,20.3,5.5,42.6,144.1,80.9],
    '2023': [72.4,138.4,23.3,40.4,104.8,3.7,10.2,30.1,468.0,508.6,238.1,403.9],
}
# Ratnapura monthly rainfall (mm)
ratnapura_rain = {
    'hist': [111.1,137.0,212.2,338.9,475.9,412.2,292.8,304.2,421.4,436.8,371.4,235.3],
    '2018': [14.0,91.6,185.1,394.2,586.4,467.7,160.9,185.4,284.7,438.8,394.4,169.3],
    '2019': [37.5,306.0,123.8,225.1,99.3,397.2,224.0,642.1,469.9,598.6,348.9,200.4],
    '2020': [122.5,21.4,150.1,191.6,737.1,328.0,253.2,192.9,590.8,207.4,437.7,214.5],
    '2021': [183.8,72.0,308.8,212.6,742.4,548.5,368.5,377.1,407.7,508.0,487.4,193.7],
    '2022': [204.2,150.9,299.5,432.0,794.1,232.5,259.9,529.8,212.1,685.5,342.0,234.9],
    '2023': [75.2,163.9,350.4,313.9,434.3,618.5,237.5,207.7,799.0,681.5,535.2,364.0],
}
# Anuradhapura monthly rainfall (mm)
anura_rain = {
    'hist': [79.2,55.4,68.7,151.6,84.3,9.4,27.1,39.8,74.0,254.5,322.7,118.1],
    '2018': [19.4,37.6,59.1,148.5,224.7,2.3,0.0,26.0,89.3,529.2,None,None],
    '2019': [0.0,87.5,0.0,155.7,3.9,0.2,1.5,96.3,79.7,258.6,None,None],
    '2020': [11.4,35.6,13.7,148.2,206.0,13.6,169.3,39.0,45.6,39.3,None,None],
    '2021': [168.6,18.8,40.5,131.0,90.6,3.0,72.1,106.2,132.6,281.5,None,None],
    '2022': [73.1,70.8,90.1,441.0,None,13.7,87.1,55.0,41.1,169.2,None,None],
    '2023': [149.3,69.1,72.2,274.5,121.2,1.8,0.0,2.6,48.5,257.3,None,None],
}
# Annual totals for Anuradhapura
anura_annual = {
    'hist_total': 1284.6, '2018': 1450.7, '2019': 1324.2,
    '2020': 1262.2, '2021': 1533.4, '2022': 1558.4, '2023': 1652.9
}

station_monthly_rain = {
    'Colombo': colombo_rain, 'Jaffna': jaffna_rain,
    'Hambantota': hambantota_rain, 'Ratnapura': ratnapura_rain
}

rows_rain = []
for station, data in station_monthly_rain.items():
    for i, month in enumerate(months):
        row = {'Station': station, 'Month': month, 'Month_Num': i+1,
               'Historical_Avg_1961_1990_mm': data['hist'][i]}
        for yr in ['2018','2019','2020','2021','2022','2023']:
            row[f'Rainfall_{yr}_mm'] = data[yr][i]
        rows_rain.append(row)

df_rain_monthly = pd.DataFrame(rows_rain)

# Annual rainfall summary
annual_rain_data = {
    'Station': ['Colombo','Jaffna','Trincomalee','Hambantota','Ratnapura','Anuradhapura'],
    'Historical_Avg_1961_1990_mm': [2423.8, 1231.1, 1580.2, 1049.6, 3749.2, 1284.6],
    'Annual_Total_2018_mm': [2562.2, 1120.8, 2031.3, 814.5, 3372.5, 1450.7],
    'Annual_Total_2019_mm': [2864.8, 1339.4, 1525.9, 1734.1, 3672.8, 1324.2],
    'Annual_Total_2020_mm': [2083.7, 1714.3, 1496.9, 717.5, 3447.2, 1262.2],
    'Annual_Total_2021_mm': [2856.1, 2043.3, 1691.5, 1207.1, 4410.5, 1533.4],
    'Annual_Total_2022_mm': [2390.1, 1624.0, 1816.6, 665.7, 4377.4, 1558.4],
    'Annual_Total_2023_mm': [3393.0, 1440.5, 2261.7, 2041.9, 4781.1, 1652.9],
}
df_rain_annual = pd.DataFrame(annual_rain_data)

# ============================================================
# 3. CLIMATE DATA — Relative Humidity (1.5.pdf)
# Average relative humidity (%) by station, 2019-2023 (Day/Night)
# ============================================================

humidity_data = {
    'Station': ['Colombo','Jaffna','Trincomalee','Hambantota','Ratnapura','Anuradhapura','Katugastota'],
    # Day (D) averages
    'Day_Avg_2019': [74, 75, 69, 78, 78, 68, 73],
    'Day_Avg_2020': [73, 74, 67, 76, 76, 70, 73],
    'Day_Avg_2021': [76, 76, 71, 76, 78, 72, 77],
    'Day_Avg_2022': [75, 77, 73, 75, 77, 73, 74],
    'Day_Avg_2023': [76, 76, 72, 78, 79, 71, 75],
    # Night (N) averages
    'Night_Avg_2019': [87, None, 85, 89, 95, 90, 93],
    'Night_Avg_2020': [86, None, 84, 88, 93, 91, 93],
    'Night_Avg_2021': [88, None, 87, 88, 92, 91, 86],
    'Night_Avg_2022': [86, None, 88, 87, 93, 93, 92],
    'Night_Avg_2023': [88, None, 87, 89, 94, 92, 93],
}
df_humidity = pd.DataFrame(humidity_data)

# ============================================================
# 4. PADDY YIELD DATA (5.20.pdf) — TARGET VARIABLE
# Production ('000 MT) and Average Yield (Kg/ha) by district
# Seasons: Maha 2020/21, Yala 2021, Maha 2021/22, Yala 2022, Maha 2022/23, Yala 2023
# ============================================================

districts = [
    'Sri Lanka (National)', 'Colombo', 'Gampaha', 'Kalutara', 'Kandy', 'Matale',
    'Nuwara Eliya', 'Galle', 'Matara', 'Hambantota', 'Jaffna', 'Mannar',
    'Vavuniya', 'Mullaitivu', 'Kilinochchi', 'Batticaloa', 'Ampara',
    'Trincomalee', 'Kurunegala', 'Puttalam', 'Anuradhapura', 'Polonnaruwa',
    'Badulla', 'Moneragala', 'Ratnapura', 'Kegalle'
]

# Production ('000 MT) — 6 seasons
production_data = {
    'Maha_2020_21': [3061,12,39,40,46,96,14,36,39,179,20,101,77,92,85,221,365,157,285,61,461,307,97,154,51,26],
    'Yala_2021':    [2088,5,22,26,21,51,6,19,41,175,None,13,27,37,41,117,314,123,274,59,234,300,52,78,38,15],
    'Maha_2021_22': [1931,8,27,27,31,60,11,22,29,125,15,51,42,43,60,96,222,98,260,40,261,183,62,100,37,21],
    'Yala_2022':    [1462,5,21,23,26,32,6,18,28,133,None,7,22,23,27,75,222,92,157,31,156,222,36,52,33,15],
    'Maha_2022_23': [2696,10,36,33,38,77,11,24,39,178,29,74,62,76,80,195,319,142,293,58,363,271,80,140,47,24],
    'Yala_2023':    [1817,4,18,21,29,41,6,9,23,146,None,11,21,24,24,105,262,127,206,56,224,287,51,65,37,18],
}

# Average Yield (Kg/ha) — 6 seasons
yield_data = {
    'Maha_2020_21': [4307,3723,3751,3358,4720,5669,5020,3403,3585,5883,2549,5228,4253,4266,3500,3809,4780,4250,3775,3746,5098,5220,4859,4599,4465,4163],
    'Yala_2021':    [4309,2455,2991,3048,2945,4639,3917,2897,3727,5814,None,4931,5638,5287,4620,4665,5229,5267,4024,3950,4691,5441,5088,5034,4119,2991],
    'Maha_2021_22': [2853,2521,2842,2563,3235,3339,3922,2514,2764,3969,2176,2662,2373,2305,2485,1639,2857,2662,3229,2415,2873,3103,3027,2987,3365,3499],
    'Yala_2022':    [3207,2207,2493,2330,3227,2768,3704,2194,2730,4612,None,3425,4368,3558,2945,2950,3708,4026,2775,2755,3248,4288,3349,3414,3356,2548],
    'Maha_2022_23': [3554,2855,3453,2735,3610,4218,3905,2532,3406,5468,2889,3497,2861,3152,3258,3088,4172,3138,3760,3570,3849,4416,3662,4003,3761,3581],
    'Yala_2023':    [3822,2371,2557,2487,3762,3976,4119,2169,2999,5087,None,4826,4071,4418,3988,3557,4338,4771,3447,3810,4302,4918,4554,4026,4195,2974],
}

# Build long-format yield DataFrame
yield_rows = []
for i, dist in enumerate(districts):
    for season_key in production_data.keys():
        prod = production_data[season_key][i]
        yld = yield_data[season_key][i]
        if season_key.startswith('Maha'):
            season = 'Maha'
            year_str = season_key.replace('Maha_','').replace('_','/')
        else:
            season = 'Yala'
            year_str = season_key.replace('Yala_','')
        yield_rows.append({
            'District': dist,
            'Season': season,
            'Agricultural_Year': year_str,
            'Production_000_MT': prod,
            'Average_Yield_Kg_per_Ha': yld,
        })

df_yield = pd.DataFrame(yield_rows)

# ============================================================
# 5. IRRIGATION SCHEME DATA (5.3.pdf)
# Extent sown and harvested by irrigation scheme (national), 2014-2023
# ============================================================

irrigation_rows = []
years_irr = list(range(2014, 2024))

# Maha sown
maha_major_sown =  [304974,354300,345154,259734,322217,347970,349744,352875,356063,369091]
maha_minor_sown =  [144787,203836,203001,110937,148616,195424,200204,196722,203168,206524]
maha_rain_sown =   [201528,214490,207850,171885,196358,204633,202300,220643,216615,236986]
maha_total_sown =  [651289,772626,756005,542556,667191,748027,752248,770240,775846,812601]

maha_major_harv =  [300221,336288,340060,240860,318626,343841,342069,351492,354711,368698]
maha_minor_harv =  [127285,195768,201739, 71535,133325,190789,198247,195592,200901,204541]
maha_rain_harv =   [152351,202911,200925, 70461,167977,189490,199595,215327,210536,234627]
maha_total_harv =  [579857,734967,742724,382856,619928,724120,739911,762411,766148,807866]

yala_major_sown =  [187743,302948,263704,176965,237645,256582,286666,310669,297519,320176]
yala_minor_sown =  [ 79189,123375, 92199, 42537, 80590,124265,102553,124507,116588,121856]
yala_rain_sown =   [ 46043, 54339, 29415, 29621, 46363, 35828, 66987, 66291, 67562, 63044]
yala_total_sown =  [312975,480662,385318,249123,373763,368906,456206,501467,481669,505076]

yala_major_harv =  [185967,301587,263064,174381,237645,249999,285659,309294,297185,316772]
yala_minor_harv =  [ 73983,121802, 88016, 38378, 80590, 68005,100114,122641,116075,117005]
yala_rain_harv =   [ 40775, 52384, 28890, 23720, 44731, 28006, 64970, 64826, 67029, 57895]
yala_total_harv =  [300725,475773,379970,236479,362966,346010,450743,496761,480289,491672]

for i, yr in enumerate(years_irr):
    # Maha row
    maha_sown = maha_total_sown[i]
    maha_harv = maha_total_harv[i]
    irrigation_rows.append({
        'Year': yr, 'Season': 'Maha',
        'Major_Scheme_Sown_Ha': maha_major_sown[i],
        'Minor_Scheme_Sown_Ha': maha_minor_sown[i],
        'Rainfed_Sown_Ha': maha_rain_sown[i],
        'Total_Sown_Ha': maha_sown,
        'Pct_Major_Sown': round(100*maha_major_sown[i]/maha_sown, 2),
        'Pct_Minor_Sown': round(100*maha_minor_sown[i]/maha_sown, 2),
        'Pct_Rainfed_Sown': round(100*maha_rain_sown[i]/maha_sown, 2),
        'Major_Scheme_Harv_Ha': maha_major_harv[i],
        'Minor_Scheme_Harv_Ha': maha_minor_harv[i],
        'Rainfed_Harv_Ha': maha_rain_harv[i],
        'Total_Harv_Ha': maha_harv,
        'Harvest_Rate_Pct': round(100*maha_harv/maha_sown, 2),
    })
    # Yala row
    yala_sown = yala_total_sown[i]
    yala_harv = yala_total_harv[i]
    irrigation_rows.append({
        'Year': yr, 'Season': 'Yala',
        'Major_Scheme_Sown_Ha': yala_major_sown[i],
        'Minor_Scheme_Sown_Ha': yala_minor_sown[i],
        'Rainfed_Sown_Ha': yala_rain_sown[i],
        'Total_Sown_Ha': yala_sown,
        'Pct_Major_Sown': round(100*yala_major_sown[i]/yala_sown, 2),
        'Pct_Minor_Sown': round(100*yala_minor_sown[i]/yala_sown, 2),
        'Pct_Rainfed_Sown': round(100*yala_rain_sown[i]/yala_sown, 2),
        'Major_Scheme_Harv_Ha': yala_major_harv[i],
        'Minor_Scheme_Harv_Ha': yala_minor_harv[i],
        'Rainfed_Harv_Ha': yala_rain_harv[i],
        'Total_Harv_Ha': yala_harv,
        'Harvest_Rate_Pct': round(100*yala_harv/yala_sown, 2),
    })

df_irrigation = pd.DataFrame(irrigation_rows)

# ============================================================
# 6. SEED VARIETY DATA (5.7.pdf)
# Extent sown by variety and season, 2014-2023
# ============================================================

seed_rows = []
years_seed = list(range(2014, 2024))

maha_short_red =  [61171, 91171,101488, 23341, 47590, 38456, 21129, 32668, 15243, 14891]
maha_long_red =   [110774,126712,132624,123334,171975,140931,141245,172186,177328,214971]
maha_short_wht =  [184132,177201,210580,166064,141680,246079,192910,165764,199839,299478]
maha_long_wht =   [286938,372917,302786,224927,301132,314809,393755,397154,380432,279050]
maha_others =     [  8274,  4625,  8527,  4890,  4814,  7752,  3209,  2468,  3004,  4211]
maha_total_seed = [651289,772626,756005,542556,667191,748027,752248,770240,775846,812601]

yala_short_red =  [ 34513, 27613, 36489, 13726,  9289, 14723,  9729, 16995,  8303,  5628]
yala_long_red =   [ 91782,106928, 61735, 72158, 78585, 87079,117519,113256,119666,122426]
yala_short_wht =  [ 59981, 89233, 90885, 42862,116874,124265, 70667,106852, 84266, 88576]
yala_long_wht =   [125570,254840,190543,118063,167788,134568,256461,261983,266798,285442]
yala_others =     [  1133,  2048,  5666,  2314,  1227,  8271,  1830,  2381,  2636,  3004]
yala_total_seed = [312979,480662,385318,249123,373763,368906,456206,501467,481669,505076]

for i, yr in enumerate(years_seed):
    mt = maha_total_seed[i]
    seed_rows.append({
        'Year': yr, 'Season': 'Maha',
        'Short_Grain_Red_Ha': maha_short_red[i],
        'Long_Grain_Red_Ha':  maha_long_red[i],
        'Short_Grain_White_Ha': maha_short_wht[i],
        'Long_Grain_White_Ha':  maha_long_wht[i],
        'Others_Ha': maha_others[i],
        'Total_Ha': mt,
        'Pct_Short_Red':   round(100*maha_short_red[i]/mt, 2),
        'Pct_Long_Red':    round(100*maha_long_red[i]/mt, 2),
        'Pct_Short_White': round(100*maha_short_wht[i]/mt, 2),
        'Pct_Long_White':  round(100*maha_long_wht[i]/mt, 2),
    })
    yt = yala_total_seed[i]
    seed_rows.append({
        'Year': yr, 'Season': 'Yala',
        'Short_Grain_Red_Ha': yala_short_red[i],
        'Long_Grain_Red_Ha':  yala_long_red[i],
        'Short_Grain_White_Ha': yala_short_wht[i],
        'Long_Grain_White_Ha':  yala_long_wht[i],
        'Others_Ha': yala_others[i],
        'Total_Ha': yt,
        'Pct_Short_Red':   round(100*yala_short_red[i]/yt, 2),
        'Pct_Long_Red':    round(100*yala_long_red[i]/yt, 2),
        'Pct_Short_White': round(100*yala_short_wht[i]/yt, 2),
        'Pct_Long_White':  round(100*yala_long_wht[i]/yt, 2),
    })

df_seed = pd.DataFrame(seed_rows)

# ============================================================
# 7. FARMING METHODS DATA (5.13.pdf)
# Weeding and insecticide use by season, 2011-2018
# ============================================================

farming_rows = []
years_farm = list(range(2011, 2019))

maha_hand   = [104445,113262, 73874, 84051, 99767,130942, 77699,102652]
maha_weedic = [564530,561299,679266,531792,646738,600730,421003,536969]
maha_water  = [  7272,  6656, 11430,  9765,  7218,  9690,  9231,  9884]
maha_unw    = [ 22912, 20858, 15069, 25681, 18903, 14643, 34623, 17686]
maha_ins    = [500452,210228,588196,456271,555308,525055,316814,491866]
maha_no_ins = [198707,491847,191439,195018,217318,230950,225742,175325]
maha_farm_t = [730136,702075,779635,651289,772626,756005,542556,667191]

yala_hand   = [ 54986, 46357, 45027, 27739, 47914, 37610, 19530, 47900]
yala_weedic = [414475,310637,391111,277809,423140,334712,220545,312276]
yala_water  = [  6591,  4536,  4883,  2335,  4641,  5513,  3151,  3214]
yala_unw    = [ 13520,  3012,  6592,  5096,  4967,  7483,  5897, 10373]
yala_ins    = [338649,123808,319326,215298,330415,233403,153076,260463]
yala_no_ins = [150923,240734,128287, 97681,150247,151915, 96047,113300]
yala_farm_t = [493005,364542,447613,312979,480662,385318,249123,373763]

for i, yr in enumerate(years_farm):
    mt = maha_farm_t[i]
    farming_rows.append({
        'Year': yr, 'Season': 'Maha',
        'Hand_Weeded_Ha': maha_hand[i],
        'Weedicide_Used_Ha': maha_weedic[i],
        'Water_Weeding_Ha': maha_water[i],
        'Unweeded_Ha': maha_unw[i],
        'Total_Ha': mt,
        'Pct_Hand_Weeded':  round(100*maha_hand[i]/mt, 2),
        'Pct_Weedicide':    round(100*maha_weedic[i]/mt, 2),
        'Pct_Water_Weed':   round(100*maha_water[i]/mt, 2),
        'Pct_Unweeded':     round(100*maha_unw[i]/mt, 2),
        'Used_Insecticide_Ha': maha_ins[i],
        'No_Insecticide_Ha':   maha_no_ins[i],
        'Pct_Insecticide_Used': round(100*maha_ins[i]/(maha_ins[i]+maha_no_ins[i]), 2),
    })
    yt = yala_farm_t[i]
    farming_rows.append({
        'Year': yr, 'Season': 'Yala',
        'Hand_Weeded_Ha': yala_hand[i],
        'Weedicide_Used_Ha': yala_weedic[i],
        'Water_Weeding_Ha': yala_water[i],
        'Unweeded_Ha': yala_unw[i],
        'Total_Ha': yt,
        'Pct_Hand_Weeded':  round(100*yala_hand[i]/yt, 2),
        'Pct_Weedicide':    round(100*yala_weedic[i]/yt, 2),
        'Pct_Water_Weed':   round(100*yala_water[i]/yt, 2),
        'Pct_Unweeded':     round(100*yala_unw[i]/yt, 2),
        'Used_Insecticide_Ha': yala_ins[i],
        'No_Insecticide_Ha':   yala_no_ins[i],
        'Pct_Insecticide_Used': round(100*yala_ins[i]/(yala_ins[i]+yala_no_ins[i]), 2),
    })

df_farming = pd.DataFrame(farming_rows)

# ============================================================
# 8. FERTILIZER DATA (5.16.pdf)
# Fertilizer type by season/district (national summary)
# ============================================================

fertilizer_data = {
    'Season_Year': ['Maha_2014_15', 'Yala_2015', 'Maha_2015_16',
                    'Yala_2016', 'Maha_2016_17', 'Yala_2017', 'Maha_2017_18', 'Yala_2018'],
    'Season': ['Maha','Yala','Maha','Yala','Maha','Yala','Maha','Yala'],
    'Agri_Year': ['2014/15','2015','2015/16','2016','2016/17','2017','2017/18','2018'],
    'Total_Sown_Ha':     [772626, 480662, 756005, 385318, 542556, 249123, 667191, 373763],
    'Chemical_Only_Ha':  [492102, 292427, None, None, None, None, None, None],
    'Organic_Only_Ha':   [  6413,    691, None, None, None, None, None, None],
    'Both_Chem_Org_Ha':  [273036, 186215, None, None, None, None, None, None],
    'No_Fertilizer_Ha':  [  1075,   1329, None, None, None, None, None, None],
    'Pct_Chemical_Only': [63.7, 60.8, None, None, None, None, None, None],
    'Pct_Organic_Only':  [ 0.8,  0.1, None, None, None, None, None, None],
    'Pct_Both':          [35.3, 38.7, None, None, None, None, None, None],
    'Pct_None':          [ 0.1,  0.3, None, None, None, None, None, None],
}
df_fertilizer = pd.DataFrame(fertilizer_data)

# ============================================================
# 9. CROP CULTIVATION EXTENT DATA (5.1.pdf)
# Area under various crops 2016-2023
# ============================================================

crop_extent_data = {
    'Crop': ['Tea','Rubber','Coconut','Cinnamon','Coffee','Cocoa','Pepper','Cardamom',
             'Paddy_Total','Paddy_Maha','Paddy_Yala',
             'Kurakkan_Total','Maize_Total','Green_Gram_Total',
             'Cowpea_Total','Gingelly_Total','Ground_Nuts_Total',
             'Manioc_Total','Sweet_Potatoes_Total','Potatoes_Total','Chillies_Green_Total'],
    '2016': [216515,120867,440453,30130,7534,2240,39515,1242,
             1141323,756005,385318,6151,67630,11302,8220,14044,19975,22754,4487,5754,15267],
    '2017': [202540,136632,452550,29415,6580,1987,42989,1257,
             791679,542556,249123,4205,52544,7371,6807,9065,12639,22087,3786,4457,10937],
    '2018': [202540,136875,455330,33094,7005,2225,43508,870,
             1040954,667191,373763,6770,70895,8615,9499,11873,15752,22360,4200,5174,13553],
    '2019': [200296,137608,503452,33924,5741,2000,45267,863,
             1116933,748027,368906,4192,63450,6156,7196,6035,14527,20592,3254,5432,10981],
    '2020': [264688,137288,505217,35462,5832,1815,48274,745,
             1208454,752248,456206,4570,78249,10889,11518,11654,19508,20689,4065,3565,13580],
    '2021': [266509,138034,456137,37028,5857,1825,46235,778,
             1271707,770240,501467,6138,106757,17841,10431,17228,18537,20992,4017,4623,12301],
    '2022': [267187,138511,460339,38006,5606,1789,48179,703,
             1257515,775846,481669,9000,84158,11899,14338,16222,16656,21091,4109,3455,12096],
    '2023': [268829, 98393,480215,35134,5281,1753,46600,547,
             1317677,812601,505076,21028,75982,12655,12248,13785,16597,21968,4472,2813,12138],
}
df_crops = pd.DataFrame(crop_extent_data)

# ============================================================
# 10. BUILD MAIN TRAINING DATASET
# Join all features for the model
# ============================================================

# District → nearest weather station mapping
district_station_map = {
    'Colombo':        'Colombo',
    'Gampaha':        'Colombo',
    'Kalutara':       'Colombo',
    'Kandy':          'Ratnapura',
    'Matale':         'Anuradhapura',
    'Nuwara Eliya':   'Ratnapura',
    'Galle':          'Hambantota',
    'Matara':         'Hambantota',
    'Hambantota':     'Hambantota',
    'Jaffna':         'Jaffna',
    'Mannar':         'Jaffna',
    'Vavuniya':       'Anuradhapura',
    'Mullaitivu':     'Trincomalee',
    'Kilinochchi':    'Jaffna',
    'Batticaloa':     'Trincomalee',
    'Ampara':         'Trincomalee',
    'Trincomalee':    'Trincomalee',
    'Kurunegala':     'Anuradhapura',
    'Puttalam':       'Anuradhapura',
    'Anuradhapura':   'Anuradhapura',
    'Polonnaruwa':    'Anuradhapura',
    'Badulla':        'Ratnapura',
    'Moneragala':     'Ratnapura',
    'Ratnapura':      'Ratnapura',
    'Kegalle':        'Ratnapura',
}

# Maha season = Oct–Mar (months 10,11,12,1,2,3)
# Yala season = Apr–Sep (months 4,5,6,7,8,9)
maha_months = [10, 11, 12, 1, 2, 3]
yala_months  = [4, 5, 6, 7, 8, 9]

def get_seasonal_climate(station, season, year, df_temp, df_rain):
    """Compute seasonal avg temperature and total rainfall for a station/season/year"""
    s_months = maha_months if season == 'Maha' else yala_months
    # For Maha, climate year spans Oct-Dec of (year-1) and Jan-Mar of year
    # For simplicity we use the single calendar year for the reference year
    yr_col = str(year)
    t_col = f'Temp_{yr_col}'
    r_col = f'Rainfall_{yr_col}_mm'

    temp_df = df_temp[df_temp['Station'] == station]
    rain_df = df_rain[df_rain['Station'] == station]

    temps, rains = [], []
    for m in s_months:
        t_row = temp_df[temp_df['Month_Num'] == m]
        r_row = rain_df[rain_df['Month_Num'] == m]
        if t_col in temp_df.columns and not t_row.empty:
            v = t_row[t_col].values[0]
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                temps.append(v)
        if r_col in rain_df.columns and not r_row.empty:
            v = r_row[r_col].values[0]
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                rains.append(v)

    avg_temp = round(np.mean(temps), 2) if temps else None
    total_rain = round(sum(rains), 1) if rains else None
    return avg_temp, total_rain

def get_humidity(station, year, df_hum):
    """Get average daytime humidity for a station/year"""
    col = f'Day_Avg_{year}'
    row = df_hum[df_hum['Station'] == station]
    if not row.empty and col in df_hum.columns:
        v = row[col].values[0]
        return v if v is not None else None
    return None

def get_irrigation_pcts(season, year):
    """Get irrigation percentages for a given season/year"""
    row = df_irrigation[(df_irrigation['Season'] == season) & (df_irrigation['Year'] == year)]
    if not row.empty:
        return (row['Pct_Major_Sown'].values[0],
                row['Pct_Minor_Sown'].values[0],
                row['Pct_Rainfed_Sown'].values[0],
                row['Harvest_Rate_Pct'].values[0])
    return None, None, None, None

def get_seed_pcts(season, year):
    """Get seed variety percentages for a given season/year"""
    row = df_seed[(df_seed['Season'] == season) & (df_seed['Year'] == year)]
    if not row.empty:
        return (row['Pct_Short_Red'].values[0],
                row['Pct_Long_Red'].values[0],
                row['Pct_Short_White'].values[0],
                row['Pct_Long_White'].values[0])
    return None, None, None, None

def get_farming_pcts(season, year):
    """Get weeding/insecticide percentages"""
    row = df_farming[(df_farming['Season'] == season) & (df_farming['Year'] == year)]
    if not row.empty:
        return (row['Pct_Weedicide'].values[0],
                row['Pct_Hand_Weeded'].values[0],
                row['Pct_Insecticide_Used'].values[0])
    return None, None, None

# Season → calendar year mapping for climate lookup
season_year_map = {
    ('Maha', '2020/21'): 2021,
    ('Yala', '2021'):    2021,
    ('Maha', '2021/22'): 2022,
    ('Yala', '2022'):    2022,
    ('Maha', '2022/23'): 2023,
    ('Yala', '2023'):    2023,
}

# Season → irrigation/seed/farming year
season_agri_year_map = {
    ('Maha', '2020/21'): 2020,
    ('Yala', '2021'):    2021,
    ('Maha', '2021/22'): 2021,
    ('Yala', '2022'):    2022,
    ('Maha', '2022/23'): 2022,
    ('Yala', '2023'):    2023,
}

main_rows = []

for _, yrow in df_yield.iterrows():
    dist = yrow['District']
    if dist == 'Sri Lanka (National)':
        continue  # Skip national row; keep district rows

    season = yrow['Season']
    agri_yr = yrow['Agricultural_Year']
    prod = yrow['Production_000_MT']
    yld = yrow['Average_Yield_Kg_per_Ha']

    if pd.isna(yld):
        continue  # Skip if no yield data

    climate_yr = season_year_map.get((season, agri_yr))
    irr_yr = season_agri_year_map.get((season, agri_yr))

    station = district_station_map.get(dist, 'Anuradhapura')

    # Climate features
    avg_temp, total_rain = get_seasonal_climate(station, season, climate_yr, df_temp_monthly, df_rain_monthly)

    # Annual temperature and rainfall (for context)
    t_col = f'Annual_Avg_{climate_yr}'
    r_col = f'Annual_Total_{climate_yr}_mm'
    ann_temp = df_temp_annual[df_temp_annual['Station'] == station][t_col].values[0] \
        if t_col in df_temp_annual.columns and station in df_temp_annual['Station'].values else None
    ann_rain = df_rain_annual[df_rain_annual['Station'] == station][r_col].values[0] \
        if r_col in df_rain_annual.columns and station in df_rain_annual['Station'].values else None

    # Humidity
    hum = get_humidity(station, climate_yr, df_humidity)

    # Irrigation
    pct_major, pct_minor, pct_rain_irr, harv_rate = get_irrigation_pcts(season, irr_yr)

    # Seed variety
    pct_sr, pct_lr, pct_sw, pct_lw = get_seed_pcts(season, irr_yr)

    # Farming methods (only available 2011-2018 → use 2018 as proxy for later years)
    farm_yr = min(irr_yr, 2018)
    pct_weed, pct_hand, pct_insect = get_farming_pcts(season, farm_yr)

    main_rows.append({
        'District': dist,
        'Nearest_Weather_Station': station,
        'Season': season,
        'Agricultural_Year': agri_yr,
        'Climate_Year': climate_yr,
        # Climate
        'Seasonal_Avg_Temperature_C': avg_temp,
        'Seasonal_Total_Rainfall_mm': total_rain,
        'Annual_Avg_Temperature_C': ann_temp,
        'Annual_Total_Rainfall_mm': ann_rain,
        'Avg_Daytime_Humidity_Pct': hum,
        # Irrigation (harvesting method proxy)
        'Pct_Major_Irrigation': pct_major,
        'Pct_Minor_Irrigation': pct_minor,
        'Pct_Rainfed': pct_rain_irr,
        'Harvest_Rate_Pct': harv_rate,
        # Seed variety
        'Pct_Short_Grain_Red': pct_sr,
        'Pct_Long_Grain_Red': pct_lr,
        'Pct_Short_Grain_White': pct_sw,
        'Pct_Long_Grain_White': pct_lw,
        # Farming methods
        'Pct_Weedicide_Used': pct_weed,
        'Pct_Hand_Weeded': pct_hand,
        'Pct_Insecticide_Used': pct_insect,
        # Target
        'Production_000_MT': prod,
        'Yield_Kg_per_Ha': yld,   # ← TARGET VARIABLE
    })

df_main = pd.DataFrame(main_rows)

# Season encoding
df_main['Season_Encoded'] = df_main['Season'].map({'Maha': 0, 'Yala': 1})

# Numeric year for model
def extract_numeric_year(yr_str):
    if '/' in str(yr_str):
        return int(str(yr_str).split('/')[0])
    return int(yr_str)

df_main['Year_Numeric'] = df_main['Agricultural_Year'].apply(extract_numeric_year)

# Sort
df_main = df_main.sort_values(['Year_Numeric','Season','District']).reset_index(drop=True)

# ============================================================
# 11. WRITE TO EXCEL
# ============================================================

df_temp_annual = pd.DataFrame(temperature_data)

output_path = "/Users/ranwalagekasun/Desktop/IBS/Sem 6/Sig. Pro/SriLanka_Agriculture_Database.xlsx"

with pd.ExcelWriter(output_path, engine='openpyxl') as writer:

    # ── Sheet 1: Main Training Dataset ──
    df_main.to_excel(writer, sheet_name='Main_Training_Dataset', index=False)

    # ── Sheet 2: Paddy Yield by District ──
    df_yield.to_excel(writer, sheet_name='Paddy_Yield_by_District', index=False)

    # ── Sheet 3: Temperature Annual ──
    pd.DataFrame(temperature_data).to_excel(writer, sheet_name='Temperature_Annual', index=False)

    # ── Sheet 4: Temperature Monthly ──
    df_temp_monthly.to_excel(writer, sheet_name='Temperature_Monthly', index=False)

    # ── Sheet 5: Rainfall Annual ──
    df_rain_annual.to_excel(writer, sheet_name='Rainfall_Annual', index=False)

    # ── Sheet 6: Rainfall Monthly ──
    df_rain_monthly.to_excel(writer, sheet_name='Rainfall_Monthly', index=False)

    # ── Sheet 7: Humidity ──
    df_humidity.to_excel(writer, sheet_name='Humidity_by_Station', index=False)

    # ── Sheet 8: Irrigation Scheme ──
    df_irrigation.to_excel(writer, sheet_name='Irrigation_Scheme', index=False)

    # ── Sheet 9: Seed Variety ──
    df_seed.to_excel(writer, sheet_name='Seed_Variety', index=False)

    # ── Sheet 10: Farming Methods ──
    df_farming.to_excel(writer, sheet_name='Farming_Methods', index=False)

    # ── Sheet 11: Fertilizer ──
    df_fertilizer.to_excel(writer, sheet_name='Fertilizer_Use', index=False)

    # ── Sheet 12: Crop Extent ──
    df_crops.to_excel(writer, sheet_name='Crop_Cultivated_Extent', index=False)

# ── Apply styling ──
wb = openpyxl.load_workbook(output_path)

header_fill   = PatternFill("solid", fgColor="1F4E79")
subhead_fill  = PatternFill("solid", fgColor="2E75B6")
target_fill   = PatternFill("solid", fgColor="C00000")
alt_row_fill  = PatternFill("solid", fgColor="EBF3FB")
header_font   = Font(bold=True, color="FFFFFF", size=11)
target_font   = Font(bold=True, color="FFFFFF", size=11)
border_side   = Side(style='thin', color="BFBFBF")
thin_border   = Border(left=border_side, right=border_side,
                       top=border_side, bottom=border_side)

for ws in wb.worksheets:
    # Header row styling
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = thin_border

    # Highlight target column on Main sheet
    if ws.title == 'Main_Training_Dataset':
        for col_idx, cell in enumerate(ws[1], 1):
            if cell.value == 'Yield_Kg_per_Ha':
                target_col = col_idx
                cell.fill = target_fill
                cell.font = target_font
                for row in ws.iter_rows(min_row=2, min_col=target_col, max_col=target_col):
                    for c in row:
                        c.fill = PatternFill("solid", fgColor="FFE0E0")
                        c.font = Font(bold=True, color="C00000")
                break

    # Alternating row colours and borders
    for row_idx, row in enumerate(ws.iter_rows(min_row=2), start=2):
        for cell in row:
            cell.border = thin_border
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if row_idx % 2 == 0:
                if cell.fill.fgColor.rgb not in ('FFE0E0',):
                    cell.fill = alt_row_fill

    # Auto-width columns
    for col in ws.columns:
        max_len = max((len(str(c.value)) if c.value else 0 for c in col), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 30)

    ws.freeze_panes = 'A2'
    ws.sheet_view.showGridLines = True

# Add a Data Dictionary sheet
dd_ws = wb.create_sheet('Data_Dictionary', 0)
dd_ws.title = 'Data_Dictionary'

dd_data = [
    ('Field Name', 'Source', 'Description', 'Unit'),
    ('District', '5.20.pdf', 'Sri Lanka administrative district', '-'),
    ('Nearest_Weather_Station', 'Mapping', 'Closest observation station to district', '-'),
    ('Season', '5.20.pdf', 'Paddy cultivation season', 'Maha/Yala'),
    ('Agricultural_Year', '5.20.pdf', 'Growing year (Maha spans two calendar years)', '-'),
    ('Climate_Year', 'Derived', 'Calendar year used for climate lookup', 'Year'),
    ('Seasonal_Avg_Temperature_C', '1.3.pdf', 'Average temperature during Maha (Oct-Mar) or Yala (Apr-Sep)', '°C'),
    ('Seasonal_Total_Rainfall_mm', '1.6.pdf', 'Total rainfall during Maha or Yala season months', 'mm'),
    ('Annual_Avg_Temperature_C', '1.3.pdf', 'Annual average temperature at nearest station', '°C'),
    ('Annual_Total_Rainfall_mm', '1.6.pdf', 'Annual total rainfall at nearest station', 'mm'),
    ('Avg_Daytime_Humidity_Pct', '1.5.pdf', 'Average daytime relative humidity at nearest station', '%'),
    ('Pct_Major_Irrigation', '5.3.pdf', '% of national paddy area under major irrigation schemes', '%'),
    ('Pct_Minor_Irrigation', '5.3.pdf', '% of national paddy area under minor irrigation schemes', '%'),
    ('Pct_Rainfed', '5.3.pdf', '% of national paddy area that is rainfed (no irrigation)', '%'),
    ('Harvest_Rate_Pct', '5.3.pdf', 'National harvest rate (harvested/sown × 100)', '%'),
    ('Pct_Short_Grain_Red', '5.7.pdf', '% of sown area using short grain red variety', '%'),
    ('Pct_Long_Grain_Red', '5.7.pdf', '% of sown area using long grain red variety', '%'),
    ('Pct_Short_Grain_White', '5.7.pdf', '% of sown area using short grain white variety', '%'),
    ('Pct_Long_Grain_White', '5.7.pdf', '% of sown area using long grain white variety', '%'),
    ('Pct_Weedicide_Used', '5.13.pdf', '% of area where chemical weedicide was applied', '%'),
    ('Pct_Hand_Weeded', '5.13.pdf', '% of area that was hand-weeded', '%'),
    ('Pct_Insecticide_Used', '5.13.pdf', '% of area where insecticide was applied', '%'),
    ('Production_000_MT', '5.20.pdf', 'Total paddy production in district (thousand metric tons)', "'000 MT"),
    ('Yield_Kg_per_Ha', '5.20.pdf', '*** TARGET VARIABLE *** Average paddy yield per net harvested hectare', 'Kg/Ha'),
    ('Season_Encoded', 'Derived', 'Numeric encoding: Maha=0, Yala=1', '0/1'),
    ('Year_Numeric', 'Derived', 'Numeric starting year of agricultural season', 'Year'),
]

for i, row in enumerate(dd_data, 1):
    for j, val in enumerate(row, 1):
        c = dd_ws.cell(row=i, column=j, value=val)
        if i == 1:
            c.fill = header_fill
            c.font = header_font
            c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        elif row[0] == 'Yield_Kg_per_Ha':
            c.fill = PatternFill("solid", fgColor="FFE0E0")
            c.font = Font(bold=True, color="C00000")
        elif i % 2 == 0:
            c.fill = alt_row_fill
        c.border = thin_border

for col in dd_ws.columns:
    max_len = max((len(str(c.value)) if c.value else 0 for c in col), default=8)
    dd_ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 60)

dd_ws.freeze_panes = 'A2'

wb.save(output_path)
print(f"\n✓ Database created: {output_path}")
print(f"\nSheets created:")
for sheet in wb.sheetnames:
    ws = wb[sheet]
    print(f"  • {sheet}: {ws.max_row-1} data rows × {ws.max_column} columns")

print(f"\nMain Training Dataset summary:")
print(f"  Rows: {len(df_main)}")
print(f"  Districts: {df_main['District'].nunique()}")
print(f"  Seasons: {df_main['Season'].value_counts().to_dict()}")
print(f"  Yield range: {df_main['Yield_Kg_per_Ha'].min()} – {df_main['Yield_Kg_per_Ha'].max()} Kg/Ha")
print(f"\nFeature columns: {[c for c in df_main.columns if c != 'Yield_Kg_per_Ha']}")
print(f"Target column: Yield_Kg_per_Ha")
