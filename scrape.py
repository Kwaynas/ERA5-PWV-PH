#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 24 13:15:21 2024

@author: kwaynas
"""
# %% Imports
from scipy import interpolate
from scipy import interpolate as ip
import os
import requests
import calendar
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import warnings
import gzip
import zipfile
import shutil
from time import sleep
import cdsapi
import xarray as xr
import math
from itertools import product
import functools as ft
from scipy import constants
import time
import xarray as xr
warnings.filterwarnings('ignore')

# %% Functions and Constants

R = constants.R # J/mol-K
G = constants.g # m/s^2
M_W = 18.0167/1000 # kg/mol
M_A = 28.966/1000 # kg/mol
EPSILON = M_W/M_A
RHO_W = 1000 # kg/m^3
L = 2.25E6 # J/kg
E_0 = 6.110 # hPa
T_0 = 273.15 # K
R_W = R/M_W 

def rs_data(YEARS, STATIONS, PATH):
    for station in STATIONS:
        for year in YEARS:
            os.makedirs(os.path.join(PATH, str(year)), exist_ok=True)
            os.chdir(os.path.join(PATH, str(year)))
            df = pd.DataFrame()
            for month in range(1, 13):
                print(station, year, month)
                _, end_day = calendar.monthrange(year, month)
                url = (
                    'https://weather.uwyo.edu/cgi-bin/sounding?region=seasia&TYPE=TEXT'
                    f'%3ALIST&YEAR={year}&MONTH={month:02}&'
                    f'FROM=0100&TO={end_day:02}12&STNM={station}'
                )
                # Loop until server gives correct data
                while True:
                    try:
                        html = requests.get(url, verify=False, timeout=10).text
                        sleep(5)
                        if len(html) > 79:
                            break
                    except:
                        pass

                soup = BeautifulSoup(html, 'lxml')
                allPre = soup.find_all('pre')
                if allPre:
                    data = [allPre[x].string.split('\n')[5:-1]
                            for x in range(len(allPre)) if x % 2 == 0]
                    text = [allPre[x].string.split('\n')[1:-1]
                            for x in range(len(allPre)) if x % 2 == 1]
                    readings = soup.find_all('h2')
                else:
                    continue

                for pwv, head, datum in zip(text, readings, data):
                    hour = np.uint(head.string[-15:-13])
                    day = np.uint(head.string[-11:-9])
                    row = []
                    t = pd.Timestamp(f'{year}-{month}-{day} {hour}:00:00')

                    # Get station elevation
                    for line in pwv:
                        chk = line.find('elevation')
                        if chk > 0:
                            try:
                                elev_val = float(line.lstrip().split(':')[1])
                                break
                            except:
                                elev_val = np.nan
                        else:
                            elev_val = np.nan

                    # Get PWV value
                    for line in datum:
                        # row = []
                        # Check for PWV value validity
                        chk = pwv[-1].find('water')

                        if chk > 0:
                            try:
                                pwv_val = float(pwv[-1][-5:])
                            except:
                                pwv_val = np.nan
                        else:
                            pwv_val = np.nan
                        row.append(
                            {
                                # 'Datetime': t,
                                # 'PRES': np.float(line[0:7]),
                                # 'HGHT': np.float(line[7:14]),
                                # 'TEMP': np.float(line[14:21]),
                                # 'DWPT': np.float(line[21:28]),
                                # 'RELH': np.float(line[28:35]),
                                # 'PWV': np.float(pwv[28][-5:])
                                'dt': t,
                                'sid': int(station),
                                'p': line[0:7],
                                'gph': line[7:14],
                                't': line[14:21],
                                't_d': line[21:28],
                                'rh': line[28:35],
                                'mixr': line[35:42],
                                'pwv': pwv_val,
                                'elev': elev_val
                            }
                        )
                    df = pd.concat([df, pd.DataFrame(row)])
        if not df.empty:
            df.reset_index(drop=True, inplace=True)
            df2 = pd.DataFrame()
            df2['dt'] = df['dt']
            for column in df.columns[1:]:
                df2[column] = df[column].apply(
                    lambda x: float(x) if x != '       ' else np.nan)
            date_rng = pd.date_range(start=f'{year}-01-01 00:00:00',
                                     end=f'{year}-12-31 23:59:59', freq='3H')
            merged_df = pd.merge(pd.DataFrame(
                {'dt': date_rng}), df2, on='dt', how='left')
            fn = f'{station}_{year}.parquet'
            merged_df.to_parquet(fn)
    print('Done!')


def get_ngl(STATIONS, YEARS, PATH):
    os.chdir(PATH)
    total = len(STATIONS)*len(YEARS)
    # URL of the zip file
    count = 0
    row = []
    for STATION in STATIONS:
        for YEAR in YEARS:
            print(STATION, YEAR)
            count += 1
            try:
                zip_file_url = ('http://geodesy.unr.edu/gps_timeseries/trop/'
                                f'{STATION}/{STATION}.{YEAR}.trop.zip')
                extract_path = f'./{STATION}/{YEAR}'
                # Path to save the downloaded zip file
                zip_file_name = f'{STATION}.{YEAR}.trop.zip'

                # Temporary directory to extract contents
                temp_directory = './Temp'

                # Create the Zip files directory if it doesn't exist
                os.makedirs(extract_path, exist_ok=True)

                # Create the temporary directory if it doesn't exist
                os.makedirs(temp_directory, exist_ok=True)

                # Download the zip file from the URL
                while True:
                    try:
                        response = requests.get(
                            zip_file_url, verify=False, timeout=10)
                        break
                    except:
                        sleep(5)
                        pass
                if len(response.text) == 196:
                    continue
                with open(zip_file_name, 'wb') as zip_file:
                    zip_file.write(response.content)

                # Extract the contents of the zip file to the temporary directory
                with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
                    zip_ref.extractall(temp_directory)

                # Iterate over each gz file in the temporary directory
                for filename in os.listdir(temp_directory):
                    if filename.endswith(".gz"):
                        filepath = os.path.join(temp_directory, filename)

                        # Open the gzipped file and extract its contents
                        with gzip.open(filepath, 'r') as f_in:
                            with open(os.path.join(extract_path, filename[:-3]), 'wb') as f_out:
                                shutil.copyfileobj(f_in, f_out)

                # Display or process the final DataFrame

                # Optionally, remove the temporary directory and the downloaded zip file after use
                # os.remove(zip_file_path)

                print(STATION, YEAR, f'ok\t{count}/{total}')
                row.append({
                    'station': STATION,
                    'year': YEAR,
                    'success': True
                })
            except:
                print(STATION, YEAR, f'error\t{count}/{total}')
                row.append({
                    'station': STATION,
                    'year': YEAR,
                    'success': False
                })
                pass
            shutil.rmtree(temp_directory)
            sleep(3)
    df = pd.DataFrame(row)
    df.to_parquet('NGL_Download_Results.parquet')


def read_ngl(filename):
    row = []
    keys = ['sid', 'epoch', 'ztd', '_SIG1', 'zwd',
            'TGETOT', '_SIG2', 'TGNTOT', '_SIG3',
            'pwv', '_SIG4', 't_m']
    with open(filename, 'r') as f:
        first_line = f.readline()
        if len(first_line) > 20:
            first_data = 55
        else:
            first_data = 56
        f.seek(0)
        for i in range(first_data):
            next(f)
        for line in f:
            if len(line) > 50:
                a = line.strip().split()
                row.append({x: y for x, y in zip(keys, a)})

    df = pd.DataFrame(row)
    return df


def gnss_data(YEARS, STATIONS, PATH):
    os.chdir(PATH)
    os.makedirs('./Parquets', exist_ok=True)
    for STATION in STATIONS:
        df = pd.DataFrame()
        for YEAR in YEARS:
            df = pd.DataFrame()
            path = f'./{STATION}/{YEAR}'
            yearly = pd.DataFrame()
            for doy in range(1, 367):
                file = f'{STATION}.{YEAR}.{doy:03}.trop'
                try:
                    daily = read_ngl(os.path.join(path, file))
                    print(file, 'success')
                except:
                    daily = pd.DataFrame()
                    print(file, 'missing')
                finally:
                    yearly = pd.concat([yearly, daily])
            df = pd.concat([df, yearly])
            if not df.empty:
                df.reset_index(drop=True, inplace=True)
                for column in df.columns:
                    df[column] = df[column].astype(float, errors='ignore')
                df['year'] = df['epoch'].apply(lambda x: int(x[:2]))
                df['doy'] = df['epoch'].apply(lambda x: x[3:6])
                df['sod'] = df['epoch'].apply(lambda x: int(x[7:]))
                df['dt'] = (pd.to_datetime(
                    (df['year']+2000).astype(str) +
                    df['doy'].astype(str), format='%Y%j') +
                    pd.to_timedelta(df['sod'], unit='s'))
                df = df[['dt', 'sid', 'ztd', 'zwd', 'pwv', 't_m']]
                date_rng = pd.date_range(start=f'{YEAR}-01-01 00:00:00',
                                        end=f'{YEAR}-12-31 23:59:59',
                                        freq='5T')
                merged_df = pd.merge(pd.DataFrame(
                    {'dt': date_rng}), df, on='dt', how='left')
                merged_df.to_parquet(f'./Parquets/{STATION}_{YEAR}.parquet')


def get_ogimet(station, year):
    url = ('https://www.ogimet.com/cgi-bin/getsynop?'
           f'block={station}&begin={year}01010000&end={year}12312100'
           )
    while True:
        try:
            response = requests.get(url, verify=False, timeout=10)
            break
        except:
            pass

    # Check if the request was successful (status code 200)
    if response.status_code == 200:
        # Parse the HTML content of the page
        txt = response.text
        with open(f'{station}_{year}.csv', 'w', newline='') as f:
            f.write(txt)
    else:
        print(
            f"Failed to retrieve the webpage. Status code: {response.status_code}")

    return


def get_params(lst, i):
    val = None
    try:
        for elem in lst[5:]:
            if float(elem[0]) > float(i):
                return None
            if float(elem[0]) == i:
                val = float(elem[1:])/10
                if (i == 1) or (i == 2):
                    if val >= 100:
                        val -= 100
                        val = -val
                else:  # Pressure Case
                    if val < 100:
                        val += 1000
                    # elif (val > 100) & (val < 900):
                    #     val = np.nan
                return val
    except:
        return None


def surfmet_data(YEARS, STATIONS, PATH):
    os.chdir(PATH)
    station_heights = {
        '98223': 5,
        '98233': 59,
        '98328': 1500,
        '98426': 18,
        '98433': 646,
        '98444': 15,
        '98618': 15,
        '98646': 24,
        '98747': 186,
        '98753': 17,
        '98836': 7, }
    R = 8.3144598  # Universal Gas Constant [J/mol*K]
    M = 0.0289644  # Molar mass of air [kg/mol]
    g = 9.80665  # Acceleration due to Earth's gravity [m/s^2]
    for STATION in STATIONS:
        for YEAR in YEARS:
            os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
            os.chdir(os.path.join(PATH, str(YEAR)))
            print(STATION, YEAR)
            file_name = f'{STATION}'
            get_ogimet(STATION, YEAR)
            sleep(5)
            try:
                df = pd.read_csv(f'{file_name}_{YEAR}.csv', names=[
                    'sid', 'year', 'month', 'day', 'hr', 'min', 'code'])
            except:
                continue
            df['decode'] = df['code'].astype(str).apply(lambda x: x.split(' '))
            df['numel'] = df['decode'].apply(lambda x: len(x))
            filt = ~(df['numel'] < 11)
            df_filt = df.loc[filt]
            df_filt.reset_index(drop=True, inplace=True)
            df_filt['t_s'] = df_filt['decode'].apply(
                lambda x: get_params(x, 1))
            df_filt['t_d'] = df_filt['decode'].apply(
                lambda x: get_params(x, 2))
            df_filt['p_s'] = df_filt['decode'].apply(
                lambda x: get_params(x, 3))
            df_filt['p_0'] = df_filt['decode'].apply(
                lambda x: get_params(x, 4))
            total_rows = df_filt.shape[0]
            p_s_nan = df_filt.p_s.isnull().sum()
            if p_s_nan > np.ceil(total_rows * 0.1):
                print(STATION, station_heights[str(STATION)])
                print(p_s_nan, total_rows)
                H = R*(df_filt['t_s']+273.15)/(M*g)  # Scale height
                df_filt['p_s'] = df_filt['p_0'] * \
                    np.exp(-station_heights[file_name]/H)
            df_filt['elev'] = station_heights[file_name]
            df_filt['dt'] = pd.to_datetime(
                dict(
                    year=df_filt.year,
                    month=df_filt.month,
                    day=df_filt.day,
                    hour=df_filt.hr
                )
            )
            df_filt.reset_index(drop=True, inplace=True)
            df = df_filt[['dt', 'sid', 'elev', 't_s', 't_d', 'p_s', 'p_0']]
            date_rng = pd.date_range(start=f'{YEAR}-01-01 00:00:00',
                                     end=f'{YEAR}-12-31 23:59:59',
                                     freq='3H')
            merged_df = pd.merge(pd.DataFrame({'dt': date_rng}),
                                 df,
                                 on='dt',
                                 how='left')
            merged_df.to_parquet(f'{STATION}_{YEAR}.parquet')


def era_round(x):
    return round(.25 * round(x/.25), 2)


def stat_info(STATIONS):
    df = pd.DataFrame()
    for i, STATION in enumerate(STATIONS):
        url = f'http://geodesy.unr.edu/NGLStationPages/stations/{STATION}.sta'
        html = requests.get(url, verify=False, timeout=10).text
        soup = BeautifulSoup(html, 'lxml')
        tables = soup.find_all('table')
        vals = list(tables[1].children)[7].find_all('h4')
        row = {'sid': STATION,
               'lat': float(vals[0].string.split(' ')[2]),
               'lon': float(vals[1].string.split(' ')[1]),
               'hght': float(vals[2].string.split(' ')[4])}
        temp = pd.DataFrame(row, index=[i])
        df = pd.concat([df, temp])
    df.set_index('sid', inplace=True)
    df = df.apply(era_round)
    df.reset_index(inplace=True)
    return df


def era_req(df, YEARS, PATH):
    for YEAR in YEARS:
        os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
        os.chdir(os.path.join(PATH, str(YEAR)))
        c = cdsapi.Client()
        c.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': [
                    '2m_dewpoint_temperature',
                    '2m_temperature',
                    'surface_pressure',
                    'total_column_water',
                    'total_column_water_vapour',
                    'total_precipitation',
                ],
                'year': YEAR,
                'month': [
                    '01', '02', '03',
                    '04', '05', '06',
                    '07', '08', '09',
                    '10', '11', '12',
                ],
                'day': [
                    '01', '02', '03',
                    '04', '05', '06',
                    '07', '08', '09',
                    '10', '11', '12',
                    '13', '14', '15',
                    '16', '17', '18',
                    '19', '20', '21',
                    '22', '23', '24',
                    '25', '26', '27',
                    '28', '29', '30',
                    '31',
                ],
                'time': [
                    '00:00', '01:00', '02:00',
                    '03:00', '04:00', '05:00',
                    '06:00', '07:00', '08:00',
                    '09:00', '10:00', '11:00',
                    '12:00', '13:00', '14:00',
                    '15:00', '16:00', '17:00',
                    '18:00', '19:00', '20:00',
                    '21:00', '22:00', '23:00',
                ],
                'area': [
                    25, 115, 5,
                    135,
                ],
                'format': 'netcdf',
            },
            f'{YEAR}.nc')

def era_req2(YEARS, PATH):
    for YEAR in YEARS:
        os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
        os.chdir(os.path.join(PATH, str(YEAR)))
        import cdsapi
        dataset = "reanalysis-era5-pressure-levels"
        request = {
            "product_type": ["reanalysis"],
            "variable": [
                "specific_humidity",
                "temperature"
            ],
            "year": [f'{YEAR}'],
            "month": [
                "01", "02", "03",
                "04", "05", "06"
            ],
            "day": [
                "01", "02", "03",
                "04", "05", "06",
                "07", "08", "09",
                "10", "11", "12",
                "13", "14", "15",
                "16", "17", "18",
                "19", "20", "21",
                "22", "23", "24",
                "25", "26", "27",
                "28", "29", "30",
                "31"
            ],
            "time": [
                "00:00", "03:00", "06:00",
                "09:00", "12:00", "15:00",
                "18:00", "21:00"
            ],
            "pressure_level": [
                "1", "2", "3",
                "5", "7", "10",
                "20", "30", "50",
                "70", "100", "125",
                "150", "175", "200",
                "225", "250", "300",
                "350", "400", "450",
                "500", "550", "600",
                "650", "700", "750",
                "775", "800", "825",
                "850", "875", "900",
                "925", "950", "975",
                "1000"
            ],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": [25, 115, 5, 135]
        }

        client = cdsapi.Client()
        target = f'{YEAR}-levels.nc'
        client.retrieve(dataset, request, target).download()


def ceil_quarter(number):
    return math.ceil(number / 0.25) * 0.25


def floor_quarter(number):
    return math.floor(number / 0.25) * 0.25


def bilinear_interp(df1, df2, df3, df4):
    return None


def era_data(df, YEARS, PATH, STATION):
    for YEAR in YEARS:
        os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
        os.chdir(os.path.join(PATH, str(YEAR)))
        data = xr.open_dataset(f'{YEAR}.nc')
        data_df = pd.DataFrame()
        data_df = data.to_dataframe()
        data_df = data_df.sort_index(level=[0, 1, 2],
                                     ascending=[True, True, True]
                                     )
        data_df.reset_index(inplace=True)
        print(STATION, YEAR)
        f = ip.interp2d(x=data_df.longitude,
                        y=data_df.latitude,
                        z=data_df.t2m, kind='linear')
        lat_src = df.lat[df.sid == STATION].values[0]
        lon_src = df.lon[df.sid == STATION].values[0]
        t2m = f(lon_src, lat_src)
        print(t2m)
        # lats = [floor_quarter(lat_src), ceil_quarter(lat_src)]
        # lons = [floor_quarter(lon_src), ceil_quarter(lon_src)]
        # prods = list(product(lats, lons))
        # var_df1 = data_df.query(
        #     f'latitude == {prods[0][0]} and longitude == {prods[0][1]}')
        # var_df2 = data_df.query(
        #     f'latitude == {prods[1][0]} and longitude == {prods[1][1]}')
        # var_df3 = data_df.query(
        #     f'latitude == {prods[2][0]} and longitude == {prods[2][1]}')
        # var_df4 = data_df.query(
        #     f'latitude == {prods[3][0]} and longitude == {prods[3][1]}')
        # interp_df = bilinear_interp(var_df1, var_df2, var_df3, var_df4)

        # loc.to_parquet(f'{STATION}_{YEAR}.parquet')
    return var_df1, var_df2, var_df3, var_df4

def pwv_from_profile(q, p):
    if type(q) == pd.DataFrame:
        df = pd.DataFrame()
        df['q_prime'] = (q + q.shift(-1))/2
        df['p_prime'] = (p - p.shift(-1))
        df['product'] = df['q_prime'] * df['p_prime']
        return 100_000 * df['product'].sum() / (RHO_W*G)
    else:
        df = pd.DataFrame()
        df['q_prime'] = (q + q.shift(pressure_level=-1)).data/2
        df['p_prime'] = (p - p.shift(pressure_level=-1)).data
        df['product'] = df['q_prime'] * df['p_prime']
        return 100_000 * df['product'].sum() / (RHO_W*G)

def era_pwv_from_profile(ds, year, station, fpath):
    start_time = time.time()
    station_df = pd.read_parquet(
        '/home/kwaynas/Github/Physics Thesis/station_info.parquet')
    station_df[['lat_gnss', 'lon_gnss']] = station_df[['lat_gnss', 'lon_gnss']].apply(era_round)
    lat = station_df.lat_gnss[station_df.station_code == station].values[0]
    lon = station_df.lon_gnss[station_df.station_code == station].values[0]

    filtered_ds = ds.sel(latitude=lat, longitude=lon).groupby('valid_time')
    era5_pwv = []
    keys = ['dt', 'pwv']
    for dt, entry in filtered_ds:
        q_ds = entry['q']
        p_ds = entry['pressure_level']
        PWV = pwv_from_profile(q_ds, p_ds)
        data = (dt, PWV)
        era5_pwv.append({x : y for x, y in zip(keys, data)})
    era5_df = pd.DataFrame(era5_pwv)
    era5_df.to_parquet(os.path.join(fpath,f'{station}_{year}_levels.parquet'))
    end_time = time.time()
    print(f'{station} {year} Done! Completed in {end_time-start_time:.2f} s.')
    
    
# %% Common parameters 


YEARS = [2015, 2016, 2017]
YEARS = [2015, 2016, 2017]
STATIONS_RS = [98223, 98233, 98328, 98426,
               98433, 98444, 98618, 98646, 98747, 98753, 98836]
# STATIONS_RS = [98646]
STATIONS_GNSS = ['PBAT', 'PTUG', 'PBGU', 'PFLO',
                 'PLEG', 'PPPC', 'PCEB', 'PTGO', 'PZAM', 'PDAV', 'DVAO']
STATIONS_GNSS = ['PDAV']
# %% RS Data from Wyoming
PATH = r'/home/kwaynas/Github/Physics Thesis/Radiosonde/Wyoming'
rs_data(YEARS, STATIONS_RS, PATH)
# %% GNSS Data from NGL
PATH = r'/home/kwaynas/Github/Physics Thesis/GNSS/NGL'
get_ngl(STATIONS_GNSS, YEARS, PATH)
gnss_data(YEARS, STATIONS_GNSS, PATH)

# %% Surface Met from OGIMET
PATH = r'/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet'
surfmet_data(YEARS, STATIONS_RS, PATH)

# %% ERA5 Data
PATH = r'/home/kwaynas/Github/Physics Thesis/ERA5'
# df = stat_info(STATIONS_GNSS)
df = pd.read_parquet(
    '/home/kwaynas/Github/Physics Thesis/station_info.parquet')
df[['lat', 'lon']] = df[['lat', 'lon']].apply(era_round)
# era_req(df, YEARS, PATH)  # Big file download ~700MB/YR (Uncomment if necessary)
for STATION in STATIONS_GNSS:
    var_df1, var_df2, var_df3, var_df4 = era_data(df, YEARS, PATH, STATION)

# %% ERA5 PWV from Profile
for station in STATIONS_GNSS:
    for year in YEARS:
        PATH = rf'/home/kwaynas/Github/Physics Thesis/ERA5/{year}'
        ds = xr.open_dataset(os.path.join(PATH, f'{year}_levels.nc'))
        era_pwv_from_profile(ds, year, station, PATH)

# %%
PATH = r'/home/kwaynas/Github/Physics Thesis/ERA5'
YEAR = 2015
STATION = 'PDAV'
df = pd.read_parquet(
    '/home/kwaynas/Github/Physics Thesis/station_info.parquet')

os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
os.chdir(os.path.join(PATH, str(YEAR)))
data = xr.open_dataset(f'{YEAR}.nc')
data_df = data.to_dataframe()
data_df = data_df.sort_index(level=[0, 1, 2],
                             ascending=[True, True, True])
data_df.reset_index(inplace=True)
data_df.set_index('time', inplace=True)
lat_src = df.lat[df.sid == STATION].values[0]
lon_src = df.lon[df.sid == STATION].values[0]
lats = [floor_quarter(lat_src), ceil_quarter(lat_src)]
lons = [floor_quarter(lon_src), ceil_quarter(lon_src)]
prods = list(product(lats, lons))
var_df1 = data_df.query(
    f'latitude == {prods[0][0]} and longitude == {prods[0][1]}')
var_df2 = data_df.query(
    f'latitude == {prods[1][0]} and longitude == {prods[1][1]}')
var_df3 = data_df.query(
    f'latitude == {prods[2][0]} and longitude == {prods[2][1]}')
var_df4 = data_df.query(
    f'latitude == {prods[3][0]} and longitude == {prods[3][1]}')

var_df1 = var_df1.rename(columns=lambda x: x + '_1')

var_df1 = var_df1.rename(columns=lambda x: x + '_2')

var_df1 = var_df1.rename(columns=lambda x: x + '_3')

var_df1 = var_df1.rename(columns=lambda x: x + '_4')
# var_df1.reset_index(inplace=True)
# var_df2.reset_index(inplace=True)
# var_df3.reset_index(inplace=True)
# var_df4.reset_index(inplace=True)
dfs = [var_df1, var_df2, var_df3, var_df4]
df_final = ft.reduce(
    lambda left, right: pd.merge(left, right, on='time'), dfs)


f = interpolate.interp2d(x=data_df.loc[pd.Timestamp('2015-01-01 00:00:00')].longitude,
                         y=data_df.loc[pd.Timestamp(
                             '2015-01-01 00:00:00')].latitude,
                         z=data_df.loc[pd.Timestamp('2015-01-01 00:00:00')].t2m, kind='linear')
t2m = f(lon_src, lat_src)
print(t2m)
# %%
PATH = r'/home/kwaynas/Github/Physics Thesis/ERA5'
YEAR = 2015
STATION = 'PDAV'
df = pd.read_parquet(
    '/home/kwaynas/Github/Physics Thesis/station_info.parquet')

os.makedirs(os.path.join(PATH, str(YEAR)), exist_ok=True)
os.chdir(os.path.join(PATH, str(YEAR)))
data = xr.open_dataset(f'{YEAR}.nc')
# data_df = data.to_dataframe()
# data_df = data_df.sort_index(level=[0, 1, 2],
#                              ascending=[True, True, True])
# data_df.reset_index(inplace=True)
# data_df.set_index('time', inplace=True)
lat_src = df.lat[df.sid == STATION].values[0]
lon_src = df.lon[df.sid == STATION].values[0]
lats = [floor_quarter(lat_src), ceil_quarter(lat_src)]
lons = [floor_quarter(lon_src), ceil_quarter(lon_src)]
prods = list(product(lats, lons))
# params = ['d2m', 't2m', 'sp', 'tcw', 'tcwv', 'tp']
params = ['sp']
var_df = pd.DataFrame()
for param in params:
    var_1 = data[param][:, :, :].to_dataframe().query(
        f'latitude == {prods[0][0]} and longitude == {prods[0][1]}').to_numpy()
    var_2 = data[param][:, :, :].to_dataframe().query(
        f'latitude == {prods[1][0]} and longitude == {prods[1][1]}').to_numpy()
    var_3 = data[param][:, :, :].to_dataframe().query(
        f'latitude == {prods[2][0]} and longitude == {prods[2][1]}').to_numpy()
    var_4 = data[param][:, :, :].to_dataframe().query(
        f'latitude == {prods[3][0]} and longitude == {prods[3][1]}').to_numpy()
    var = np.concatenate((var_1, var_2, var_3, var_4), axis=1)
    val_dict = []
    for i in var:
        f = interpolate.interp2d(x=lons,
                                 y=lats,
                                 z=i,
                                 kind='linear')
        new_val = f(lon_src, lat_src)
        val_dict.append({param: new_val[0]})
    var_df[param] = pd.DataFrame(val_dict)

date_rng = pd.date_range(start=f'{YEAR}-01-01 00:00:00',
                         end=f'{YEAR}-12-31 23:59:59',
                         freq='1H')
var_df['dt'] = pd.DataFrame({'dt': date_rng})
var_df = var_df.rename(columns={'d2m': 't_d',
                                't2m': 't_s',
                                'sp': 'p_s',
                                'tcwv': 'pwv'})
# var_df['t_d'] = var_df['t_d'] - 273.15
# var_df['t_s'] = var_df['t_s'] - 273.15
# var_df['p_s'] = var_df['p_s'] / 100
#%%
from matplotlib import pyplot as plt
plt.scatter(var_df.dt, var_1 /100, label='7.00 125.50')
plt.scatter(var_df.dt, var_2 /100, label='7.00 125.75')
plt.scatter(var_df.dt, var_3 /100, label='7.25 125.50')
plt.scatter(var_df.dt, var_4 /100, label='7.25 125.75')
plt.legend()
7.126
125.643