#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 21 21:56:21 2024

@author: kwaynas
"""
#%% Imports
import pandas as pd
from bs4 import BeautifulSoup
import numpy as np
import requests
import os
import calendar
from time import sleep
from scipy import constants
pd.options.mode.chained_assignment = None
import xarray as xr
import dask.dataframe as dd
import cdsapi
import os
#%% ERA5 Download
def era_download(year):
    os.chdir(f'/home/kwaynas/Github/Physics Thesis/ERA5/{year}')
    dataset = "reanalysis-era5-pressure-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": ["specific_humidity"],
        "year": [f'{year}'],
        "month": [
            "01", "02", "03",
            "04", "05", "06",
            "07", "08", "09",
            "10", "11", "12"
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
        "time": ["00:00", "12:00"],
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
    target = f'{year}_levels_full.nc'
    client.retrieve(dataset, request,target).download()

# %% Compute PWV from Wyoming RS Profile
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

def e(Td): #vapor pressure in hPa
    return E_0 * np.exp(
                        (L/R_W) * ( (1/T_0) - ( 1/(Td+273.15) ) )
                        )
def e_numerical(Td): # Fitted vapor pressure (Murray, 1967) in hPa
    """
    https://cran.r-project.org/web/packages/humidity/vignettes/humidity-measures.html
    """
    Td = Td + 273.15 # deg C to K
    a = 17.2693882
    b = 35.86
    E_0 = 6.1078
    return E_0 * np.exp( 
                        ( a * (Td - 273.16) ) / ( Td - b )
                        )

def q(e, p): #specific humidity in kg/kg
    return 1000 * ( EPSILON * e ) / ( p -  ( (1 - EPSILON) * e ) )

def pwv(q, p):
    df = pd.DataFrame()
    df['q_prime'] = (q + q.shift(-1))/2
    df['p_prime'] = (p - p.shift(-1))
    df['product'] = df['q_prime'] * df['p_prime']
    return 100 * df['product'].sum() / (RHO_W*G)
    

source = pd.read_parquet('/home/kwaynas/Github/Physics Thesis'
                         '/Radiosonde/Wyoming/2015/'
                         '98646_2015_with_mixr.parquet')
rs_pwv = []
keys = ['dt', 'pwv']
dt_list = source.dt.unique()
for dt in dt_list:
    df = source.loc[source['dt'] == dt]
    df['e'] = df['t_d'].apply(e_numerical)
    df['q'] = df[['e','p']].apply(lambda x: q(*x), axis=1)
    PWV = pwv(df['q'], df['p'])
    data = [dt, PWV]
    rs_pwv.append({x : y for x, y in zip(keys, data)})

rs_df = pd.DataFrame(rs_pwv).replace(0, np.nan)
rs_df.plot(x='dt', y='pwv', kind='scatter')
rs_df.to_parquet('RS_2015_levels.parquet')
print("RS Done!")

# %% Compute PWV using ERA5 Profile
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

def e(Td): #vapor pressure in hPa
    return E_0 * np.exp(
                        (L/R_W) * ( (1/T_0) - ( 1/(Td+273.15) ) )
                        )
def e_numerical(Td): # Fitted vapor pressure (Murray, 1967) in hPa
    """
    https://cran.r-project.org/web/packages/humidity/vignettes/humidity-measures.html
    """
    Td = Td + 273.15 # deg C to K
    a = 17.2693882
    b = 35.86
    E_0 = 6.1078
    return E_0 * np.exp( 
                        ( a * (Td - 273.16) ) / ( Td - b )
                        )

def q(e, p): #specific humidity in kg/kg
    return 1000 * ( EPSILON * e ) / ( p -  ( (1 - EPSILON) * e ) )

def pwv(q, p):
    df = pd.DataFrame()
    df['q_prime'] = (q + q.shift(-1))/2
    df['p_prime'] = (p - p.shift(-1))
    df['product'] = df['q_prime'] * df['p_prime']
    return 100_000 * df['product'].sum() / (RHO_W*G)

source = (
            '/home/kwaynas/Github/Physics Thesis'
            '/ERA5/2015/'
            '2015-full-levels.nc'
            )
ds = xr.open_dataset(source, engine='netcdf4', chunks={'time': 1})
ds = ds.unify_chunks()
n  = 0
era5_pwv = []
keys = ['dt', 'pwv']
for time_chunk in ds['valid_time'].groupby('valid_time'): 
    n += 1
    reading = pd.Timestamp(str(time_chunk[1].data)).hour
    if (reading == 0) | (reading == 12):
        # Subset dataset for the current chunk
        chunk_ds = ds.sel(valid_time=time_chunk[1])
        
        # Convert the chunk to a pandas DataFrame
        
        df = chunk_ds['q'].to_dataframe()
        a = df.query(f'latitude == {10.25} and longitude == {124.00}').reset_index()
        a['p'] = a['pressure_level']
        
        PWV = pwv(a.q, a.p)
        date = str(a.valid_time.unique()[0])
        data = [date, PWV]
        era5_pwv.append({x : y for x, y in zip(keys, data)})
        print(date)
era5_df = pd.DataFrame(era5_pwv)
era5_df.to_parquet('ERA5_2015_levels.parquet')
era5_df.plot(x='dt', y='pwv', kind='scatter')
print('ERA5 Done!')
ds.close()

# %% Plot RS and ERA5
from matplotlib import pyplot as plt
plt.scatter(rs_df.dt, rs_df.pwv, c='k', label='RS')
plt.scatter(era5_df.dt, era5_df.pwv, c='r', label='ERA5')
plt.legend()
plt.ylabel('PWV')
plt.xlabel('time')
plt.plot()

# %%
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt
# common = rs_df.pwv.notna() & era5_df.pwv.notna()
rs_df_ = rs_df.dropna()
era5_df_ = era5_df
result = pd.merge(rs_df, era5_df,
                  on='dt',
                  how='inner',
                  suffixes=['_rs', '_era5']).dropna()
correlation = result.corr()
correlation

model = LinearRegression()
model.fit(result.pwv_rs.to_numpy().reshape(-1,1),
          result.pwv_era5.to_numpy().reshape(-1,1)
          )
print(model.score(result.pwv_rs.to_numpy().reshape(-1,1),
          result.pwv_era5.to_numpy().reshape(-1,1)
          ))
m = model.coef_.squeeze()
b = model.intercept_[0]
print(f'y = {m:.2f}x + {b:.2f}')

# %%
# x = np.arange(730)
# y = m*x + b
# plt.plot(x, y, '-k', label='Fit')
plt.scatter(result.dt, result.pwv_rs, c='k', label='RS')
plt.scatter(result.dt, result.pwv_era5, c='r', label='ERA5')
plt.legend()
plt.ylabel('PWV')
plt.xlabel('time')
plt.plot()
# %%
import seaborn as sns
p = sns.regplot(data=result, x='pwv_rs', y='pwv_era5',
                line_kws={'color': 'r',
                        'linewidth': 1},
                scatter_kws={'facecolors': 'none',
                            'edgecolors': 'k',
                            's': 10})

# %% ERA5 PWV from Profile Xarray pure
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

def era_round(x):
    return round(.25 * round(x/.25), 2)

def pwv(q, p):
    if type(q) == pd.DataFrame:
        df = pd.DataFrame()
        df['q_prime'] = (q + q.shift(-1))/2
        df['p_prime'] = (p - p.shift(-1))
        df['product'] = df['q_prime'] * df['p_prime']
        return 100_000 * df['product'].sum() / (RHO_W*G)
    else:
        df = pd.DataFrame()
        q_ = (q + q.shift(pressure_level=-1)).data/2
        p_ = (p - p.shift(pressure_level=-1)).data
        prod = q_ * p_
        return 100_000 * np.sum(prod) / (RHO_W*G)


import xarray as xr
import time
station = 'PCEB'
keys = ['dt', 'pwv']
ds = xr.open_dataset('/home/kwaynas/Github/Physics Thesis/ERA5/2015/2015-full-levels.nc')
station_df = pd.read_parquet('/home/kwaynas/Github/Physics Thesis/station_info.parquet')
station_df[['lat', 'lon']] = station_df[['lat', 'lon']].apply(era_round)
lat = station_df.lat[station_df.sid == station].values[0]
lon = station_df.lon[station_df.sid == station].values[0]
filtered_ds = ds.sel(latitude=lat, longitude=lon).groupby('valid_time')
era5_pwv = []
start = time.time()
for dt, entry in filtered_ds:
    q_ds = entry['q']
    p_ds = entry['pressure_level']
    PWV = pwv(q_ds, p_ds)
    data = (dt, PWV)
    era5_pwv.append({x : y for x, y in zip(keys, data)})
    print(dt)
era_df = pd.DataFrame(era5_pwv, columns=['dt', 'pwv'])
end =  time.time()
print(end - start)
# %%
