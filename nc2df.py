#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 00:44:26 2025

@author: kwaynas
"""
#%% Imports and Functions
import os
import xarray as xr
import pandas as pd
from itertools import product
from scipy.interpolate import RegularGridInterpolator
import pandas as pd
import numpy as np

def ERA5_neighbors(number, start=0, step=0.25, tolerance=1e-9):
    """
    Return closest ERA5 grid points of any number.

    Parameters
    ----------
    number : float
        The value to find the neighbors of.
    start : float, default 0
        The starting value of the grid.
    step : float, default 0.25
        The step size of the grid.
        The tolerance for determining if a grid point is exactly on the boundary.

    Returns
    -------
    lower, upper : float
        The lower and upper bounds of the grid point.
    """

    lower = start + ((number - start) // step) * step
    upper = lower + step
    if abs(lower - number) < tolerance:
        lower -= step
    return lower, upper


def interpolate_weather(df, interp_coords, variables=['t_s', 'p_s']):
    """
    Interpolates temperature and pressure using bilinear interpolation.

    Parameters:
        df (pd.DataFrame): DataFrame with a time index and columns ['latitude', 'longitude', variable1, variable2, ...].
        interp_coords (list of tuples): List of (lat, lon) coordinates for interpolation.
        variables (list): List of variables to interpolate (e.g., ['temp', 'pres']).

    Returns:
        dict: Dictionary containing interpolated values for each variable.
    """
    # Ensure required columns exist
    required_cols = {'latitude', 'longitude'}.union(set(variables))
    if not required_cols.issubset(df.columns):
        
        raise ValueError(f"DataFrame must contain {required_cols}")

    # Sort and get unique grid points
    unique_lats = np.sort(df['latitude'].unique())
    unique_lons = np.sort(df['longitude'].unique())

    # Prepare interpolation results
    interpolated_results = {var: [] for var in variables}

    # Loop through variables (e.g., temperature & pressure)
    for var in variables:
        # Pivot the DataFrame to create a 2D grid
        grid_values = df.pivot(index='latitude', columns='longitude', values=var).values

        # Create the bilinear interpolator
        interpolator = RegularGridInterpolator((unique_lats, unique_lons), grid_values, method='linear')

        # Interpolate for each (lat, lon) coordinate
        for lat, lon in interp_coords:
            interpolated_results[var].append(interpolator((lat, lon)).item())

    return interpolated_results

#%% Open netcdf file
PATH = '/home/kwaynas/Github/Physics Thesis/ERA5'
YEARS = [2015]

for YEAR in YEARS:
    path_nc = os.path.join(PATH, str(YEAR), f'{YEAR}.nc')
    nc = xr.open_dataset(path_nc)


#%% nc to dataframe
loc = 'Davao City'
df = nc.to_dataframe()
df_spliced = pd.DataFrame()
stat_df = pd.read_parquet('station_info.parquet')
filter = stat_df['Location'].str.contains(loc)
lat = stat_df['lat_gnss'][filter].values[0]
lon = stat_df['lon_gnss'][filter].values[0]
ERA5_lat1, ERA5_lat2 = ERA5_neighbors(lat)
ERA5_lon1, ERA5_lon2 = ERA5_neighbors(lon)
prods = list(product([ERA5_lat1, ERA5_lat2], [ERA5_lon1, ERA5_lon2]))
for ERA5_lat, ERA5_lon in prods:
    df_spliced = pd.concat([df_spliced,
                            df[['t2m', 'sp', 'tcwv']].query(f'latitude == {ERA5_lat} and longitude == {ERA5_lon}')])
# df_spliced = df[['t2m', 'sp', 'tcwv']].query(f'latitude == {lat} and longitude == {lon}')

df_spliced = df_spliced.rename(columns={'sp': 'p_s', 't2m': 't_s'})
df_spliced2 = df_spliced.xs(pd.to_datetime('2015-01-01'), level='time')
df_spliced2.reset_index(level=['latitude', 'longitude'],
                       inplace=True)
# %%

lat = stat_df['lat_gnss'][filter].values[0]
lon = stat_df['lon_gnss'][filter].values[0]
interp_coords = [(lat, lon)]
interpolated_temps = interpolate_weather(df_spliced2,
                                         interp_coords, variables=['t_s', 'p_s', 'tcwv'])
print(interpolated_temps)
# %% loop
df = nc.to_dataframe()
#%%
times = df.index.get_level_values('time').unique()
locs = ['Legazpi City', 'Cebu City', 'Davao City']
locs = ['Legazpi City']
stat_df = pd.read_parquet('station_info.parquet')
for loc in locs:
    filter = stat_df['Location'].str.contains(loc)
    lat = stat_df['lat_gnss'][filter].values[0]
    lon = stat_df['lon_gnss'][filter].values[0]
    ERA5_lat1, ERA5_lat2 = ERA5_neighbors(lat)
    ERA5_lon1, ERA5_lon2 = ERA5_neighbors(lon)
    interp_coords = [(lat, lon)]
    df_res = pd.DataFrame(df.index.get_level_values('time').unique())
    temp = []
    pres = []
    for time in times:
        print(time)
        df_spliced = df.xs(pd.to_datetime(time), level='time')
        df_spliced2 = pd.DataFrame()
        prods = list(product([ERA5_lat1, ERA5_lat2], [ERA5_lon1, ERA5_lon2]))
        for ERA5_lat, ERA5_lon in prods:
            new_df = df_spliced[['t2m', 'sp', 'tcwv']].query(f'latitude == {ERA5_lat} and longitude == {ERA5_lon}')
            df_spliced2 = pd.concat([df_spliced2, new_df])
        df_spliced2 = df_spliced2.rename(columns={'sp': 'p_s', 't2m': 't_s'})
        df_spliced2 = df_spliced2.reset_index(level=['latitude', 'longitude'])
        interpolated_temps = interpolate_weather(df_spliced2,
                                                interp_coords, variables=['t_s', 'p_s'])
        temp.append(interpolated_temps['t_s'][0])
        pres.append(interpolated_temps['p_s'][0])
        # df_res = pd.concat([df_res, pd.DataFrame(row, index=['time'])])
    df_res['t_s'] = temp
    df_res['p_s'] = pres
    # # df_res.to_parquet(f'sample.parquet')
 # %%
