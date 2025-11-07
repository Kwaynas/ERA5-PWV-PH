#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 17:11:55 2025

@author: kwaynas
"""
#%% Imports
import math
import numpy as np
def haversine_distance(lat1, lon1, alt1, lat2, lon2, alt2):
    # Convert latitude and longitude from degrees to radians
    lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
    lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
    
    # Earth's radius in meters
    R = 6371000  
    
    # Differences in coordinates
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    
    # Haversine formula for surface distance
    a = math.sin(delta_lat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    surface_distance = R * c  # in meters
    
    # Altitude difference
    delta_alt = alt2 - alt1  # in meters
    
    # Total 3D distance
    total_distance = math.sqrt(surface_distance ** 2 + delta_alt ** 2)
    
    return total_distance

def dms_to_decimal(dms_str):
    """
    Converts a DMS (Degrees, Minutes, Seconds) coordinate string to decimal degrees.
    Input format: 'dd-mm-ssN' or 'dd-mm-ssE' (e.g., '14-36-00N', '120-58-00E')
    """
    # Extract direction (N/S/E/W)
    direction = dms_str[-1].upper()
    
    # Extract degrees, minutes, and seconds
    dms_parts = dms_str[:-1].split('-')
    degrees = int(dms_parts[0])
    minutes = int(dms_parts[1])
    seconds = int(dms_parts[2])
    
    # Convert to decimal degrees
    decimal_degrees = degrees + (minutes / 60) + (seconds / 3600)
    
    # Apply negative sign for South or West directions
    if direction in ['S', 'W']:
        decimal_degrees *= -1
    
    return decimal_degrees

def round_to_nearest_quarter(number):
    """
    Rounds the given number to the nearest 0.25.
    
    Parameters:
    number (float): The number to be rounded.
    
    Returns:
    float: The number rounded to the nearest 0.25.
    """
    return np.round(number * 4) / 4

#%% Distances
locs = ['Legazpi', 'Cebu', 'Davao']

GNSS_lats = [13.161, 10.318, 7.126]
GNSS_lons = [123.73, 123.89, 125.643]
GNSS_hgts = [210.125, 126.958, 98.852]

RS_lats = [13.1506, 10.3222, 7.1278]
RS_lons = [123.7283, 123.9800, 125.6547]
RS_hgts = [16, 23, 17]


SN_lats_dms = ['13-09-02N', '10-19-00N', '07-07-40N']
SN_lons_dms = ['123-43-41E', '123-58-59E', '125-39-17E']

SN_lats = [np.round(dms_to_decimal(lat), 4) for lat in SN_lats_dms]
SN_lons = [np.round(dms_to_decimal(lon), 4) for lon in SN_lons_dms]

#SN_lats = [13.1506, 10.3167, 7.1278]
#SN_lons =[123.7281, 123.9831, 125.6547]
SN_hgts = [15, 24, 17]

ERA5_lats = [round_to_nearest_quarter(lat) for lat in GNSS_lats]
ERA5_lons = [round_to_nearest_quarter(lon) for lon in GNSS_lons]

for i, val in enumerate(GNSS_lats):
    RS_GNSS = haversine_distance(GNSS_lats[i],
                                 GNSS_lons[i],
                                 GNSS_hgts[i],
                                 RS_lats[i],
                                 RS_lons[i], 
                                 RS_hgts[i])
    RS_SN = haversine_distance(SN_lats[i],
                               SN_lons[i],
                               SN_hgts[i],
                               RS_lats[i],
                               RS_lons[i], 
                               RS_hgts[i])
    
    SN_GNSS = haversine_distance(SN_lats[i],
                                 SN_lons[i],
                                 SN_hgts[i],
                                 GNSS_lats[i],
                                 GNSS_lons[i],
                                 GNSS_hgts[i])
  
    RS_ERA5 = haversine_distance(RS_lats[i],
                                 RS_lons[i], 
                                 RS_hgts[i],
                                 ERA5_lats[i],
                                 ERA5_lons[i],
                                 RS_lons[i]+2)
    
    print(locs[i])
    print('RS-GNSS', RS_GNSS)
    print('RS-SN', RS_SN)
    print('RS-ERA5', RS_ERA5)
    print('SN-GNSS', SN_GNSS)
    
    
    
    
# GNSS from http://geodesy.unr.edu/NGLStationPages/stations/
# PLEG
# Latitude: 13.161 degrees
# Longitude: 123.730 degrees
# Height: 210.125 meters
# PCEB
# Latitude: 10.318 degrees
# Longitude: 123.890 degrees
# Height: 126.958 meters

# PDAV
# Latitude: 7.126 degrees
# Longitude: 125.643 degrees
# Height: 98.852 meters
# DVAO
# Latitude: 7.072 degrees
# Longitude: 125.613 degrees
# Height: 99.958 meters

# RS from https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt
# Legazpi RPM00098444
# 13.1506  123.7283   16.0
# Cebu RPM00098646
# 10.3222  123.9800   23.0
# Davao RPM00098753
# 7.1278  125.6547   17.0

# SN https://ogimet.com/display_stations.php?lang=en&tipo=AND&isyn=&oaci=&nombre=&estado=Philippines&Send=Send

# 13-09-02N	123-43-41E	15
# 10-19-00N	123-58-59E	24
# 07-07-40N	125-39-17E	17	


#%% Mapping

import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import os
import xarray as xr
import pandas as pd
from itertools import product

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

PATH = '/home/kwaynas/Github/Physics Thesis/ERA5'
YEARS = [2015]

for YEAR in YEARS:
    path_nc = os.path.join(PATH, str(YEAR), f'{YEAR}.nc')
    nc = xr.open_dataset(path_nc)
        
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

GNSS_coords = zip(GNSS_lats, GNSS_lons)
RS_coords = zip(RS_lats, RS_lons)
SN_coords = zip(SN_lats, SN_lons)
ERA5_coords = zip(SN_lats, SN_lons)
# Coordinates you want to plot (e.g., Manila, Cebu, Davao)

ll_lat, ll_lon = 6, 124
ur_lat, ur_lon = 8, 126
lines = 1
# Initialize the map centered around the Philippines
plt.figure(figsize=(10, 8))
m = Basemap(projection='merc', 
            llcrnrlat=ll_lat, urcrnrlat=ur_lat,  # Latitude range
            llcrnrlon=ll_lon, urcrnrlon=ur_lon,  # Longitude range
            resolution='i')  # Intermediate resolution

# Draw map features
m.drawcoastlines()
m.drawcountries()
m.fillcontinents(color='lightgray', lake_color='lightblue')
m.drawmapboundary(fill_color='aqua')
m.drawparallels(range(0, 25, lines), labels=[1, 0, 0, 0])  # Latitude lines
m.drawmeridians(range(110, 130, lines), labels=[0, 0, 0, 1])  # Longitude lines



# Plot each coordinate
for lat, lon in GNSS_coords:
    x, y = m(lon, lat)  # Convert to map projection coordinates
    m.plot(x, y, 'go', markersize=8, label='GNSS')  # Red dots for locations
    # plt.text(x + 10000, y + 10000, f'({lat:.2f}, {lon:.2f})', fontsize=15, color='black')
    
for lat, lon in RS_coords:
    x, y = m(lon, lat)  # Convert to map projection coordinates
    m.plot(x, y, 'ro', markersize=8, label = 'RS')  # Red dots for locations
    # plt.text(x + 10000, y + 10000, f'({lat:.2f}, {lon:.2f})', fontsize=15, color='black')
    
for lat, lon in SN_coords:
    x, y = m(lon, lat)  # Convert to map projection coordinates
    m.plot(x, y, 'ko', markersize=8, label = 'SN')  # Red dots for locations
    # plt.text(x + 10000, y + 10000, f'({lat:.2f}, {lon:.2f})', fontsize=15, color='black')
    
# for lat, lon in ERA5_coords:
#     lat_ERA5 = round_to_nearest_quarter(lat)
#     lon_ERA5 = round_to_nearest_quarter(lon)
#     x, y = m(lon_ERA5, lat_ERA5)  # Convert to map projection coordinates
#     m.plot(x, y, 'bo', markersize=8, label='ERA5')  # Red dots for locations
#     # plt.text(x + 10000, y + 10000, f'({lat:.2f}, {lon:.2f})', fontsize=15, color='black')

for lat, lon in prods:
    x, y = m(lon, lat)  # Convert to map projection coordinates
    m.plot(x, y, 'bo', markersize=8, label='ERA5')  # Red dots for locations
    # plt.text(x + 10000, y + 10000, f'({lat:.2f}, {lon:.2f})', fontsize=12, color='black')

plt.legend(loc='upper left')
# Title
plt.title("Map of the Philippines with Coordinates")

# Show the map
plt.show()


# %%
