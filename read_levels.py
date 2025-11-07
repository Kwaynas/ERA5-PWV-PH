#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 26 17:41:39 2024

@author: kwaynas
"""

import xarray as xr
import pandas as pd
import os
lat = 9.75
lon = 118.75
os.chdir('/home/kwaynas/Github/Physics Thesis/ERA5/')
data = xr.open_dataset('2015_levels.nc')
data_df = data.to_dataframe()
a = data_df.reset_index()
b = a.query(f'latitude == {lat} and longitude == {lon}')

c = b.groupby(['level'])

d = c.nth(0).sort_index(ascending=0)

#%% Compute PWV

d = c.nth(0).sort_index(ascending=0).reset_index().set_index('time')

def rs_pwv_comp(df):
    rho_w = 1000
    g = 9.80665
    for i, val in enumerate(df):
        
    
    